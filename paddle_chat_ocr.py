#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Iterable, Iterator

from video_chat_ocr import (
    VIDEO_EXTENSIONS,
    Box,
    CommandError,
    collect_video_paths,
    parse_time,
    run_video_batch,
    timecode,
    write_json_atomic,
)


@dataclass(frozen=True)
class OcrBox:
    text: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


@dataclass(frozen=True)
class OcrRow:
    text: str
    confidence: float
    x: int
    y: int
    w: int
    h: int

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def to_json(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 6),
            "bbox": {"x": self.x, "y": self.y, "w": self.w, "h": self.h},
        }


@dataclass
class _Variant:
    normalized: str
    best_text: str
    count: int = 0
    confidence_sum: float = 0.0
    best_confidence: float = 0.0

    def add(self, text: str, confidence: float) -> None:
        self.count += 1
        self.confidence_sum += confidence
        if confidence > self.best_confidence:
            self.best_confidence = confidence
            self.best_text = text


@dataclass
class ChatEvent:
    event_id: int
    sequence_index: int
    text: str
    first_seen_seconds: float
    last_seen_seconds: float
    observation_count: int
    mean_confidence: float
    bbox: Box
    initial_snapshot: bool
    variants: list[dict[str, Any]]

    def to_json(self) -> dict[str, Any]:
        quality, quality_reasons = event_quality(self)
        return {
            "event_id": self.event_id,
            "sequence_index": self.sequence_index,
            "first_seen_seconds": round(self.first_seen_seconds, 3),
            "first_seen_timecode": timecode(self.first_seen_seconds),
            "last_seen_seconds": round(self.last_seen_seconds, 3),
            "last_seen_timecode": timecode(self.last_seen_seconds),
            "text": self.text,
            "observation_count": self.observation_count,
            "mean_confidence": round(self.mean_confidence, 6),
            "bbox": self.bbox.to_json(),
            "initial_snapshot": self.initial_snapshot,
            "quality": quality,
            "quality_reasons": quality_reasons,
            "variants": self.variants,
        }


@dataclass
class _Track:
    event_id: int
    first_seen_seconds: float
    last_seen_seconds: float
    last_y: float
    last_height: int
    first_bbox: Box
    last_bbox: Box
    initial_snapshot: bool
    observation_count: int = 0
    confidence_sum: float = 0.0
    variants: dict[str, _Variant] = field(default_factory=dict)
    _canonical_variant_cache: _Variant | None = field(
        default=None, init=False, repr=False
    )

    @classmethod
    def create(
        cls,
        event_id: int,
        timestamp: float,
        row: OcrRow,
        initial_snapshot: bool,
    ) -> "_Track":
        bbox = Box(row.x, row.y, row.w, row.h)
        track = cls(
            event_id=event_id,
            first_seen_seconds=timestamp,
            last_seen_seconds=timestamp,
            last_y=row.cy,
            last_height=row.h,
            first_bbox=bbox,
            last_bbox=bbox,
            initial_snapshot=initial_snapshot,
        )
        track.add(timestamp, row)
        return track

    def add(self, timestamp: float, row: OcrRow) -> None:
        normalized = normalize_for_match(row.text)
        variant = self.variants.get(normalized)
        if variant is None:
            variant = _Variant(normalized=normalized, best_text=row.text)
            self.variants[normalized] = variant
        variant.add(row.text, row.confidence)
        self.last_seen_seconds = timestamp
        self.last_y = row.cy
        self.last_height = row.h
        self.last_bbox = Box(row.x, row.y, row.w, row.h)
        self.observation_count += 1
        self.confidence_sum += row.confidence
        self._canonical_variant_cache = None

    def best_similarity(self, row: OcrRow) -> float:
        normalized = normalize_for_match(row.text)
        return max(
            (text_similarity(normalized, variant.normalized) for variant in self.variants.values()),
            default=0.0,
        )

    def is_wide_question(self) -> bool:
        return (
            self.last_bbox.w >= self.last_bbox.h * 4
            and any(_is_question_like(variant.normalized) for variant in self.variants.values())
        )

    def canonical_variant(self) -> _Variant:
        if self._canonical_variant_cache is not None:
            return self._canonical_variant_cache
        variants = list(self.variants.values())

        repeated_groups: dict[str, list[_Variant]] = {}
        for variant in variants:
            if len(variant.normalized) >= 2 and len(set(variant.normalized)) == 1:
                repeated_groups.setdefault(variant.normalized[0], []).append(variant)
        if repeated_groups:
            repeated = max(
                repeated_groups.values(),
                key=lambda group: sum(item.count for item in group),
            )
            repeated_count = sum(item.count for item in repeated)
            if repeated_count >= max(2, self.observation_count / 2):
                self._canonical_variant_cache = max(
                    repeated,
                    key=lambda item: (
                        len(item.normalized),
                        item.best_confidence,
                        item.count,
                    ),
                )
                return self._canonical_variant_cache

        def rank(candidate: _Variant) -> tuple[float, int, float, int]:
            consensus = sum(
                other.confidence_sum
                * text_similarity(candidate.normalized, other.normalized)
                for other in variants
            )
            return (
                consensus,
                candidate.count,
                candidate.best_confidence,
                len(candidate.normalized),
            )

        self._canonical_variant_cache = max(variants, key=rank)
        return self._canonical_variant_cache

    def to_event(self) -> ChatEvent:
        canonical = self.canonical_variant()
        canonical_text = canonical.best_text
        if (
            len(canonical.normalized) >= 4
            and set(canonical.normalized) == {"?"}
            and self.first_bbox.w >= self.first_bbox.h * 4
        ):
            estimated_count = min(
                64,
                int(round(self.first_bbox.w / max(1.0, self.first_bbox.h * 0.60))),
            )
            if estimated_count > len(canonical.normalized):
                canonical_text = "?" * estimated_count
        variant_rows = [
            {
                "text": variant.best_text,
                "normalized": variant.normalized,
                "count": variant.count,
                "mean_confidence": round(variant.confidence_sum / variant.count, 6),
                "best_confidence": round(variant.best_confidence, 6),
            }
            for variant in sorted(
                self.variants.values(),
                key=lambda item: (-item.count, -item.confidence_sum, item.normalized),
            )
        ]
        return ChatEvent(
            event_id=self.event_id,
            sequence_index=0,
            text=canonical_text,
            first_seen_seconds=self.first_seen_seconds,
            last_seen_seconds=self.last_seen_seconds,
            observation_count=self.observation_count,
            mean_confidence=self.confidence_sum / self.observation_count,
            bbox=self.first_bbox,
            initial_snapshot=self.initial_snapshot,
            variants=variant_rows,
        )


def normalize_for_match(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", "", normalized).strip()


def _is_question_like(text: str) -> bool:
    if len(text) < 4 or text.count("?") < max(2, int(len(text) * 0.40)):
        return False
    return all(character in "?te7" for character in text.casefold())


def _is_laughter_like(text: str) -> bool:
    return (
        1 <= len(text) <= 3
        and "ᄏ" in text
        and all(character in {"ᄏ", "크", "7", "f"} for character in text)
    )


def event_quality(event: ChatEvent) -> tuple[str, list[str]]:
    compact = re.sub(r"\s+", "", event.text)
    if event.observation_count >= 2 and event.mean_confidence >= 0.75:
        return "accepted", ["repeated_high_confidence"]

    chat_symbols = set("ㅋㅎㅠㅜ!?.,~…ᄏ휴ᅮ")
    if (
        event.observation_count >= 2
        and event.mean_confidence >= 0.45
        and compact
        and all(character in chat_symbols for character in compact)
    ):
        return "accepted", ["repeated_chat_symbols"]

    has_hangul_syllable = any("가" <= character <= "힣" for character in compact)
    if (
        event.observation_count >= 2
        and event.mean_confidence >= 0.65
        and len(compact) >= 2
        and has_hangul_syllable
    ):
        return "accepted", ["repeated_hangul"]

    reasons = []
    if event.observation_count < 2:
        reasons.append("single_observation")
    if event.mean_confidence < 0.75:
        reasons.append("low_confidence")
    if not reasons:
        reasons.append("ambiguous_text")
    return "uncertain", reasons


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


@lru_cache(maxsize=65_536)
def text_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    if not left or not right:
        return 0.0
    return 1.0 - levenshtein(left, right) / max(len(left), len(right))


def group_ocr_boxes(boxes: list[OcrBox], scale: float) -> list[OcrRow]:
    if not boxes:
        return []
    heights = sorted(box.height for box in boxes)
    median_height = heights[len(heights) // 2]
    row_tolerance = max(8 * scale, median_height * 0.60)
    grouped: list[list[OcrBox]] = []
    centers: list[float] = []
    for box in sorted(boxes, key=lambda item: (item.cy, item.x1)):
        if not grouped or abs(box.cy - centers[-1]) > row_tolerance:
            grouped.append([box])
            centers.append(box.cy)
        else:
            grouped[-1].append(box)
            centers[-1] = sum(item.cy for item in grouped[-1]) / len(grouped[-1])

    rows: list[OcrRow] = []
    max_gap = max(24 * scale, median_height * 1.75)
    for group in grouped:
        horizontal_groups: list[list[OcrBox]] = []
        for box in sorted(group, key=lambda item: item.x1):
            if not horizontal_groups or box.x1 - horizontal_groups[-1][-1].x2 > max_gap:
                horizontal_groups.append([box])
            else:
                horizontal_groups[-1].append(box)
        for horizontal in horizontal_groups:
            x1 = min(box.x1 for box in horizontal)
            y1 = min(box.y1 for box in horizontal)
            x2 = max(box.x2 for box in horizontal)
            y2 = max(box.y2 for box in horizontal)
            text = " ".join(box.text.strip() for box in horizontal if box.text.strip())
            if not text:
                continue
            weights = [max(1, len(normalize_for_match(box.text))) for box in horizontal]
            confidence = sum(
                box.confidence * weight for box, weight in zip(horizontal, weights)
            ) / sum(weights)
            rows.append(
                OcrRow(
                    text=text,
                    confidence=confidence,
                    x=x1,
                    y=y1,
                    w=max(1, x2 - x1),
                    h=max(1, y2 - y1),
                )
            )
    return sorted(rows, key=lambda item: (item.cy, item.x))


class TemporalRowTracker:
    def __init__(
        self,
        match_threshold: float = 0.55,
        grace_seconds: float = 1.5,
        top_edge_margin: int = 2,
        question_grace_seconds: float = 6.0,
    ) -> None:
        self.match_threshold = match_threshold
        self.grace_seconds = grace_seconds
        self.top_edge_margin = top_edge_margin
        self.question_grace_seconds = question_grace_seconds
        self._active: list[_Track] = []
        self._finalized: list[ChatEvent] = []
        self._precedence: dict[tuple[int, int], int] = {}
        self._next_id = 1
        self._first_update = True

    def _match_score(self, track: _Track, row: OcrRow) -> float | None:
        normalized = normalize_for_match(row.text)
        if not normalized:
            return None
        similarity = track.best_similarity(row)
        canonical_norm = track.canonical_variant().normalized
        if (
            track.is_wide_question()
            and row.w >= row.h * 4
            and _is_question_like(normalized)
        ):
            similarity = max(similarity, 0.90)
        short_mismatch = len(normalized) <= 2 and normalized != canonical_norm
        laughter_variant = _is_laughter_like(normalized) and _is_laughter_like(
            canonical_norm
        )
        if short_mismatch and not laughter_variant:
            return None
        downward_shift = row.cy - track.last_y
        downward_limit = max(row.h, track.last_height) * 1.25
        if downward_shift > downward_limit:
            return None
        if similarity < self.match_threshold:
            mean_confidence = track.confidence_sum / track.observation_count
            if (
                normalized != canonical_norm
                and len(canonical_norm) <= 3
                and mean_confidence >= 0.90
                and not laughter_variant
            ):
                return None
            last = track.last_bbox
            overlap = max(0, min(last.x2, row.x + row.w) - max(last.x, row.x))
            horizontal_overlap = overlap / max(1, min(last.w, row.w))
            vertical_close = abs(downward_shift) <= max(row.h, track.last_height) * 0.60 + 2
            low_confidence = row.confidence < 0.75 or mean_confidence < 0.75
            if not (vertical_close and horizontal_overlap >= 0.65 and low_confidence):
                return None
            similarity = max(similarity, 0.25)
        vertical_bonus = max(
            0.0,
            0.05 * (1.0 - abs(downward_shift) / max(1.0, row.h * 6.0)),
        )
        return similarity + vertical_bonus

    def _align(self, tracks: list[_Track], rows: list[OcrRow]) -> list[tuple[int, int]]:
        track_count = len(tracks)
        row_count = len(rows)
        scores = [[0.0] * (row_count + 1) for _ in range(track_count + 1)]
        choices = [[""] * (row_count + 1) for _ in range(track_count + 1)]
        for track_index in range(1, track_count + 1):
            choices[track_index][0] = "track"
        for row_index in range(1, row_count + 1):
            choices[0][row_index] = "row"

        for track_index in range(1, track_count + 1):
            for row_index in range(1, row_count + 1):
                candidates = [
                    (scores[track_index - 1][row_index], "track"),
                    (scores[track_index][row_index - 1], "row"),
                ]
                match_score = self._match_score(
                    tracks[track_index - 1], rows[row_index - 1]
                )
                if match_score is not None:
                    candidates.append(
                        (scores[track_index - 1][row_index - 1] + match_score, "match")
                    )
                best_score, choice = max(
                    candidates,
                    key=lambda item: (item[0], item[1] == "match", item[1] == "track"),
                )
                scores[track_index][row_index] = best_score
                choices[track_index][row_index] = choice

        matches: list[tuple[int, int]] = []
        track_index = track_count
        row_index = row_count
        while track_index or row_index:
            choice = choices[track_index][row_index]
            if choice == "match":
                matches.append((track_index - 1, row_index - 1))
                track_index -= 1
                row_index -= 1
            elif choice == "track":
                track_index -= 1
            else:
                row_index -= 1
        return list(reversed(matches))

    def _expire_before(self, timestamp: float) -> None:
        still_active = []
        for track in self._active:
            grace_seconds = (
                max(self.grace_seconds, self.question_grace_seconds)
                if track.is_wide_question()
                else self.grace_seconds
            )
            if track.last_bbox.y <= track.last_height * 3:
                grace_seconds = max(grace_seconds, 3.0)
            if timestamp - track.last_seen_seconds > grace_seconds:
                self._finalized.append(track.to_event())
            else:
                still_active.append(track)
        self._active = still_active

    def update(self, timestamp: float, rows: list[OcrRow]) -> None:
        self._expire_before(timestamp)
        tracks = sorted(self._active, key=lambda item: (item.last_y, item.event_id))
        matches = self._align(tracks, rows)
        previous_y = {track.event_id: track.last_y for track in tracks}
        matched_rows: set[int] = set()
        matched_track_ids: set[int] = set()
        row_tracks: dict[int, _Track] = {}
        for track_index, row_index in matches:
            tracks[track_index].add(timestamp, rows[row_index])
            matched_rows.add(row_index)
            matched_track_ids.add(tracks[track_index].event_id)
            row_tracks[row_index] = tracks[track_index]
        upward_shifts = [
            track.last_y - previous_y[track.event_id]
            for track in tracks
            if track.event_id in matched_track_ids
        ]
        scroll_shift = median(upward_shifts) if upward_shifts else 0.0
        if scroll_shift <= -3.0:
            for track in tracks:
                if track.event_id in matched_track_ids:
                    continue
                track.last_y += scroll_shift
                last = track.last_bbox
                track.last_bbox = Box(
                    last.x,
                    int(round(last.y + scroll_shift)),
                    last.w,
                    last.h,
                )
        for row_index, current_row in enumerate(rows):
            if row_index in matched_rows:
                continue
            if current_row.y <= self.top_edge_margin:
                continue
            track = _Track.create(
                event_id=self._next_id,
                timestamp=timestamp,
                row=current_row,
                initial_snapshot=self._first_update,
            )
            self._active.append(track)
            row_tracks[row_index] = track
            self._next_id += 1
        ordered_tracks = [row_tracks[index] for index in sorted(row_tracks)]
        for left_index, left in enumerate(ordered_tracks):
            for right in ordered_tracks[left_index + 1 :]:
                if left.event_id != right.event_id:
                    key = (left.event_id, right.event_id)
                    self._precedence[key] = self._precedence.get(key, 0) + 1
        self._first_update = False

    def finish(self, timestamp: float) -> list[ChatEvent]:
        del timestamp
        self._finalized.extend(track.to_event() for track in self._active)
        self._active = []
        events_by_id = {event.event_id: event for event in self._finalized}
        adjacency: dict[int, set[int]] = {event_id: set() for event_id in events_by_id}
        indegree = {event_id: 0 for event_id in events_by_id}
        compared: set[frozenset[int]] = set()
        for (left, right), forward_count in self._precedence.items():
            pair = frozenset((left, right))
            if pair in compared or left not in events_by_id or right not in events_by_id:
                continue
            compared.add(pair)
            reverse_count = self._precedence.get((right, left), 0)
            if forward_count == reverse_count:
                continue
            before, after = (left, right) if forward_count > reverse_count else (right, left)
            if after not in adjacency[before]:
                adjacency[before].add(after)
                indegree[after] += 1

        remaining = set(events_by_id)
        ordered: list[ChatEvent] = []
        while remaining:
            available = [event_id for event_id in remaining if indegree[event_id] == 0]
            candidates = available or list(remaining)
            event_id = min(
                candidates,
                key=lambda item: (
                    events_by_id[item].first_seen_seconds,
                    item,
                ),
            )
            remaining.remove(event_id)
            event = events_by_id[event_id]
            event.sequence_index = len(ordered) + 1
            ordered.append(event)
            for neighbor in adjacency[event_id]:
                if neighbor in remaining:
                    indegree[neighbor] -= 1
        return ordered


def parse_crop(value: str) -> Box:
    try:
        x, y, width, height = (int(part) for part in value.split(","))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("crop must be x,y,width,height") from exc
    if min(x, y) < 0 or min(width, height) <= 0:
        raise argparse.ArgumentTypeError(
            "crop coordinates must be non-negative and size must be positive"
        )
    return Box(x, y, width, height)


def clamp_crop(crop: Box, frame_width: int, frame_height: int) -> Box:
    x = min(crop.x, frame_width - 1)
    y = min(crop.y, frame_height - 1)
    return Box(
        x=x,
        y=y,
        w=max(1, min(crop.w, frame_width - x)),
        h=max(1, min(crop.h, frame_height - y)),
    )


def timeline_crop(path: Path, frame_width: int, frame_height: int) -> Box:
    data = json.loads(path.read_text(encoding="utf-8"))
    boxes = []
    for sample in data.get("samples", []):
        raw = sample.get("layout_box") or sample.get("crop")
        if raw:
            boxes.append(Box(raw["x"], raw["y"], raw["w"], raw["h"]))
    if not boxes:
        raise CommandError(f"Crop timeline contains no detected regions: {path}")
    padding = int(round(frame_width * 0.02))
    x1 = max(0, min(box.x for box in boxes) - padding)
    x2 = min(frame_width, max(box.x2 for box in boxes) + padding)
    return Box(x1, 0, max(1, x2 - x1), frame_height)


def probe_video(path: Path) -> dict[str, Any]:
    if shutil.which("ffprobe") is None:
        raise CommandError("Required command not found: ffprobe")
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise CommandError(completed.stderr.strip() or f"Could not probe video: {path}")
    payload = json.loads(completed.stdout)
    if not payload.get("streams"):
        raise CommandError(f"Video stream not found: {path}")
    stream = payload["streams"][0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "duration": float(payload["format"]["duration"]),
    }


def _read_exact(stream: Any, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def iter_cropped_frames(
    video_path: Path,
    crop: Box,
    fps: float,
    start_seconds: float,
    end_seconds: float,
) -> Iterator[tuple[float, Any]]:
    if shutil.which("ffmpeg") is None:
        raise CommandError("Required command not found: ffmpeg")
    import numpy as np

    duration = max(0.0, end_seconds - start_seconds)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_seconds:.6f}",
        "-i",
        str(video_path),
        "-t",
        f"{duration:.6f}",
        "-vf",
        f"fps={fps:.8f},crop={crop.w}:{crop.h}:{crop.x}:{crop.y}",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    stderr_file = tempfile.TemporaryFile()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr_file)
    assert process.stdout is not None
    frame_size = crop.w * crop.h * 3
    frame_index = 0
    reached_eof = False
    try:
        while True:
            raw = _read_exact(process.stdout, frame_size)
            if not raw:
                reached_eof = True
                break
            if len(raw) != frame_size:
                raise CommandError(
                    f"FFmpeg returned a partial frame ({len(raw)}/{frame_size} bytes)"
                )
            image = np.frombuffer(raw, dtype=np.uint8).reshape((crop.h, crop.w, 3))
            yield start_seconds + frame_index / fps, image
            frame_index += 1
    finally:
        process.stdout.close()
        if not reached_eof and process.poll() is None:
            process.terminate()
        try:
            return_code = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            return_code = process.wait()
        stderr_file.seek(0)
        stderr = stderr_file.read().decode("utf-8", errors="replace")
        stderr_file.close()
    if return_code != 0:
        raise CommandError(f"FFmpeg failed for {video_path}: {stderr.strip()[-4000:]}")


def frame_signature(image: Any) -> Any:
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)


def signature_difference(left: Any, right: Any) -> float:
    import numpy as np

    return float(np.abs(left.astype(np.int16) - right.astype(np.int16)).mean() / 255.0)


def rows_from_paddle_output(
    output: Any,
    scale: float,
    min_confidence: float,
) -> list[OcrRow]:
    payload = output.json if hasattr(output, "json") else output
    result = payload.get("res", payload)
    texts = result.get("rec_texts", [])
    scores = result.get("rec_scores", [])
    coordinates = result.get("rec_boxes", [])
    boxes = []
    for text, score, coordinate in zip(texts, scores, coordinates):
        cleaned = re.sub(r"\s+", " ", str(text)).strip()
        confidence = float(score)
        if not cleaned or confidence < min_confidence:
            continue
        x1, y1, x2, y2 = (int(round(float(value))) for value in coordinate)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append(OcrBox(cleaned, confidence, x1, y1, x2, y2))
    rows = group_ocr_boxes(boxes, scale)
    if rows:
        heights = sorted(row.h for row in rows)
        median_height = heights[len(heights) // 2]
        rows = [row for row in rows if row.h >= median_height * 0.5]
    if scale == 1.0:
        return rows
    return [
        OcrRow(
            text=row.text,
            confidence=row.confidence,
            x=int(round(row.x / scale)),
            y=int(round(row.y / scale)),
            w=max(1, int(round(row.w / scale))),
            h=max(1, int(round(row.h / scale))),
        )
        for row in rows
    ]


class PaddleBackend:
    def __init__(
        self,
        device: str,
        cache_dir: Path,
        scale: float,
        min_confidence: float,
        recognition_batch_size: int,
    ) -> None:
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache_dir.resolve()))
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        import paddle
        from paddleocr import PaddleOCR

        if device.startswith("gpu") and (
            not paddle.device.is_compiled_with_cuda()
            or paddle.device.cuda.device_count() == 0
        ):
            raise CommandError("Paddle cannot access a CUDA GPU")
        self.scale = scale
        self.min_confidence = min_confidence
        self.pipeline = PaddleOCR(
            text_detection_model_name="PP-OCRv5_server_det",
            text_recognition_model_name="korean_PP-OCRv5_mobile_rec",
            text_recognition_batch_size=recognition_batch_size,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device=device,
            enable_mkldnn=False,
        )

    def predict_rows(self, images: list[Any]) -> list[list[OcrRow]]:
        import cv2

        scaled_images = images
        if self.scale != 1.0:
            scaled_images = [
                cv2.resize(
                    image,
                    None,
                    fx=self.scale,
                    fy=self.scale,
                    interpolation=cv2.INTER_CUBIC,
                )
                for image in images
            ]
        outputs = list(self.pipeline.predict(scaled_images))
        if len(outputs) != len(images):
            raise CommandError(
                f"PaddleOCR returned {len(outputs)} results for {len(images)} frames"
            )
        return [
            rows_from_paddle_output(output, self.scale, self.min_confidence)
            for output in outputs
        ]


def write_events(output_dir: Path, events: list[ChatEvent]) -> None:
    clean_events = [event for event in events if event_quality(event)[0] == "accepted"]
    for stem, selected_events in (("chat", events), ("chat.clean", clean_events)):
        jsonl_path = output_dir / f"{stem}.jsonl"
        jsonl_temp = jsonl_path.with_suffix(".jsonl.tmp")
        with jsonl_temp.open("w", encoding="utf-8") as file:
            for event in selected_events:
                file.write(json.dumps(event.to_json(), ensure_ascii=False) + "\n")
        jsonl_temp.replace(jsonl_path)

        text_path = output_dir / f"{stem}.txt"
        text_temp = text_path.with_suffix(".txt.tmp")
        with text_temp.open("w", encoding="utf-8") as file:
            for event in selected_events:
                file.write(f"[{timecode(event.first_seen_seconds)}] {event.text}\n")
        text_temp.replace(text_path)


def iter_observations(path: Path) -> Iterator[tuple[float, list[OcrRow]]]:
    try:
        file = gzip.open(path, "rt", encoding="utf-8")
    except OSError as exc:
        raise CommandError(f"Could not open observations: {path}: {exc}") from exc
    with file:
        for line_number, line in enumerate(file, start=1):
            try:
                payload = json.loads(line)
                rows = [
                    OcrRow(
                        text=str(item["text"]),
                        confidence=float(item["confidence"]),
                        x=int(item["bbox"]["x"]),
                        y=int(item["bbox"]["y"]),
                        w=int(item["bbox"]["w"]),
                        h=int(item["bbox"]["h"]),
                    )
                    for item in payload["rows"]
                ]
                yield float(payload["time_seconds"]), rows
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise CommandError(
                    f"Invalid observation at {path}:{line_number}: {exc}"
                ) from exc


def reconcile_observations(
    path: Path,
    match_threshold: float,
    grace_seconds: float,
    top_edge_margin: int,
    question_grace_seconds: float = 6.0,
) -> tuple[list[ChatEvent], int]:
    tracker = TemporalRowTracker(
        match_threshold,
        grace_seconds,
        top_edge_margin,
        question_grace_seconds,
    )
    observation_count = 0
    last_timestamp = 0.0
    for timestamp, rows in iter_observations(path):
        tracker.update(timestamp, rows)
        observation_count += 1
        last_timestamp = timestamp
    return tracker.finish(last_timestamp), observation_count


def extract_video(
    video_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
    backend: PaddleBackend,
    crop_timeline: Path | None = None,
) -> dict[str, Any]:
    video_path = video_path.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = probe_video(video_path)
    start_seconds = max(0.0, args.start)
    end_seconds = metadata["duration"] if args.end is None else min(args.end, metadata["duration"])
    if end_seconds <= start_seconds:
        raise CommandError("Selected time range is empty")

    if args.crop is not None:
        crop = clamp_crop(args.crop, metadata["width"], metadata["height"])
        crop_source = "explicit"
    elif crop_timeline is not None:
        crop = timeline_crop(crop_timeline, metadata["width"], metadata["height"])
        crop_source = str(crop_timeline)
    else:
        width = max(1, int(round(metadata["width"] * args.right_fraction)))
        crop = Box(metadata["width"] - width, 0, width, metadata["height"])
        crop_source = "right_fraction"

    tracker = TemporalRowTracker(
        args.match_threshold,
        args.grace_seconds,
        args.top_edge_margin,
        args.question_grace_seconds,
    )
    observations_path = output_dir / "observations.jsonl.gz"
    observations_temp = observations_path.with_name(f"{observations_path.name}.tmp")
    observations_file = None
    if args.save_observations:
        observations_file = gzip.open(observations_temp, "wt", encoding="utf-8")

    pending_images: list[Any] = []
    pending_times: list[float] = []
    last_selected_signature = None
    last_ocr_seconds: float | None = None
    decoded_frames = 0
    selected_frames = 0
    ocr_seconds = 0.0
    started = perf_counter()

    def flush_pending() -> None:
        nonlocal ocr_seconds
        if not pending_images:
            return
        ocr_started = perf_counter()
        batches = backend.predict_rows(pending_images)
        ocr_seconds += perf_counter() - ocr_started
        for timestamp, rows in zip(pending_times, batches):
            tracker.update(timestamp, rows)
            if observations_file is not None:
                observations_file.write(
                    json.dumps(
                        {
                            "time_seconds": round(timestamp, 3),
                            "timecode": timecode(timestamp),
                            "rows": [row.to_json() for row in rows],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        pending_images.clear()
        pending_times.clear()

    try:
        for timestamp, image in iter_cropped_frames(
            video_path,
            crop,
            args.fps,
            start_seconds,
            end_seconds,
        ):
            decoded_frames += 1
            signature = frame_signature(image)
            difference = (
                1.0
                if last_selected_signature is None
                else signature_difference(last_selected_signature, signature)
            )
            forced = (
                last_ocr_seconds is None
                or timestamp - last_ocr_seconds >= args.max_ocr_gap_seconds
            )
            if args.change_threshold <= 0 or difference >= args.change_threshold or forced:
                pending_images.append(image.copy())
                pending_times.append(timestamp)
                last_selected_signature = signature
                last_ocr_seconds = timestamp
                selected_frames += 1
            if len(pending_images) >= args.batch_size:
                flush_pending()
            if decoded_frames % max(1, int(args.fps * 60)) == 0:
                print(
                    f"{video_path.name}: {timecode(timestamp)} "
                    f"decoded={decoded_frames} ocr={selected_frames}",
                    flush=True,
                )
        flush_pending()
    finally:
        if observations_file is not None:
            observations_file.close()

    events = tracker.finish(end_seconds)
    write_events(output_dir, events)
    clean_event_count = sum(event_quality(event)[0] == "accepted" for event in events)
    if args.save_observations:
        observations_temp.replace(observations_path)

    elapsed = perf_counter() - started
    summary = {
        "schema_version": 1,
        "video_path": str(video_path),
        "video": metadata,
        "range": {"start_seconds": start_seconds, "end_seconds": end_seconds},
        "crop": crop.to_json(),
        "crop_source": crop_source,
        "settings": extraction_settings(args),
        "counts": {
            "decoded_frames": decoded_frames,
            "ocr_frames": selected_frames,
            "chat_events": len(events),
            "clean_chat_events": clean_event_count,
        },
        "timing": {
            "elapsed_seconds": round(elapsed, 3),
            "ocr_seconds": round(ocr_seconds, 3),
            "source_seconds_per_wall_second": round(
                (end_seconds - start_seconds) / elapsed, 3
            )
            if elapsed
            else None,
        },
        "outputs": {
            "chat_jsonl": "chat.jsonl",
            "chat_text": "chat.txt",
            "clean_chat_jsonl": "chat.clean.jsonl",
            "clean_chat_text": "chat.clean.txt",
            "observations": "observations.jsonl.gz" if args.save_observations else None,
        },
    }
    write_json_atomic(output_dir / "summary.json", summary)
    return summary


def extraction_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "fps": args.fps,
        "scale": args.scale,
        "batch_size": args.batch_size,
        "recognition_batch_size": args.recognition_batch_size,
        "device": args.device,
        "min_confidence": args.min_confidence,
        "change_threshold": args.change_threshold,
        "max_ocr_gap_seconds": args.max_ocr_gap_seconds,
        "match_threshold": args.match_threshold,
        "grace_seconds": args.grace_seconds,
        "top_edge_margin": args.top_edge_margin,
        "question_grace_seconds": args.question_grace_seconds,
        "right_fraction": args.right_fraction,
        "crop": args.crop.to_json() if args.crop else None,
        "save_observations": args.save_observations,
    }


def create_backend(args: argparse.Namespace) -> PaddleBackend:
    return PaddleBackend(
        device=args.device,
        cache_dir=Path(args.model_cache).expanduser().resolve(),
        scale=args.scale,
        min_confidence=args.min_confidence,
        recognition_batch_size=args.recognition_batch_size,
    )


def extract_command(args: argparse.Namespace) -> int:
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.is_file():
        raise CommandError(f"Video not found: {video_path}")
    timeline = Path(args.crop_timeline).expanduser().resolve() if args.crop_timeline else None
    if timeline is not None and not timeline.is_file():
        raise CommandError(f"Crop timeline not found: {timeline}")
    backend = create_backend(args)
    output_dir = Path(args.output).expanduser().resolve()
    summary = extract_video(video_path, output_dir, args, backend, timeline)
    print(f"Wrote {output_dir / 'chat.jsonl'}")
    print(
        f"Events: {summary['counts']['chat_events']}, "
        f"speed: {summary['timing']['source_seconds_per_wall_second']}x realtime"
    )
    return 0


def reconcile_command(args: argparse.Namespace) -> int:
    observations_path = Path(args.observations).expanduser().resolve()
    if not observations_path.is_file():
        raise CommandError(f"Observations not found: {observations_path}")
    output_dir = (
        Path(args.output).expanduser().resolve()
        if args.output
        else observations_path.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    events, observation_count = reconcile_observations(
        observations_path,
        args.match_threshold,
        args.grace_seconds,
        args.top_edge_margin,
        args.question_grace_seconds,
    )
    write_events(output_dir, events)
    clean_event_count = sum(event_quality(event)[0] == "accepted" for event in events)

    summary_path = output_dir / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"schema_version": 1, "counts": {}, "outputs": {}}
    summary.setdefault("counts", {})["chat_events"] = len(events)
    summary["counts"]["clean_chat_events"] = clean_event_count
    summary.setdefault("outputs", {}).update(
        {
            "chat_jsonl": "chat.jsonl",
            "chat_text": "chat.txt",
            "clean_chat_jsonl": "chat.clean.jsonl",
            "clean_chat_text": "chat.clean.txt",
        }
    )
    summary["reconciliation"] = {
        "observations_path": str(observations_path),
        "observation_frames": observation_count,
        "match_threshold": args.match_threshold,
        "grace_seconds": args.grace_seconds,
        "top_edge_margin": args.top_edge_margin,
        "question_grace_seconds": args.question_grace_seconds,
    }
    write_json_atomic(summary_path, summary)
    print(f"Wrote {output_dir / 'chat.jsonl'} from {observation_count} observations")
    print(f"Events: {len(events)}")
    return 0


def find_crop_timeline(
    video_path: Path,
    input_root: Path,
    timeline_roots: Iterable[Path],
) -> Path | None:
    relative_path = video_path.relative_to(input_root)
    for root in timeline_roots:
        candidate = root / relative_path.parent / f"{relative_path.name}.ocr" / "crop_timeline.json"
        if candidate.is_file():
            return candidate
    return None


def select_video_shard(
    videos: list[Path],
    shard_count: int,
    shard_index: int,
) -> list[Path]:
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise CommandError("shard index must be in [0, shard count)")
    return videos[shard_index::shard_count]


def build_extract_worker_command(
    video_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
    crop_timeline: Path | None,
) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "extract",
        str(video_path),
        "--output",
        str(output_dir),
        "--right-fraction",
        str(args.right_fraction),
        "--start",
        str(args.start),
        "--fps",
        str(args.fps),
        "--scale",
        str(args.scale),
        "--batch-size",
        str(args.batch_size),
        "--recognition-batch-size",
        str(args.recognition_batch_size),
        "--device",
        args.device,
        "--model-cache",
        args.model_cache,
        "--min-confidence",
        str(args.min_confidence),
        "--change-threshold",
        str(args.change_threshold),
        "--max-ocr-gap-seconds",
        str(args.max_ocr_gap_seconds),
        "--match-threshold",
        str(args.match_threshold),
        "--grace-seconds",
        str(args.grace_seconds),
        "--top-edge-margin",
        str(args.top_edge_margin),
        "--question-grace-seconds",
        str(args.question_grace_seconds),
    ]
    if args.crop is not None:
        command.extend(
            ["--crop", f"{args.crop.x},{args.crop.y},{args.crop.w},{args.crop.h}"]
        )
    if args.end is not None:
        command.extend(["--end", str(args.end)])
    if crop_timeline is not None:
        command.extend(["--crop-timeline", str(crop_timeline)])
    if not args.save_observations:
        command.append("--no-observations")
    return command


def batch_command(args: argparse.Namespace) -> int:
    input_root, videos = collect_video_paths(args.inputs, args.extensions)
    videos = select_video_shard(videos, args.shard_count, args.shard_index)
    if not videos:
        raise CommandError("Selected shard contains no videos")
    output_root = Path(args.output).expanduser().resolve()
    timeline_roots = [Path(value).expanduser().resolve() for value in args.timeline_roots]

    def process(video_path: Path, video_output: Path) -> None:
        timeline = find_crop_timeline(video_path, input_root, timeline_roots)
        completed = subprocess.run(
            build_extract_worker_command(video_path, video_output, args, timeline)
        )
        if completed.returncode != 0:
            raise CommandError(
                f"OCR worker exited with status {completed.returncode}: {video_path}"
            )

    settings = extraction_settings(args)
    settings["timeline_roots"] = [str(path) for path in timeline_roots]
    settings["shard_count"] = args.shard_count
    settings["shard_index"] = args.shard_index
    manifest = run_video_batch(
        videos,
        input_root,
        output_root,
        process,
        resume=args.resume,
        settings=settings,
    )
    print(f"Wrote {output_root / 'batch_manifest.json'}")
    print(
        f"Completed: {manifest['completed']}/{manifest['total']} "
        f"(success={manifest['succeeded']}, failed={manifest['failed']})"
    )
    return 1 if manifest["failed"] else 0


def add_extraction_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--crop", type=parse_crop, default=None, help="x,y,width,height")
    parser.add_argument("--right-fraction", type=float, default=0.40)
    parser.add_argument("--start", type=parse_time, default=0.0)
    parser.add_argument("--end", type=parse_time, default=None)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--recognition-batch-size", type=int, default=32)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--model-cache", default=".PaddleOCR")
    parser.add_argument("--min-confidence", type=float, default=0.40)
    parser.add_argument(
        "--change-threshold",
        type=float,
        default=0.0,
        help="mean normalized pixel difference; 0 OCRs every sampled frame",
    )
    parser.add_argument("--max-ocr-gap-seconds", type=float, default=1.0)
    parser.add_argument("--match-threshold", type=float, default=0.55)
    parser.add_argument("--grace-seconds", type=float, default=1.5)
    parser.add_argument("--top-edge-margin", type=int, default=2)
    parser.add_argument("--question-grace-seconds", type=float, default=6.0)
    parser.add_argument(
        "--no-observations",
        dest="save_observations",
        action="store_false",
        help="do not save compressed per-frame OCR observations",
    )
    parser.set_defaults(save_observations=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract time-ordered video chat logs with GPU PaddleOCR."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="extract one video")
    extract.add_argument("video")
    extract.add_argument("-o", "--output", default="runs/paddle_extract")
    extract.add_argument("--crop-timeline", default=None)
    add_extraction_arguments(extract)
    extract.set_defaults(func=extract_command)

    batch = subparsers.add_parser("batch", help="extract files or directories")
    batch.add_argument("inputs", nargs="+")
    batch.add_argument("-o", "--output", default="runs/paddle_batch")
    batch.add_argument("--extensions", nargs="+", default=list(VIDEO_EXTENSIONS))
    batch.add_argument("--timeline-root", dest="timeline_roots", action="append", default=[])
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--shard-count", type=int, default=1)
    batch.add_argument("--shard-index", type=int, default=0)
    add_extraction_arguments(batch)
    batch.set_defaults(func=batch_command)

    reconcile = subparsers.add_parser(
        "reconcile",
        help="rebuild chat events from saved OCR observations without rerunning OCR",
    )
    reconcile.add_argument("observations")
    reconcile.add_argument("-o", "--output", default=None)
    reconcile.add_argument("--match-threshold", type=float, default=0.55)
    reconcile.add_argument("--grace-seconds", type=float, default=1.5)
    reconcile.add_argument("--top-edge-margin", type=int, default=2)
    reconcile.add_argument("--question-grace-seconds", type=float, default=6.0)
    reconcile.set_defaults(func=reconcile_command)
    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    positive_values = {
        name: getattr(args, attribute)
        for name, attribute in {
            "fps": "fps",
            "scale": "scale",
            "batch size": "batch_size",
            "recognition batch size": "recognition_batch_size",
            "max OCR gap": "max_ocr_gap_seconds",
            "grace seconds": "grace_seconds",
            "question grace seconds": "question_grace_seconds",
        }.items()
        if hasattr(args, attribute)
    }
    invalid = [name for name, value in positive_values.items() if value <= 0]
    if invalid:
        raise CommandError(f"Values must be positive: {', '.join(invalid)}")
    if hasattr(args, "right_fraction") and not 0 < args.right_fraction <= 1:
        raise CommandError("right fraction must be in (0, 1]")
    if (
        hasattr(args, "min_confidence")
        and not 0 <= args.min_confidence <= 1
        or not 0 <= args.match_threshold <= 1
    ):
        raise CommandError("confidence and match thresholds must be between 0 and 1")
    if hasattr(args, "change_threshold") and args.change_threshold < 0:
        raise CommandError("change threshold cannot be negative")
    if args.top_edge_margin < 0:
        raise CommandError("top edge margin cannot be negative")
    if hasattr(args, "shard_count") and (
        args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count
    ):
        raise CommandError("shard index must be in [0, shard count)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_arguments(args)
        return args.func(args)
    except CommandError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
