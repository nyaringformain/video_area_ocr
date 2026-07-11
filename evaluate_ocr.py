#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any


EMOTE_RE = re.compile(r"\{:[^{}]+:\}")


def normalize_text(text: str) -> str:
    text = EMOTE_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", "", text).strip()


def parse_crop(value: str) -> tuple[int, int, int, int]:
    try:
        x, y, width, height = (int(part) for part in value.split(","))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("crop must be x,y,width,height") from exc
    if min(x, y) < 0 or min(width, height) <= 0:
        raise argparse.ArgumentTypeError("crop coordinates must be non-negative and size must be positive")
    return x, y, width, height


def parse_scales(value: str) -> list[float]:
    try:
        scales = [float(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("scales must be comma-separated numbers") from exc
    if not scales or min(scales) <= 0:
        raise argparse.ArgumentTypeError("scales must be positive")
    return scales


def load_messages(paths: list[Path]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            data = json.load(file)
        content = (data or {}).get("content") or {}
        messages.extend(content.get("previousVideoChats") or [])
        messages.extend(content.get("videoChats") or [])

    unique: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for message in sorted(messages, key=lambda item: int(item.get("playerMessageTime", 0))):
        key = (
            message.get("playerMessageTime"),
            message.get("messageTime"),
            message.get("userIdHash"),
            message.get("content"),
        )
        if key not in seen:
            seen.add(key)
            unique.append(message)
    return unique


def eligible_messages(
    messages: list[dict[str, Any]],
    min_gap_seconds: float,
) -> list[dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    for index, message in enumerate(messages[:-1]):
        text = normalize_text(str(message.get("content") or ""))
        if len(text) < 2 or not any(character.isalnum() for character in text):
            continue
        time_ms = int(message.get("playerMessageTime", 0))
        next_time_ms = int(messages[index + 1].get("playerMessageTime", 0))
        if next_time_ms - time_ms < min_gap_seconds * 1000:
            continue
        eligible.append(
            {
                "message_time_seconds": time_ms / 1000,
                "gap_seconds": (next_time_ms - time_ms) / 1000,
                "ground_truth": text,
            }
        )

    return eligible


def select_samples(
    messages: list[dict[str, Any]],
    duration_seconds: float,
    start_seconds: float,
    interval_seconds: float,
    min_gap_seconds: float,
) -> list[dict[str, Any]]:
    eligible = eligible_messages(messages, min_gap_seconds)
    samples: list[dict[str, Any]] = []
    anchor = start_seconds
    cursor = 0
    while anchor < duration_seconds:
        while cursor < len(eligible) and eligible[cursor]["message_time_seconds"] < anchor:
            cursor += 1
        if cursor >= len(eligible):
            break
        sample = dict(eligible[cursor])
        sample["anchor_seconds"] = anchor
        samples.append(sample)
        anchor += interval_seconds
    return samples


def select_stratified_random_samples(
    messages: list[dict[str, Any]],
    duration_seconds: float,
    display_offset_seconds: float,
    min_gap_seconds: float,
    sample_count: int,
    stratum_seconds: float,
    seed: int,
) -> list[dict[str, Any]]:
    eligible = [
        sample
        for sample in eligible_messages(messages, min_gap_seconds)
        if sample["message_time_seconds"] + display_offset_seconds < duration_seconds
    ]
    if sample_count > len(eligible):
        raise ValueError(f"Requested {sample_count} samples, but only {len(eligible)} are eligible")

    stratum_count = math.ceil(duration_seconds / stratum_seconds)
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(stratum_count)]
    for sample in eligible:
        index = min(int(sample["message_time_seconds"] // stratum_seconds), stratum_count - 1)
        sample = dict(sample)
        sample["stratum_index"] = index
        buckets[index].append(sample)

    rng = random.Random(seed)
    base_quota, remainder = divmod(sample_count, stratum_count)
    selected: list[dict[str, Any]] = []
    selected_times: set[float] = set()
    for index, bucket in enumerate(buckets):
        quota = base_quota + (1 if index < remainder else 0)
        for sample in rng.sample(bucket, min(quota, len(bucket))):
            selected.append(sample)
            selected_times.add(sample["message_time_seconds"])

    if len(selected) < sample_count:
        remaining = [
            sample
            for bucket in buckets
            for sample in bucket
            if sample["message_time_seconds"] not in selected_times
        ]
        selected.extend(rng.sample(remaining, sample_count - len(selected)))
    return sorted(selected, key=lambda sample: sample["message_time_seconds"])


def select_burst_samples_with_metadata(
    messages: list[dict[str, Any]],
    duration_seconds: float,
    display_offset_seconds: float,
    window_seconds: float,
    min_messages: int,
    max_messages: int,
    stratum_seconds: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    window_milliseconds = int(round(window_seconds * 1000))
    display_offset_milliseconds = int(round(display_offset_seconds * 1000))
    stratum_milliseconds = int(round(stratum_seconds * 1000))
    if min(window_milliseconds, stratum_milliseconds) <= 0:
        raise ValueError("Burst window and stratum must be at least one millisecond")
    samples: list[dict[str, Any]] = []
    qualifying_anchor_count = 0
    window_start = 0
    last_anchor_milliseconds: int | None = None
    anchor_indices = [
        index
        for index, message in enumerate(messages)
        if index + 1 == len(messages)
        or int(messages[index + 1].get("playerMessageTime", 0))
        != int(message.get("playerMessageTime", 0))
    ]
    for index in anchor_indices:
        message = messages[index]
        anchor_milliseconds = int(message.get("playerMessageTime", 0))
        anchor_seconds = anchor_milliseconds / 1000
        while (
            window_start < index
            and int(messages[window_start].get("playerMessageTime", 0))
            <= anchor_milliseconds - window_milliseconds
        ):
            window_start += 1
        burst_messages = messages[window_start : index + 1]
        if len(burst_messages) < min_messages:
            continue
        frame_time_milliseconds = anchor_milliseconds + display_offset_milliseconds
        if not 0 <= frame_time_milliseconds < duration_seconds * 1000:
            continue
        qualifying_anchor_count += 1
        if (
            last_anchor_milliseconds is not None
            and anchor_milliseconds - last_anchor_milliseconds < window_milliseconds
        ):
            continue

        normalized_messages = []
        for burst_message in burst_messages:
            text = normalize_text(str(burst_message.get("content") or ""))
            if text:
                normalized_messages.append(
                    {
                        "message_time_seconds": int(burst_message.get("playerMessageTime", 0)) / 1000,
                        "ground_truth": text,
                    }
                )
        if not normalized_messages:
            continue
        normalized_text_event_count = len(normalized_messages)
        references = normalized_messages[-max_messages:]
        samples.append(
            {
                "message_time_seconds": anchor_seconds,
                "window_start_seconds": (anchor_milliseconds - window_milliseconds) / 1000,
                "window_end_seconds": anchor_seconds,
                "raw_event_count": len(burst_messages),
                "non_text_event_count": len(burst_messages) - normalized_text_event_count,
                "normalized_text_event_count": normalized_text_event_count,
                "truncated_text_event_count": max(0, normalized_text_event_count - max_messages),
                "scored_reference_count": len(references),
                "ground_truth_messages": references,
                "stratum_index": anchor_milliseconds // stratum_milliseconds,
            }
        )
        last_anchor_milliseconds = anchor_milliseconds

    metadata = {
        "qualifying_anchor_count": qualifying_anchor_count,
        "selected_window_count": len(samples),
        "selection_algorithm": "earliest-finish greedy maximum-cardinality non-overlapping windows",
        "window_bounds": "(anchor-window, anchor]",
        "minimum_anchor_gap_seconds": window_seconds,
        "frame_time_rule": "anchor_seconds + display_offset_seconds",
        "frame_exclusion_rule": "frame_time_seconds outside [0, video_duration_seconds)",
        "raw_event_count": sum(sample["raw_event_count"] for sample in samples),
        "normalized_text_event_count": sum(
            sample["normalized_text_event_count"] for sample in samples
        ),
        "scored_reference_count": sum(sample["scored_reference_count"] for sample in samples),
        "non_text_event_count": sum(sample["non_text_event_count"] for sample in samples),
        "truncated_text_event_count": sum(
            sample["truncated_text_event_count"] for sample in samples
        ),
        "truncated_window_count": sum(sample["truncated_text_event_count"] > 0 for sample in samples),
        "windows_below_minimum_scored_references": sum(
            sample["scored_reference_count"] < min_messages for sample in samples
        ),
    }
    return samples, metadata


def select_burst_samples(
    messages: list[dict[str, Any]],
    duration_seconds: float,
    display_offset_seconds: float,
    window_seconds: float,
    min_messages: int,
    max_messages: int,
    stratum_seconds: float,
) -> list[dict[str, Any]]:
    samples, _metadata = select_burst_samples_with_metadata(
        messages,
        duration_seconds,
        display_offset_seconds,
        window_seconds,
        min_messages,
        max_messages,
        stratum_seconds,
    )
    return samples


def extract_crop(
    video_path: Path,
    seconds: float,
    crop: tuple[int, int, int, int],
    output_path: Path,
) -> None:
    x, y, width, height = crop
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{seconds:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"crop={width}:{height}:{x}:{y}",
        str(output_path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0 or not output_path.is_file():
        detail = completed.stderr.strip() or "ffmpeg produced no frame"
        raise RuntimeError(f"Could not extract {seconds:.3f}s: {detail}")


def levenshtein(left: str, right: str) -> int:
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


def preprocess_image(image: Any, mode: str) -> Any:
    import cv2

    if mode == "none":
        return image
    if mode == "gray":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode.startswith("threshold"):
        threshold = int(mode.removeprefix("threshold"))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
    if mode == "sharpen":
        blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
        return cv2.addWeighted(image, 1.8, blurred, -0.8, 0)
    raise ValueError(f"Unknown preprocessing mode: {mode}")


def ocr_rows(
    reader: Any,
    image: Any,
    scale: float,
    preprocess: str = "none",
    decoder: str = "greedy",
) -> list[str]:
    import cv2

    image = preprocess_image(image, preprocess)
    scaled = image
    if scale != 1.0:
        scaled = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    results = reader.readtext(scaled, detail=1, paragraph=False, decoder=decoder, beamWidth=10)
    if not results:
        return []

    boxes = []
    for points, text, _confidence in results:
        normalized = normalize_text(str(text))
        if not normalized:
            continue
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        height = max(ys) - min(ys)
        boxes.append(
            {
                "x": min(xs),
                "x2": max(xs),
                "cy": (min(ys) + max(ys)) / 2,
                "height": height,
                "text": normalized,
            }
        )
    return group_rows(boxes, scale)


def group_rows(boxes: list[dict[str, Any]], scale: float) -> list[str]:
    if not boxes:
        return []
    heights = sorted(box["height"] for box in boxes)
    median_height = heights[len(heights) // 2]
    tolerance = max(8 * scale, median_height * 0.6)
    grouped: list[list[dict[str, Any]]] = []
    centers: list[float] = []
    for box in sorted(boxes, key=lambda item: (item["cy"], item["x"])):
        if not grouped or abs(box["cy"] - centers[-1]) > tolerance:
            grouped.append([box])
            centers.append(box["cy"])
        else:
            grouped[-1].append(box)
            centers[-1] = sum(item["cy"] for item in grouped[-1]) / len(grouped[-1])
    rows = []
    max_gap = max(24 * scale, median_height * 1.5)
    for group in grouped:
        horizontal_groups: list[list[dict[str, Any]]] = []
        for item in sorted(group, key=lambda item: item["x"]):
            if not horizontal_groups or item["x"] - horizontal_groups[-1][-1]["x2"] > max_gap:
                horizontal_groups.append([item])
            else:
                horizontal_groups[-1].append(item)
        rows.extend("".join(item["text"] for item in items) for items in horizontal_groups)
    return rows


def paddle_ocr_rows(
    pipeline: Any,
    image: Any,
    scale: float,
    preprocess: str,
) -> list[str]:
    import cv2

    image = preprocess_image(image, preprocess)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    outputs = pipeline.predict(image)
    if not outputs:
        return []
    result = outputs[0].json["res"]
    boxes = []
    for text, coordinates in zip(result["rec_texts"], result["rec_boxes"]):
        normalized = normalize_text(str(text))
        if not normalized:
            continue
        x1, y1, x2, y2 = coordinates
        boxes.append(
            {
                "x": float(x1),
                "x2": float(x2),
                "cy": (float(y1) + float(y2)) / 2,
                "height": float(y2) - float(y1),
                "text": normalized,
            }
        )
    return group_rows(boxes, scale)


def classify_ocr_rows(rows: list[str]) -> dict[str, Any]:
    compact = re.sub(r"[^a-z0-9]+", "", "\n".join(rows).casefold())
    marker_checks = [
        ("minecraft", "minecraft" in compact),
        ("optifine", "optifine" in compact),
        ("integrated_server", "integratedserver" in compact),
        ("block_coordinates", re.search(r"bl(?:ock|[o0]{2}k)\d", compact) is not None),
        ("facing", "facing" in compact),
    ]
    debug_markers = [name for name, matched in marker_checks if matched]
    if "facing" in compact and "towards" in compact:
        screen_type = "debug_overlay"
    else:
        screen_type = "normal"
    return {
        "screen_type": screen_type,
        "row_count": len(rows),
        "debug_markers": debug_markers,
    }


def classify_screen(image: Any, rows: list[str]) -> dict[str, Any]:
    import cv2
    import numpy as np

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edge_ratio = float(np.count_nonzero(cv2.Canny(gray, 50, 150)) / gray.size)
    mean_saturation = float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    classification = classify_ocr_rows(rows)
    if edge_ratio < 0.01 and mean_saturation > 150:
        classification["screen_type"] = "loading_or_waiting"
    classification["edge_ratio"] = edge_ratio
    classification["mean_saturation"] = mean_saturation
    return classification


def best_match(ground_truth: str, rows: list[str]) -> dict[str, Any]:
    candidates = list(rows)
    candidates.extend(rows[index] + rows[index + 1] for index in range(len(rows) - 1))
    if not candidates:
        return {"text": "", "distance": len(ground_truth), "cer": 1.0, "rows": rows}
    text = min(candidates, key=lambda candidate: (levenshtein(ground_truth, candidate), len(candidate)))
    distance = levenshtein(ground_truth, text)
    return {
        "text": text,
        "distance": distance,
        "cer": distance / len(ground_truth),
        "rows": rows,
    }


def align_messages(
    ground_truth_messages: list[dict[str, Any]],
    rows: list[str],
    message_match_cer_threshold: float = 0.30,
) -> dict[str, Any]:
    ground_truths = [normalize_text(str(message["ground_truth"])) for message in ground_truth_messages]
    normalized_rows = [normalize_text(row) for row in rows if normalize_text(row)]
    row_count = len(normalized_rows)
    message_count = len(ground_truths)
    scores: list[list[tuple[int, int, int, int, int] | None]] = [
        [None] * (row_count + 1) for _ in range(message_count + 1)
    ]
    backpointers: list[list[tuple[int, int, str, int, int] | None]] = [
        [None] * (row_count + 1) for _ in range(message_count + 1)
    ]
    scores[0][0] = (0, 0, 0, 0, 0)

    def update(
        next_message: int,
        next_row: int,
        score: tuple[int, int, int, int, int],
        backpointer: tuple[int, int, str, int, int],
    ) -> None:
        if scores[next_message][next_row] is None or score < scores[next_message][next_row]:
            scores[next_message][next_row] = score
            backpointers[next_message][next_row] = backpointer

    for message_index in range(message_count + 1):
        for row_index in range(row_count + 1):
            score = scores[message_index][row_index]
            if score is None:
                continue
            if message_index < message_count:
                ground_truth = ground_truths[message_index]
                update(
                    message_index + 1,
                    row_index,
                    (score[0], score[1] + len(ground_truth), score[2], score[3], score[4]),
                    (message_index, row_index, "delete", 0, len(ground_truth)),
                )
            if row_index < row_count:
                row = normalized_rows[row_index]
                update(
                    message_index,
                    row_index + 1,
                    (score[0], score[1], score[2], score[3], score[4] + 1),
                    (message_index, row_index, "insert", 1, len(row)),
                )
            if message_index >= message_count:
                continue
            ground_truth = ground_truths[message_index]
            for span in (1, 2):
                if row_index + span > row_count:
                    continue
                text = "".join(normalized_rows[row_index : row_index + span])
                distance = levenshtein(ground_truth, text)
                cer = distance / len(ground_truth) if ground_truth else float(distance > 0)
                accepted = cer <= message_match_cer_threshold
                exact = distance == 0
                update(
                    message_index + 1,
                    row_index + span,
                    (
                        score[0] - int(accepted),
                        score[1] + distance,
                        score[2] - int(exact),
                        score[3] + int(span == 2),
                        score[4],
                    ),
                    (message_index, row_index, "substitute", span, distance),
                )

    operations: list[tuple[int, int, str, int, int]] = []
    message_index = message_count
    row_index = row_count
    while message_index or row_index:
        backpointer = backpointers[message_index][row_index]
        if backpointer is None:
            raise RuntimeError("Could not reconstruct burst alignment")
        operations.append(backpointer)
        message_index, row_index = backpointer[0], backpointer[1]
    operations.reverse()

    alignments: list[dict[str, Any]] = []
    insertions: list[dict[str, Any]] = []
    for previous_message, previous_row, operation, span, distance in operations:
        if operation == "insert":
            insertions.append(
                {
                    "row_index": previous_row,
                    "text": normalized_rows[previous_row],
                    "cost": distance,
                }
            )
            continue
        ground_truth = ground_truths[previous_message]
        row_indices = list(range(previous_row, previous_row + span))
        text = "".join(normalized_rows[index] for index in row_indices)
        cer = distance / len(ground_truth) if ground_truth else float(distance > 0)
        accepted = operation != "delete" and cer <= message_match_cer_threshold
        alignments.append(
            {
                "ground_truth_index": previous_message,
                "ground_truth": ground_truth,
                "message_time_seconds": ground_truth_messages[previous_message]["message_time_seconds"],
                "operation": "delete" if operation == "delete" else "match" if distance == 0 else "substitute",
                "row_indices": row_indices,
                "text": text,
                "distance": distance,
                "cer": cer,
                "accepted": accepted,
            }
        )

    characters = sum(len(ground_truth) for ground_truth in ground_truths)
    target_distance = sum(alignment["distance"] for alignment in alignments)
    true_positives = sum(alignment["accepted"] for alignment in alignments)
    predicted = sum(alignment["operation"] != "delete" for alignment in alignments) + len(insertions)
    false_negatives = message_count - true_positives
    false_positives = predicted - true_positives
    final_score = scores[message_count][row_count]
    if final_score is None:
        raise RuntimeError("Could not score burst alignment")
    full_alignment_cost = target_distance + sum(insertion["cost"] for insertion in insertions)
    return {
        "rows": normalized_rows,
        "alignments": alignments,
        "insertions": insertions,
        "characters": characters,
        "distance": target_distance,
        "cer": target_distance / characters if characters else 0.0,
        "alignment_cost": full_alignment_cost,
        "message_match_cer_threshold": message_match_cer_threshold,
        "message_counts": {
            "references": message_count,
            "predicted_spans": predicted,
            "accepted_matches": true_positives,
            "unmatched_or_rejected_predictions": false_positives,
            "missed_or_rejected_references": false_negatives,
        },
        "target_message_recall": true_positives / message_count if message_count else 0.0,
        "reference_window_alignment_precision": true_positives / predicted if predicted else 0.0,
    }


def summarize_single_message_samples(samples: list[dict[str, Any]], scale: float) -> dict[str, Any]:
    key = str(scale)
    total_characters = sum(len(sample["ground_truth"]) for sample in samples)
    total_distance = sum(sample["results"][key]["distance"] for sample in samples)
    exact = sum(sample["results"][key]["distance"] == 0 for sample in samples)
    within_30 = sum(sample["results"][key]["cer"] <= 0.30 for sample in samples)
    empty = sum(not sample["results"][key]["rows"] for sample in samples)
    return {
        "scale": scale,
        "samples": len(samples),
        "characters": total_characters,
        "character_error_rate": total_distance / total_characters if total_characters else 0.0,
        "character_accuracy": 1 - total_distance / total_characters if total_characters else 0.0,
        "exact_match_rate": exact / len(samples) if samples else 0.0,
        "cer_at_most_30_percent_rate": within_30 / len(samples) if samples else 0.0,
        "empty_ocr_samples": empty,
    }


def summarize(samples: list[dict[str, Any]], scale: float) -> dict[str, Any]:
    key = str(scale)
    summary = summarize_single_message_samples(samples, scale)
    screen_type_counts: dict[str, int] = {}
    for sample in samples:
        screen_type = sample["results"][key].get("classification", {}).get("screen_type", "unclassified")
        screen_type_counts[screen_type] = screen_type_counts.get(screen_type, 0) + 1
    visible_samples = [
        sample
        for sample in samples
        if sample["results"][key].get("classification", {}).get("screen_type") != "loading_or_waiting"
    ]
    normal_samples = [
        sample
        for sample in samples
        if sample["results"][key].get("classification", {}).get("screen_type") == "normal"
    ]
    summary["scope"] = "raw_all_selected_samples"
    summary["screen_type_counts"] = screen_type_counts
    summary["diagnostic_slices"] = {
        "excluding_loading_or_waiting_heuristic": summarize_single_message_samples(
            visible_samples, scale
        ),
        "excluding_loading_and_debug_heuristics": summarize_single_message_samples(
            normal_samples, scale
        ),
    }
    return summary


def summarize_burst_samples(
    samples: list[dict[str, Any]],
    scale: float,
    default_message_match_cer_threshold: float = 0.30,
) -> dict[str, Any]:
    key = str(scale)
    results = [sample["results"][key] for sample in samples]
    thresholds = {result["message_match_cer_threshold"] for result in results}
    if len(thresholds) > 1:
        raise ValueError("Cannot summarize burst results with different match thresholds")
    message_match_cer_threshold = next(
        iter(thresholds), default_message_match_cer_threshold
    )
    messages = sum(result["message_counts"]["references"] for result in results)
    characters = sum(result["characters"] for result in results)
    distance = sum(result["distance"] for result in results)
    true_positives = sum(result["message_counts"]["accepted_matches"] for result in results)
    false_positives = sum(
        result["message_counts"]["unmatched_or_rejected_predictions"] for result in results
    )
    false_negatives = sum(
        result["message_counts"]["missed_or_rejected_references"] for result in results
    )
    predicted = true_positives + false_positives
    exact = sum(
        alignment["operation"] == "match"
        for result in results
        for alignment in result["alignments"]
    )
    return {
        "scale": scale,
        "samples": len(samples),
        "messages": messages,
        "characters": characters,
        "distance": distance,
        "character_error_rate": distance / characters if characters else 0.0,
        "one_minus_character_error_rate": 1 - distance / characters if characters else 0.0,
        "exact_match_rate": exact / messages if messages else 0.0,
        "message_match_cer_threshold": message_match_cer_threshold,
        "empty_ocr_samples": sum(not result["rows"] for result in results),
        "reference_window_predictions": predicted,
        "accepted_message_matches": true_positives,
        "unmatched_or_rejected_predictions": false_positives,
        "missed_or_rejected_references": false_negatives,
        "target_message_recall": true_positives / messages if messages else 0.0,
        "reference_window_alignment_precision": true_positives / predicted if predicted else 0.0,
    }


def summarize_bursts(samples: list[dict[str, Any]], scale: float) -> dict[str, Any]:
    key = str(scale)
    summary = summarize_burst_samples(samples, scale)
    screen_type_counts: dict[str, int] = {}
    for sample in samples:
        screen_type = sample["results"][key]["classification"]["screen_type"]
        screen_type_counts[screen_type] = screen_type_counts.get(screen_type, 0) + 1
    visible_samples = [
        sample
        for sample in samples
        if sample["results"][key]["classification"]["screen_type"] != "loading_or_waiting"
    ]
    normal_samples = [
        sample
        for sample in samples
        if sample["results"][key]["classification"]["screen_type"] == "normal"
    ]
    summary["scope"] = "raw_all_selected_samples"
    summary["screen_type_counts"] = screen_type_counts
    message_match_cer_threshold = summary["message_match_cer_threshold"]
    summary["diagnostic_slices"] = {
        "excluding_loading_or_waiting_heuristic": summarize_burst_samples(
            visible_samples, scale, message_match_cer_threshold
        ),
        "excluding_loading_and_debug_heuristics": summarize_burst_samples(
            normal_samples, scale, message_match_cer_threshold
        ),
    }
    return summary


def create_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate OCR against Chzzk chat JSON chunks.")
    parser.add_argument("video")
    parser.add_argument("json_glob")
    parser.add_argument("--output", default="runs/ocr_eval")
    parser.add_argument("--crop", type=parse_crop, default=parse_crop("0,0,400,240"))
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--interval-minutes", type=float, default=30.0)
    parser.add_argument("--selection", choices=["interval", "stratified-random", "burst"], default="interval")
    parser.add_argument(
        "--sample-count",
        type=int,
        default=300,
        help="number of samples for stratified-random selection; burst evaluates every selected window",
    )
    parser.add_argument(
        "--stratum-minutes",
        type=float,
        default=30.0,
        help="stratified-random bucket size or burst diagnostic label width",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--min-gap-seconds", type=float, default=6.0)
    parser.add_argument("--burst-window-seconds", type=float, default=5.0)
    parser.add_argument("--burst-min-messages", type=int, default=4)
    parser.add_argument("--burst-max-messages", type=int, default=5)
    parser.add_argument("--display-offset-seconds", type=float, default=5.0)
    parser.add_argument("--scales", type=parse_scales, default=parse_scales("1,1.5,2"))
    parser.add_argument("--engine", choices=["easyocr", "paddleocr"], default="easyocr")
    parser.add_argument("--preprocess", default="none")
    parser.add_argument("--decoder", choices=["greedy", "beamsearch"], default="greedy")
    parser.add_argument("--langs", nargs="+", default=["ko", "en"])
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--gpu", dest="gpu", action="store_true")
    device_group.add_argument("--cpu", dest="gpu", action="store_false")
    parser.set_defaults(gpu=None)
    return parser


def main() -> int:
    args = create_argument_parser().parse_args()

    video_path = Path(args.video).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    paths = sorted(Path().glob(args.json_glob))
    if not paths:
        raise RuntimeError(f"No JSON chunks matched: {args.json_glob}")

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    duration_seconds = float(probe.stdout.strip())
    messages = load_messages(paths)
    burst_selection_metadata = None
    if args.selection == "interval":
        samples = select_samples(
            messages,
            duration_seconds,
            args.start_seconds,
            args.interval_minutes * 60,
            args.min_gap_seconds,
        )
    elif args.selection == "stratified-random":
        samples = select_stratified_random_samples(
            messages,
            duration_seconds,
            args.display_offset_seconds,
            args.min_gap_seconds,
            args.sample_count,
            args.stratum_minutes * 60,
            args.random_seed,
        )
    else:
        if min(
            args.burst_window_seconds,
            args.burst_min_messages,
            args.burst_max_messages,
            args.stratum_minutes,
        ) <= 0:
            raise ValueError("Burst window and message counts must be positive")
        samples, burst_selection_metadata = select_burst_samples_with_metadata(
            messages,
            duration_seconds,
            args.display_offset_seconds,
            args.burst_window_seconds,
            args.burst_min_messages,
            args.burst_max_messages,
            args.stratum_minutes * 60,
        )
    print(f"Selected {len(samples)} samples with {args.selection}", flush=True)

    import cv2

    if args.engine == "easyocr":
        import easyocr
        import torch

        use_gpu = torch.cuda.is_available() if args.gpu is None else args.gpu
        reader = easyocr.Reader(args.langs, gpu=use_gpu)
        device = "gpu" if use_gpu else "cpu"
    else:
        import os

        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(Path(".PaddleOCR").resolve()))
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        import paddle
        from paddleocr import PaddleOCR

        gpu_available = paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
        use_gpu = gpu_available if args.gpu is None else args.gpu
        if use_gpu and not gpu_available:
            raise RuntimeError("GPU was requested, but Paddle cannot access a CUDA device")
        device = "gpu" if use_gpu else "cpu"
        reader = PaddleOCR(
            lang="korean",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device=device,
            enable_mkldnn=False,
        )
    frame_dir = output_dir / "samples"
    for index, sample in enumerate(samples):
        frame_seconds = sample["message_time_seconds"] + args.display_offset_seconds
        frame_path = frame_dir / f"sample_{index:02d}_{frame_seconds:.3f}.png"
        extract_crop(video_path, frame_seconds, args.crop, frame_path)
        image = cv2.imread(str(frame_path))
        if image is None:
            raise RuntimeError(f"Could not read crop: {frame_path}")
        sample["frame_time_seconds"] = frame_seconds
        sample["frame_path"] = str(frame_path.relative_to(output_dir))
        sample["results"] = {}
        for scale in args.scales:
            if args.engine == "easyocr":
                rows = ocr_rows(reader, image, scale, args.preprocess, args.decoder)
            else:
                rows = paddle_ocr_rows(reader, image, scale, args.preprocess)
            if args.selection == "burst":
                match = align_messages(sample["ground_truth_messages"], rows)
            else:
                match = best_match(sample["ground_truth"], rows)
            match["classification"] = classify_screen(image, rows)
            sample["results"][str(scale)] = match
        if (index + 1) % 10 == 0 or index + 1 == len(samples):
            print(f"Processed {index + 1}/{len(samples)}", flush=True)

    if args.selection == "burst":
        summaries = [summarize_bursts(samples, scale) for scale in args.scales]
    else:
        summaries = [summarize(samples, scale) for scale in args.scales]
    result = {
        "video": str(video_path),
        "json_chunks": len(paths),
        "unique_messages": len(messages),
        "video_duration_seconds": duration_seconds,
        "crop": {"x": args.crop[0], "y": args.crop[1], "w": args.crop[2], "h": args.crop[3]},
        "start_seconds": args.start_seconds,
        "interval_minutes": args.interval_minutes,
        "selection": args.selection,
        "sample_count": len(samples),
        "stratum_minutes": args.stratum_minutes if args.selection == "stratified-random" else None,
        "stratum_label_minutes": args.stratum_minutes if args.selection == "burst" else None,
        "random_seed": args.random_seed if args.selection == "stratified-random" else None,
        "display_offset_seconds": args.display_offset_seconds,
        "min_gap_seconds": args.min_gap_seconds if args.selection != "burst" else None,
        "burst_window_seconds": args.burst_window_seconds if args.selection == "burst" else None,
        "burst_min_messages": args.burst_min_messages if args.selection == "burst" else None,
        "burst_max_messages": args.burst_max_messages if args.selection == "burst" else None,
        "burst_selection": burst_selection_metadata,
        "engine": args.engine,
        "device": device,
        "preprocess": args.preprocess,
        "decoder": args.decoder if args.engine == "easyocr" else None,
        "screen_classifier": {
            "loading_or_waiting": "Canny edge ratio < 0.01 and mean HSV saturation > 150",
            "debug_overlay": "OCR text contains both 'facing' and 'towards'",
            "calibration": "in-sample on 300 frames from this video; diagnostic heuristic, not external validation",
        },
        "metric_definitions": {
            "character_error_rate": (
                "micro sum of target edit distance divided by scored reference characters; "
                "unmatched OCR insertion characters are excluded"
            ),
            "target_message_recall": (
                "accepted order-preserving oracle matches at CER <= 0.30 divided by scored references"
            ),
            "reference_window_alignment_precision": (
                "accepted matches divided by aligned or unmatched OCR spans; not semantic chat precision "
                "because older visible messages can fall outside the five-second reference window"
            ),
            "diagnostic_slices": (
                "heuristic exclusions only; raw_all_selected_samples is the primary operational scope"
            ),
        },
        "summaries": summaries,
        "samples": samples,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "evaluation.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {output_path}")
    for summary in summaries:
        if args.selection == "burst":
            detail = (
                f"scale={summary['scale']}: 1-CER={summary['one_minus_character_error_rate']:.1%}, "
                f"CER={summary['character_error_rate']:.1%}, "
                f"exact={summary['exact_match_rate']:.1%}, "
                f"target_recall={summary['target_message_recall']:.1%}, "
                f"window_alignment_precision={summary['reference_window_alignment_precision']:.1%}"
            )
        else:
            detail = (
                f"scale={summary['scale']}: accuracy={summary['character_accuracy']:.1%}, "
                f"CER={summary['character_error_rate']:.1%}, "
                f"exact={summary['exact_match_rate']:.1%}, "
                f"CER<=30%={summary['cer_at_most_30_percent_rate']:.1%}"
            )
        print(detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
