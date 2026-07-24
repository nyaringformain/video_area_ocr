#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def iou(self, other: "Box") -> float:
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = self.area + other.area - inter
        return inter / union if union else 0.0

    def snapped(self, step: int) -> "Box":
        if step <= 1:
            return self
        x1 = round(self.x / step) * step
        y1 = round(self.y / step) * step
        x2 = round(self.x2 / step) * step
        y2 = round(self.y2 / step) * step
        return Box(int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1)))

    def to_json(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> "Box":
        ix1 = int(round(x1))
        iy1 = int(round(y1))
        ix2 = int(round(x2))
        iy2 = int(round(y2))
        return cls(ix1, iy1, max(1, ix2 - ix1), max(1, iy2 - iy1))


@dataclass(frozen=True)
class TextBox:
    box: Box
    text: str
    confidence: float


@dataclass
class Sample:
    time_seconds: float
    timecode: str
    frame_path: str
    preview_path: str | None
    crop: Box | None
    layout_box: Box | None
    score: float
    ocr_box_count: int
    selected_box_count: int

    def compare_box(self) -> Box | None:
        return self.layout_box or self.crop

    def to_json(self) -> dict[str, Any]:
        return {
            "time_seconds": round(self.time_seconds, 3),
            "timecode": self.timecode,
            "frame_path": self.frame_path,
            "preview_path": self.preview_path,
            "crop": self.crop.to_json() if self.crop else None,
            "layout_box": self.layout_box.to_json() if self.layout_box else None,
            "score": round(self.score, 3),
            "ocr_box_count": self.ocr_box_count,
            "selected_box_count": self.selected_box_count,
        }


@dataclass(frozen=True)
class Candidate:
    crop: Box
    layout_box: Box
    score: float
    selected: list[TextBox]


class CommandError(RuntimeError):
    pass


VIDEO_EXTENSIONS = (".mkv", ".mp4", ".webm")
MAX_BATCH_ERROR_CHARS = 4000


def require_command(name: str) -> None:
    if shutil.which(name) is None:
        raise CommandError(f"Required command not found: {name}")


def run_text(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise CommandError(f"Command failed: {' '.join(command)}\n{detail}")
    return completed.stdout.strip()


def probe_duration(video_path: Path) -> float:
    require_command("ffprobe")
    output = run_text(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
    )
    try:
        return float(output)
    except ValueError as exc:
        raise CommandError(f"Could not parse video duration from ffprobe: {output}") from exc


def extract_frame(video_path: Path, seconds: float, output_path: Path) -> None:
    require_command("ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    attempts = []
    for offset in (0.0, 2.0, 5.0, 10.0):
        seek_time = max(0.0, seconds - offset)
        if seek_time not in attempts:
            attempts.append(seek_time)

    last_error = "ffmpeg produced no frame"
    for seek_time in attempts:
        output_path.unlink(missing_ok=True)
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{seek_time:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(output_path),
        ]
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        detail = completed.stderr.strip() or completed.stdout.strip()
        if completed.returncode != 0:
            last_error = f"Command failed: {' '.join(command)}\n{detail}"
            continue
        if output_path.is_file() and output_path.stat().st_size > 0:
            return
        if detail:
            last_error = f"Command produced no frame: {' '.join(command)}\n{detail}"

    raise CommandError(f"Could not extract a frame near {timecode(seconds)}: {last_error}")


def timecode(seconds: float) -> str:
    seconds = max(0.0, seconds)
    millis = int(round((seconds - math.floor(seconds)) * 1000))
    whole = int(math.floor(seconds))
    s = whole % 60
    m = (whole // 60) % 60
    h = whole // 3600
    return f"{h:02d}:{m:02d}:{s:02d}.{millis:03d}"


def time_slug(seconds: float) -> str:
    return timecode(seconds).replace(":", "-").replace(".", "-")


def parse_time(value: str) -> float:
    if ":" not in value:
        return float(value)
    parts = value.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise argparse.ArgumentTypeError(f"Invalid time value: {value}")


def relpath(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def load_image(path: Path) -> Any:
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise CommandError(f"Could not read extracted frame: {path}")
    return image


def easyocr_boxes(
    reader: Any,
    frame_path: Path,
    ocr_scale: float,
    min_confidence: float,
    min_chars: int,
) -> tuple[list[TextBox], int, int]:
    import cv2

    image = load_image(frame_path)
    height, width = image.shape[:2]
    scale = max(0.1, ocr_scale)
    ocr_image = image
    if scale != 1.0:
        ocr_image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    raw_results = reader.readtext(ocr_image, detail=1, paragraph=False)
    boxes: list[TextBox] = []
    for item in raw_results:
        if len(item) < 3:
            continue
        points, text, confidence = item[0], str(item[1]).strip(), float(item[2])
        if confidence < min_confidence or len(text) < min_chars:
            continue
        xs = [float(point[0]) / scale for point in points]
        ys = [float(point[1]) / scale for point in points]
        box = Box.from_xyxy(
            max(0, min(xs)),
            max(0, min(ys)),
            min(width, max(xs)),
            min(height, max(ys)),
        )
        if box.w < 4 or box.h < 4:
            continue
        boxes.append(TextBox(box=box, text=text, confidence=confidence))
    return boxes, width, height


def count_text_rows(boxes: list[TextBox], frame_height: int) -> int:
    if not boxes:
        return 0
    tolerance = max(10, int(frame_height * 0.018))
    centers = sorted(box.box.cy for box in boxes)
    rows = 1
    last = centers[0]
    for center in centers[1:]:
        if center - last > tolerance:
            rows += 1
            last = center
        else:
            last = (last + center) / 2
    return rows


def estimate_chat_crop(
    boxes: list[TextBox],
    frame_width: int,
    frame_height: int,
    window_fracs: list[float],
    window_step: int,
    min_boxes: int,
    min_lines: int,
    min_vertical_coverage: float,
    right_edge_bonus: float,
    pad_x_frac: float,
    pad_y_frac: float,
    snap_pixels: int,
) -> Candidate | None:
    if not boxes:
        return None

    best: tuple[float, int, int, list[TextBox], int, float] | None = None
    widths = sorted({max(32, min(frame_width, int(frame_width * frac))) for frac in window_fracs})
    step = max(8, window_step)

    for window_width in widths:
        max_x = max(0, frame_width - window_width)
        x_positions = list(range(0, max_x + 1, step))
        if x_positions[-1] != max_x:
            x_positions.append(max_x)

        for x in x_positions:
            selected = [box for box in boxes if x <= box.box.cx <= x + window_width]
            if len(selected) < min_boxes:
                continue

            y1 = min(box.box.y for box in selected)
            y2 = max(box.box.y2 for box in selected)
            vertical_coverage = (y2 - y1) / frame_height
            rows = count_text_rows(selected, frame_height)
            if rows < min_lines or vertical_coverage < min_vertical_coverage:
                continue

            edge_bonus = 2.0 if x < frame_width * 0.08 or x + window_width > frame_width * 0.92 else 0.0
            preferred_edge_bonus = (
                right_edge_bonus if x + window_width > frame_width * 0.92 else 0.0
            )
            confidence_bonus = sum(box.confidence for box in selected) / max(1, len(selected))
            score = (
                len(selected)
                + rows * 1.5
                + vertical_coverage * 12
                + confidence_bonus * 2
                + edge_bonus
                + preferred_edge_bonus
            )
            if best is None or score > best[0]:
                best = (score, x, window_width, selected, rows, vertical_coverage)

    if best is None:
        return None

    score, x, window_width, selected, _rows, _vertical_coverage = best
    pad_x = int(frame_width * pad_x_frac)
    pad_y = int(frame_height * pad_y_frac)

    text_x1 = min(box.box.x for box in selected)
    text_y1 = min(box.box.y for box in selected)
    text_x2 = max(box.box.x2 for box in selected)
    text_y2 = max(box.box.y2 for box in selected)

    crop = Box.from_xyxy(
        max(0, min(x, text_x1 - pad_x)),
        max(0, text_y1 - pad_y),
        min(frame_width, max(x + window_width, text_x2 + pad_x)),
        min(frame_height, text_y2 + pad_y),
    ).snapped(snap_pixels)
    layout_box = Box(x, 0, window_width, frame_height).snapped(snap_pixels)
    return Candidate(crop=crop, layout_box=layout_box, score=score, selected=selected)


def boxes_changed(
    left: Box | None,
    right: Box | None,
    frame_width: int,
    frame_height: int,
    iou_threshold: float,
    center_shift_frac: float,
) -> bool:
    if left is None and right is None:
        return False
    if left is None or right is None:
        return True

    iou = left.iou(right)
    center_shift = max(abs(left.cx - right.cx) / frame_width, abs(left.cy - right.cy) / frame_height)
    width_shift = abs(left.w - right.w) / frame_width
    height_shift = abs(left.h - right.h) / frame_height
    return (
        iou < iou_threshold
        or center_shift > center_shift_frac
        or width_shift > center_shift_frac
        or height_shift > center_shift_frac
    )


def draw_preview(
    frame_path: Path,
    preview_path: Path,
    crop: Box | None,
    layout_box: Box | None,
    selected: list[TextBox],
) -> None:
    import cv2

    image = load_image(frame_path)
    for text_box in selected:
        box = text_box.box
        cv2.rectangle(image, (box.x, box.y), (box.x2, box.y2), (0, 220, 255), 1)
    if layout_box is not None:
        cv2.rectangle(image, (layout_box.x, layout_box.y), (layout_box.x2, layout_box.y2), (255, 120, 0), 2)
    if crop is not None:
        cv2.rectangle(image, (crop.x, crop.y), (crop.x2, crop.y2), (40, 220, 40), 3)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_path), image)


def create_easyocr_reader(args: argparse.Namespace) -> Any:
    import easyocr

    reader_options: dict[str, Any] = {
        "gpu": args.gpu,
        "download_enabled": not args.no_model_download,
    }
    if args.easyocr_module_path:
        module_path = Path(args.easyocr_module_path).expanduser().resolve()
        reader_options.update(
            model_storage_directory=str(module_path / "model"),
            user_network_directory=str(module_path / "user_network"),
        )
    return easyocr.Reader(args.langs, **reader_options)


class CropDetector:
    def __init__(self, args: argparse.Namespace, output_dir: Path, reader: Any | None = None) -> None:
        self.args = args
        self.output_dir = output_dir
        self.frame_dir = output_dir / "frames"
        self.preview_dir = output_dir / "previews"
        self.reader = reader
        self.samples: dict[float, Sample] = {}
        self.frame_width: int | None = None
        self.frame_height: int | None = None

    def get_reader(self) -> Any:
        if self.reader is None:
            self.reader = create_easyocr_reader(self.args)
        return self.reader

    def detect_at(self, video_path: Path, seconds: float) -> Sample:
        key = round(seconds, 3)
        if key in self.samples:
            return self.samples[key]

        slug = time_slug(seconds)
        frame_path = self.frame_dir / f"frame_{slug}.png"
        preview_path = None if self.args.no_preview else self.preview_dir / f"preview_{slug}.jpg"
        extract_frame(video_path, seconds, frame_path)

        boxes, frame_width, frame_height = easyocr_boxes(
            self.get_reader(),
            frame_path,
            self.args.ocr_scale,
            self.args.min_confidence,
            self.args.min_chars,
        )
        self.frame_width = frame_width
        self.frame_height = frame_height

        candidate = estimate_chat_crop(
            boxes=boxes,
            frame_width=frame_width,
            frame_height=frame_height,
            window_fracs=self.args.window_fracs,
            window_step=self.args.window_step,
            min_boxes=self.args.min_boxes,
            min_lines=self.args.min_lines,
            min_vertical_coverage=self.args.min_vertical_coverage,
            right_edge_bonus=self.args.right_edge_bonus,
            pad_x_frac=self.args.pad_x_frac,
            pad_y_frac=self.args.pad_y_frac,
            snap_pixels=self.args.snap_pixels,
        )

        selected: list[TextBox] = []
        crop = None
        layout_box = None
        score = 0.0
        if candidate is not None:
            selected = candidate.selected
            crop = candidate.crop
            layout_box = candidate.layout_box
            score = candidate.score

        if preview_path is not None:
            draw_preview(frame_path, preview_path, crop, layout_box, selected)

        sample = Sample(
            time_seconds=seconds,
            timecode=timecode(seconds),
            frame_path=relpath(frame_path, self.output_dir),
            preview_path=relpath(preview_path, self.output_dir) if preview_path else None,
            crop=crop,
            layout_box=layout_box,
            score=score,
            ocr_box_count=len(boxes),
            selected_box_count=len(selected),
        )
        self.samples[key] = sample
        return sample


def initial_sample_times(start: float, end: float, interval_seconds: float) -> list[float]:
    if end < start:
        return [start]
    times = [start]
    current = start + interval_seconds
    while current < end:
        times.append(current)
        current += interval_seconds
    if not math.isclose(times[-1], end, abs_tol=0.5):
        times.append(end)
    return sorted({round(time, 3) for time in times})


def refine_samples(
    detector: CropDetector,
    video_path: Path,
    times: list[float],
    min_refine_seconds: float,
    max_refine_iterations: int,
    max_samples: int,
    iou_threshold: float,
    center_shift_frac: float,
) -> list[float]:
    for _iteration in range(max_refine_iterations):
        if len(times) >= max_samples:
            break
        new_times: list[float] = []
        ordered = sorted(times)
        for left_time, right_time in zip(ordered, ordered[1:]):
            if len(times) + len(new_times) >= max_samples:
                break
            if right_time - left_time <= min_refine_seconds:
                continue
            left = detector.detect_at(video_path, left_time)
            right = detector.detect_at(video_path, right_time)
            if detector.frame_width is None or detector.frame_height is None:
                continue
            if boxes_changed(
                left.compare_box(),
                right.compare_box(),
                detector.frame_width,
                detector.frame_height,
                iou_threshold,
                center_shift_frac,
            ):
                midpoint = round((left_time + right_time) / 2, 3)
                if midpoint not in times and midpoint not in new_times:
                    new_times.append(midpoint)

        if not new_times:
            break
        for new_time in new_times:
            detector.detect_at(video_path, new_time)
        times = sorted(set(times + new_times))
    return sorted(times)


def build_intervals(
    samples: list[Sample],
    frame_width: int,
    frame_height: int,
    iou_threshold: float,
    center_shift_frac: float,
) -> list[dict[str, Any]]:
    intervals = []
    for left, right in zip(samples, samples[1:]):
        changed = boxes_changed(
            left.compare_box(),
            right.compare_box(),
            frame_width,
            frame_height,
            iou_threshold,
            center_shift_frac,
        )
        intervals.append(
            {
                "start_seconds": round(left.time_seconds, 3),
                "start_timecode": left.timecode,
                "end_seconds": round(right.time_seconds, 3),
                "end_timecode": right.timecode,
                "changed": changed,
                "start_crop": left.crop.to_json() if left.crop else None,
                "end_crop": right.crop.to_json() if right.crop else None,
            }
        )
    return intervals


def parse_window_fracs(value: str) -> list[float]:
    fracs = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        fracs.append(float(item))
    if not fracs:
        raise argparse.ArgumentTypeError("At least one window fraction is required.")
    return fracs


def parse_sample_fractions(value: str) -> list[float]:
    try:
        fractions = parse_window_fracs(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if any(fraction < 0.0 or fraction > 1.0 for fraction in fractions):
        raise argparse.ArgumentTypeError("Sample fractions must be between 0 and 1.")
    return fractions


def sample_times_from_fractions(start: float, end: float, fractions: list[float]) -> list[float]:
    duration = max(0.0, end - start)
    return sorted({round(start + duration * fraction, 3) for fraction in fractions})


def detect_command(args: argparse.Namespace, reader: Any | None = None) -> int:
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        raise CommandError(f"Video not found: {video_path}")

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    duration = probe_duration(video_path)
    start = max(0.0, args.start)
    end = duration - 0.5 if args.end is None else min(args.end, duration - 0.5)
    end = max(start, end)

    detector = CropDetector(args, output_dir, reader=reader)
    interval_seconds = args.sample_interval_minutes * 60
    min_refine_seconds = args.min_refine_minutes * 60
    if args.sample_fractions is None:
        times = initial_sample_times(start, end, interval_seconds)
    else:
        times = sample_times_from_fractions(start, end, args.sample_fractions)

    for sample_time in times:
        detector.detect_at(video_path, sample_time)

    refined_times = refine_samples(
        detector=detector,
        video_path=video_path,
        times=times,
        min_refine_seconds=min_refine_seconds,
        max_refine_iterations=args.max_refine_iterations,
        max_samples=args.max_samples,
        iou_threshold=args.change_iou_threshold,
        center_shift_frac=args.change_center_shift_frac,
    )
    samples = [detector.detect_at(video_path, sample_time) for sample_time in refined_times]

    frame_width = detector.frame_width or 1
    frame_height = detector.frame_height or 1
    result = {
        "schema_version": 1,
        "video_path": str(video_path),
        "duration_seconds": round(duration, 3),
        "duration_timecode": timecode(duration),
        "frame_size": {"w": frame_width, "h": frame_height},
        "settings": {
            "languages": args.langs,
            "gpu": args.gpu,
            "easyocr_module_path": (
                str(Path(args.easyocr_module_path).expanduser().resolve())
                if args.easyocr_module_path
                else None
            ),
            "model_download_enabled": not args.no_model_download,
            "sample_fractions": args.sample_fractions,
            "sample_interval_minutes": args.sample_interval_minutes,
            "min_refine_minutes": args.min_refine_minutes,
            "change_iou_threshold": args.change_iou_threshold,
            "change_center_shift_frac": args.change_center_shift_frac,
            "ocr_scale": args.ocr_scale,
            "min_confidence": args.min_confidence,
            "min_boxes": args.min_boxes,
            "min_lines": args.min_lines,
            "min_vertical_coverage": args.min_vertical_coverage,
            "right_edge_bonus": args.right_edge_bonus,
            "window_fracs": args.window_fracs,
        },
        "samples": [sample.to_json() for sample in samples],
        "intervals": build_intervals(
            samples,
            frame_width,
            frame_height,
            args.change_iou_threshold,
            args.change_center_shift_frac,
        ),
    }

    output_path = output_dir / "crop_timeline.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")
    print(f"Samples: {len(samples)}")
    if not args.no_preview:
        print(f"Previews: {output_dir / 'previews'}")
    return 0


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def truncate_batch_error(error: Exception) -> tuple[str, bool]:
    text = str(error).strip()
    if len(text) <= MAX_BATCH_ERROR_CHARS:
        return text, False

    marker = "\n... [truncated] ...\n"
    available = MAX_BATCH_ERROR_CHARS - len(marker)
    head_length = available * 2 // 3
    tail_length = available - head_length
    return f"{text[:head_length]}{marker}{text[-tail_length:]}", True


def run_video_batch(
    video_paths: list[Path],
    input_root: Path,
    output_root: Path,
    process_video: Callable[[Path, Path], None],
    resume: bool = False,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    manifest_path = output_root / "batch_manifest.json"
    resolved_videos = [video_path.resolve() for video_path in video_paths]
    relative_paths = [video_path.relative_to(input_root).as_posix() for video_path in resolved_videos]

    if resume and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            "input_root": str(input_root),
            "output_root": str(output_root),
            "total": len(resolved_videos),
            "settings": settings,
        }
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise CommandError(f"Cannot resume: batch manifest {key} does not match.")
        if manifest.get("completed") != len(manifest.get("videos", [])):
            raise CommandError("Cannot resume: batch manifest completion count is inconsistent.")
        completed_paths = {entry["relative_path"] for entry in manifest["videos"]}
        if not completed_paths.issubset(set(relative_paths)):
            raise CommandError("Cannot resume: batch manifest contains a different video set.")
        pending_videos = [
            video_path
            for video_path, relative_path in zip(resolved_videos, relative_paths)
            if relative_path not in completed_paths
        ]
        print(f"Resuming: {manifest['completed']}/{manifest['total']} already completed")
    else:
        manifest = {
            "schema_version": 1,
            "input_root": str(input_root),
            "output_root": str(output_root),
            "settings": settings,
            "total": len(resolved_videos),
            "completed": 0,
            "succeeded": 0,
            "failed": 0,
            "videos": [],
        }
        pending_videos = resolved_videos
        write_json_atomic(manifest_path, manifest)

    for video_path in pending_videos:
        relative_path = video_path.relative_to(input_root)
        video_output = output_root / relative_path.parent / f"{relative_path.name}.ocr"
        print(f"[{manifest['completed'] + 1}/{manifest['total']}] {relative_path}")
        started = perf_counter()
        entry: dict[str, Any] = {
            "relative_path": relative_path.as_posix(),
            "video_path": str(video_path),
            "output_dir": str(video_output),
        }
        try:
            process_video(video_path, video_output)
        except Exception as exc:
            error_text, error_truncated = truncate_batch_error(exc)
            entry.update(
                status="failed",
                error_type=type(exc).__name__,
                error=error_text,
                error_truncated=error_truncated,
            )
            manifest["failed"] += 1
            summary = error_text.splitlines()[0] if error_text else "no error detail"
            print(f"  failed: {type(exc).__name__}: {summary}", file=sys.stderr)
        else:
            entry["status"] = "success"
            manifest["succeeded"] += 1
        entry["elapsed_seconds"] = round(perf_counter() - started, 3)
        manifest["videos"].append(entry)
        manifest["completed"] += 1
        write_json_atomic(manifest_path, manifest)

    return manifest


def collect_video_paths(
    inputs: list[str],
    extensions: list[str],
) -> tuple[Path, list[Path]]:
    input_paths = [Path(value).expanduser().resolve() for value in inputs]
    missing = [path for path in input_paths if not path.exists()]
    if missing:
        raise CommandError(f"Input not found: {missing[0]}")

    normalized_extensions = {
        extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        for extension in extensions
    }
    videos: set[Path] = set()
    for input_path in input_paths:
        if input_path.is_file():
            if input_path.suffix.lower() in normalized_extensions:
                videos.add(input_path)
            continue
        videos.update(
            path.resolve()
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in normalized_extensions
        )

    if not videos:
        raise CommandError("No supported video files found.")

    input_roots = [path if path.is_dir() else path.parent for path in input_paths]
    input_root = Path(os.path.commonpath([str(path) for path in input_roots]))
    return input_root, sorted(videos, key=lambda path: str(path))


def batch_command(args: argparse.Namespace) -> int:
    input_root, video_paths = collect_video_paths(args.inputs, args.extensions)
    output_root = Path(args.output).expanduser().resolve()
    reader = create_easyocr_reader(args)

    def process_video(video_path: Path, video_output: Path) -> None:
        video_args = argparse.Namespace(**vars(args))
        video_args.video = str(video_path)
        video_args.output = str(video_output)
        detect_command(video_args, reader=reader)

    settings = {
        key: value
        for key, value in vars(args).items()
        if key not in {"command", "func", "inputs", "output", "resume"}
    }
    manifest = run_video_batch(
        video_paths,
        input_root,
        output_root,
        process_video,
        resume=args.resume,
        settings=settings,
    )
    print(f"Wrote {output_root / 'batch_manifest.json'}")
    print(
        f"Completed: {manifest['completed']}/{manifest['total']} "
        f"(success={manifest['succeeded']}, failed={manifest['failed']})"
    )
    return 1 if manifest["failed"] else 0


def add_detection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--langs", nargs="+", default=["ko", "en"], help="EasyOCR language codes")
    parser.add_argument("--gpu", action="store_true", help="enable EasyOCR GPU mode")
    parser.add_argument(
        "--easyocr-module-path",
        default=None,
        help="writable EasyOCR module directory containing model/ and user_network/",
    )
    parser.add_argument(
        "--no-model-download",
        action="store_true",
        help="use only locally available EasyOCR model files",
    )
    parser.add_argument("--start", type=parse_time, default=0.0, help="start time, seconds or HH:MM:SS")
    parser.add_argument("--end", type=parse_time, default=None, help="end time, seconds or HH:MM:SS")
    parser.add_argument("--sample-interval-minutes", type=float, default=30.0)
    parser.add_argument(
        "--sample-fractions",
        type=parse_sample_fractions,
        default=None,
        help="comma-separated fractions of the selected time range, for example 0.25,0.5,0.75",
    )
    parser.add_argument("--min-refine-minutes", type=float, default=5.0)
    parser.add_argument("--max-refine-iterations", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--change-iou-threshold", type=float, default=0.70)
    parser.add_argument("--change-center-shift-frac", type=float, default=0.05)
    parser.add_argument("--ocr-scale", type=float, default=1.0)
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--min-chars", type=int, default=1)
    parser.add_argument("--min-boxes", type=int, default=3)
    parser.add_argument("--min-lines", type=int, default=3)
    parser.add_argument("--min-vertical-coverage", type=float, default=0.15)
    parser.add_argument("--right-edge-bonus", type=float, default=30.0)
    parser.add_argument(
        "--window-fracs",
        type=parse_window_fracs,
        default=parse_window_fracs("0.18,0.24,0.30,0.36"),
    )
    parser.add_argument("--window-step", type=int, default=32)
    parser.add_argument("--pad-x-frac", type=float, default=0.02)
    parser.add_argument("--pad-y-frac", type=float, default=0.03)
    parser.add_argument("--snap-pixels", type=int, default=8)
    parser.add_argument("--no-preview", action="store_true", help="do not write preview images")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect chat crop regions in a video with EasyOCR and refined time sampling."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    detect = subparsers.add_parser("detect", help="detect a time-varying chat crop timeline")
    detect.add_argument("video", help="input video file")
    detect.add_argument("-o", "--output", default="runs/detect", help="output directory")
    add_detection_arguments(detect)
    detect.set_defaults(func=detect_command)

    batch = subparsers.add_parser("batch", help="detect multiple videos and isolate per-file failures")
    batch.add_argument("inputs", nargs="+", help="input video files and/or directories")
    batch.add_argument("-o", "--output", default="runs/batch", help="batch output directory")
    batch.add_argument("--extensions", nargs="+", default=list(VIDEO_EXTENSIONS))
    batch.add_argument("--resume", action="store_true", help="continue an existing compatible batch manifest")
    add_detection_arguments(batch)
    batch.set_defaults(func=batch_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except CommandError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
