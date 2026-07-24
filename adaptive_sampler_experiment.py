#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import cv2
import numpy as np

from evaluate_ocr import load_messages, normalize_text


@dataclass(frozen=True)
class Window:
    label: str
    start_seconds: float
    duration_seconds: float


@dataclass(frozen=True)
class FrameScore:
    timestamp: float
    mean_difference: float
    edge_difference: float


@dataclass(frozen=True)
class Selection:
    timestamp: float
    reasons: tuple[str, ...]


def parse_crop(value: str) -> tuple[int, int, int, int]:
    try:
        x, y, width, height = (int(part) for part in value.split(","))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("crop must be x,y,width,height") from exc
    if min(x, y) < 0 or min(width, height) <= 0:
        raise argparse.ArgumentTypeError("crop coordinates must be non-negative and sized")
    return x, y, width, height


def parse_window(value: str) -> Window:
    try:
        label, start, duration = value.split(",")
        window = Window(label.strip(), float(start), float(duration))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("window must be label,start_seconds,duration_seconds") from exc
    if not window.label or window.start_seconds < 0 or window.duration_seconds <= 0:
        raise argparse.ArgumentTypeError("window label, start, and duration must be valid")
    return window


def read_exact(stream: Any, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def decode_frame_scores(
    video_path: Path,
    crop: tuple[int, int, int, int],
    window: Window,
    probe_fps: float,
    signature_size: tuple[int, int],
) -> tuple[list[FrameScore], float]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found")
    x, y, width, height = crop
    signature_width, signature_height = signature_size
    frame_size = signature_width * signature_height
    filters = (
        f"fps={probe_fps:.8f},"
        f"crop={width}:{height}:{x}:{y},"
        f"scale={signature_width}:{signature_height}:flags=area,"
        "format=gray"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{window.start_seconds:.6f}",
        "-i",
        str(video_path),
        "-t",
        f"{window.duration_seconds:.6f}",
        "-vf",
        filters,
        "-an",
        "-sn",
        "-dn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    started = perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None
    assert process.stderr is not None
    scores: list[FrameScore] = []
    previous: np.ndarray[Any, Any] | None = None
    previous_edges: np.ndarray[Any, Any] | None = None
    frame_index = 0
    while True:
        raw = read_exact(process.stdout, frame_size)
        if not raw:
            break
        if len(raw) != frame_size:
            process.kill()
            raise RuntimeError(f"partial FFmpeg frame: {len(raw)}/{frame_size}")
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(signature_height, signature_width)
        edges = cv2.Canny(frame, 60, 120)
        if previous is None:
            mean_difference = 0.0
            edge_difference = 0.0
        else:
            mean_difference = float(
                np.abs(frame.astype(np.int16) - previous.astype(np.int16)).mean() / 255.0
            )
            edge_difference = float(
                np.abs(edges.astype(np.int16) - previous_edges.astype(np.int16)).mean() / 255.0
            )
        scores.append(
            FrameScore(
                timestamp=window.start_seconds + frame_index / probe_fps,
                mean_difference=mean_difference,
                edge_difference=edge_difference,
            )
        )
        previous = frame
        previous_edges = edges
        frame_index += 1
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    return_code = process.wait()
    if return_code:
        raise RuntimeError(stderr.strip() or f"FFmpeg exited with {return_code}")
    return scores, perf_counter() - started


def select_event_frames(
    scores: Iterable[FrameScore],
    feature: str,
    threshold: float,
    confirm_delay_seconds: float,
    cooldown_seconds: float,
    heartbeat_seconds: float,
) -> list[Selection]:
    selections: dict[float, set[str]] = {}
    last_trigger = -math.inf
    last_selected = -math.inf
    pending_confirms: list[float] = []

    for score in scores:
        timestamp = score.timestamp
        due = [target for target in pending_confirms if target <= timestamp + 1e-9]
        if due:
            selections.setdefault(timestamp, set()).add("confirm")
            last_selected = timestamp
            pending_confirms = [target for target in pending_confirms if target > timestamp + 1e-9]

        value = float(getattr(score, feature))
        if value >= threshold and timestamp - last_trigger >= cooldown_seconds:
            selections.setdefault(timestamp, set()).add("trigger")
            last_trigger = timestamp
            last_selected = timestamp
            pending_confirms.append(timestamp + confirm_delay_seconds)

        if timestamp - last_selected >= heartbeat_seconds:
            selections.setdefault(timestamp, set()).add("heartbeat")
            last_selected = timestamp

    return [
        Selection(timestamp, tuple(sorted(reasons)))
        for timestamp, reasons in sorted(selections.items())
    ]


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile without values")
    return float(np.quantile(np.asarray(values), quantile))


def event_rows(
    messages: list[dict[str, Any]],
    window: Window,
    display_offset_seconds: float,
) -> list[dict[str, Any]]:
    start = window.start_seconds
    end = start + window.duration_seconds
    rows = []
    for message in messages:
        timestamp = int(message.get("playerMessageTime", 0)) / 1000 + display_offset_seconds
        if not start <= timestamp < end:
            continue
        content = str(message.get("content") or "")
        normalized = normalize_text(content)
        rows.append(
            {
                "timestamp": timestamp,
                "has_text": bool(normalized),
                "has_emote": "{:" in content,
            }
        )
    return rows


def near_event(
    timestamp: float,
    events: list[dict[str, Any]],
    before_seconds: float,
    after_seconds: float,
) -> bool:
    return any(
        event["timestamp"] - before_seconds
        <= timestamp
        <= event["timestamp"] + after_seconds
        for event in events
    )


def recall_for(
    timestamps: list[float],
    events: list[dict[str, Any]],
    before_seconds: float,
    after_seconds: float,
    predicate: str | None = None,
) -> float | None:
    relevant = events if predicate is None else [event for event in events if event[predicate]]
    if not relevant:
        return None
    captured = sum(
        any(
            event["timestamp"] - before_seconds
            <= timestamp
            <= event["timestamp"] + after_seconds
            for timestamp in timestamps
        )
        for event in relevant
    )
    return captured / len(relevant)


def evaluate_selection(
    selections: list[Selection],
    events: list[dict[str, Any]],
    duration_seconds: float,
    probe_fps: float,
    before_seconds: float,
    after_seconds: float,
) -> dict[str, Any]:
    selected_times = [selection.timestamp for selection in selections]
    trigger_times = [
        selection.timestamp for selection in selections if "trigger" in selection.reasons
    ]
    near_triggers = sum(
        near_event(timestamp, events, before_seconds, after_seconds)
        for timestamp in trigger_times
    )
    return {
        "event_count": len(events),
        "text_event_count": sum(event["has_text"] for event in events),
        "emote_event_count": sum(event["has_emote"] for event in events),
        "selected_frames": len(selections),
        "selected_fps": len(selections) / duration_seconds,
        "selected_fraction_of_probe": len(selections) / (duration_seconds * probe_fps),
        "trigger_count": len(trigger_times),
        "trigger_precision": near_triggers / len(trigger_times) if trigger_times else None,
        "selected_event_recall": recall_for(
            selected_times, events, before_seconds, after_seconds
        ),
        "trigger_event_recall": recall_for(
            trigger_times, events, before_seconds, after_seconds
        ),
        "selected_text_event_recall": recall_for(
            selected_times, events, before_seconds, after_seconds, "has_text"
        ),
        "trigger_text_event_recall": recall_for(
            trigger_times, events, before_seconds, after_seconds, "has_text"
        ),
        "selected_emote_event_recall": recall_for(
            selected_times, events, before_seconds, after_seconds, "has_emote"
        ),
        "trigger_emote_event_recall": recall_for(
            trigger_times, events, before_seconds, after_seconds, "has_emote"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark a simple event-triggered OCR sampler.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--chat-json", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=parse_window, action="append", required=True)
    parser.add_argument("--crop", type=parse_crop, default=parse_crop("0,0,400,240"))
    parser.add_argument("--probe-fps", type=float, default=12.0)
    parser.add_argument("--signature-width", type=int, default=160)
    parser.add_argument("--signature-height", type=int, default=96)
    parser.add_argument("--display-offset-seconds", type=float, default=4.0)
    parser.add_argument("--confirm-delay-seconds", type=float, default=0.3)
    parser.add_argument("--cooldown-seconds", type=float, default=0.3)
    parser.add_argument("--heartbeat-seconds", type=float, default=10.0)
    parser.add_argument("--event-before-seconds", type=float, default=0.25)
    parser.add_argument("--event-after-seconds", type=float, default=0.75)
    parser.add_argument(
        "--quantiles",
        default="0.50,0.75,0.90,0.95,0.975,0.99,0.995",
    )
    args = parser.parse_args()

    if args.probe_fps <= 0 or min(args.signature_width, args.signature_height) <= 0:
        parser.error("probe fps and signature dimensions must be positive")
    quantiles = [float(value) for value in args.quantiles.split(",")]
    if not quantiles or min(quantiles) < 0 or max(quantiles) > 1:
        parser.error("quantiles must be comma-separated values from 0 to 1")

    messages = load_messages(args.chat_json)
    args.output.mkdir(parents=True, exist_ok=True)
    window_data: dict[str, dict[str, Any]] = {}
    for window in args.window:
        scores, decode_seconds = decode_frame_scores(
            args.video,
            args.crop,
            window,
            args.probe_fps,
            (args.signature_width, args.signature_height),
        )
        events = event_rows(messages, window, args.display_offset_seconds)
        window_data[window.label] = {
            "window": window,
            "scores": scores,
            "events": events,
            "decode_and_score_seconds": decode_seconds,
        }
        score_path = args.output / f"{window.label}.scores.jsonl.gz"
        with gzip.open(score_path, "wt", encoding="utf-8") as file:
            for score in scores:
                file.write(json.dumps(score.__dict__, ensure_ascii=False) + "\n")

    results: dict[str, Any] = {
        "schema_version": 1,
        "video": str(args.video.resolve()),
        "chat_json": [str(path.resolve()) for path in args.chat_json],
        "settings": {
            "crop": {"x": args.crop[0], "y": args.crop[1], "w": args.crop[2], "h": args.crop[3]},
            "probe_fps": args.probe_fps,
            "signature_size": {
                "w": args.signature_width,
                "h": args.signature_height,
            },
            "display_offset_seconds": args.display_offset_seconds,
            "confirm_delay_seconds": args.confirm_delay_seconds,
            "cooldown_seconds": args.cooldown_seconds,
            "heartbeat_seconds": args.heartbeat_seconds,
            "event_tolerance_seconds": {
                "before": args.event_before_seconds,
                "after": args.event_after_seconds,
            },
            "threshold_quantiles": quantiles,
        },
        "features": {},
        "windows": {
            label: {
                "start_seconds": data["window"].start_seconds,
                "duration_seconds": data["window"].duration_seconds,
                "decoded_frames": len(data["scores"]),
                "decode_and_score_seconds": data["decode_and_score_seconds"],
                "event_count": len(data["events"]),
                "text_event_count": sum(event["has_text"] for event in data["events"]),
                "emote_event_count": sum(event["has_emote"] for event in data["events"]),
            }
            for label, data in window_data.items()
        },
    }

    for feature in ("mean_difference", "edge_difference"):
        all_values = [
            float(getattr(score, feature))
            for data in window_data.values()
            for score in data["scores"][1:]
        ]
        feature_results = []
        for quantile in quantiles:
            threshold = percentile(all_values, quantile)
            per_window = {}
            for label, data in window_data.items():
                selections = select_event_frames(
                    data["scores"],
                    feature,
                    threshold,
                    args.confirm_delay_seconds,
                    args.cooldown_seconds,
                    args.heartbeat_seconds,
                )
                per_window[label] = evaluate_selection(
                    selections,
                    data["events"],
                    data["window"].duration_seconds,
                    args.probe_fps,
                    args.event_before_seconds,
                    args.event_after_seconds,
                )
            feature_results.append(
                {
                    "quantile": quantile,
                    "threshold": threshold,
                    "windows": per_window,
                }
            )
        results["features"][feature] = feature_results

    (args.output / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
