#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2

from evaluate_ocr import (
    best_match,
    extract_crop,
    load_messages,
    normalize_text,
    select_stratified_random_samples,
)
from paddle_chat_ocr import PaddleBackend


def parse_crop(value: str) -> tuple[int, int, int, int]:
    try:
        x, y, width, height = (int(part) for part in value.split(","))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("crop must be x,y,width,height") from exc
    if min(x, y) < 0 or min(width, height) <= 0:
        raise argparse.ArgumentTypeError("crop coordinates must be non-negative and sized")
    return x, y, width, height


def video_duration(video_path: Path) -> float:
    import subprocess

    completed = subprocess.run(
        [
            "/usr/bin/ffprobe",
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
    return float(completed.stdout.strip())


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    characters = sum(len(sample["ground_truth"]) for sample in samples)
    distance = sum(sample["result"]["distance"] for sample in samples)
    accepted = sum(sample["result"]["cer"] <= 0.30 for sample in samples)
    exact = sum(sample["result"]["distance"] == 0 for sample in samples)
    empty = sum(not sample["result"]["rows"] for sample in samples)
    return {
        "samples": len(samples),
        "characters": characters,
        "character_error_rate": distance / characters if characters else None,
        "character_accuracy": 1 - distance / characters if characters else None,
        "exact_match_rate": exact / len(samples) if samples else None,
        "target_message_recall": accepted / len(samples) if samples else None,
        "empty_ocr_rate": empty / len(samples) if samples else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the production PaddleOCR models by scale.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--chat-json", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--sample-count", type=int, default=100)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--stratum-minutes", type=float, default=30.0)
    parser.add_argument("--display-offset-seconds", type=float, default=4.0)
    parser.add_argument("--min-gap-seconds", type=float, default=6.0)
    parser.add_argument("--crop", type=parse_crop, default=parse_crop("0,0,400,240"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--recognition-batch-size", type=int, default=32)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--min-confidence", type=float, default=0.40)
    parser.add_argument("--model-cache", type=Path, default=Path(".PaddleOCR"))
    args = parser.parse_args()

    if args.scale <= 0 or min(args.sample_count, args.batch_size) <= 0:
        parser.error("scale, sample count, and batch size must be positive")

    started = perf_counter()
    messages = load_messages(args.chat_json)
    samples = select_stratified_random_samples(
        messages,
        video_duration(args.video),
        args.display_offset_seconds,
        args.min_gap_seconds,
        args.sample_count,
        args.stratum_minutes * 60,
        args.random_seed,
    )

    args.frames_root.mkdir(parents=True, exist_ok=True)
    extraction_started = perf_counter()
    images = []
    for index, sample in enumerate(samples):
        frame_seconds = sample["message_time_seconds"] + args.display_offset_seconds
        frame_path = args.frames_root / f"sample_{index:03d}_{frame_seconds:.3f}.png"
        if not frame_path.is_file():
            extract_crop(args.video, frame_seconds, args.crop, frame_path)
        image = cv2.imread(str(frame_path))
        if image is None:
            raise RuntimeError(f"could not read {frame_path}")
        images.append(image)
        sample["frame_time_seconds"] = frame_seconds
        sample["frame_path"] = str(frame_path.resolve())
    extraction_seconds = perf_counter() - extraction_started

    model_started = perf_counter()
    backend = PaddleBackend(
        device=args.device,
        cache_dir=args.model_cache,
        scale=args.scale,
        min_confidence=args.min_confidence,
        recognition_batch_size=args.recognition_batch_size,
    )
    model_init_seconds = perf_counter() - model_started

    ocr_started = perf_counter()
    rows_by_sample = []
    for start in range(0, len(images), args.batch_size):
        rows_by_sample.extend(backend.predict_rows(images[start : start + args.batch_size]))
    ocr_seconds = perf_counter() - ocr_started

    for sample, rows in zip(samples, rows_by_sample):
        sample["result"] = best_match(
            sample["ground_truth"],
            [normalize_text(row.text) for row in rows if normalize_text(row.text)],
        )

    result = {
        "schema_version": 1,
        "video": str(args.video.resolve()),
        "chat_json": [str(path.resolve()) for path in args.chat_json],
        "settings": {
            "scale": args.scale,
            "sample_count": args.sample_count,
            "random_seed": args.random_seed,
            "stratum_minutes": args.stratum_minutes,
            "display_offset_seconds": args.display_offset_seconds,
            "min_gap_seconds": args.min_gap_seconds,
            "crop": {
                "x": args.crop[0],
                "y": args.crop[1],
                "w": args.crop[2],
                "h": args.crop[3],
            },
            "batch_size": args.batch_size,
            "recognition_batch_size": args.recognition_batch_size,
            "device": args.device,
            "min_confidence": args.min_confidence,
            "models": {
                "detection": "PP-OCRv5_server_det",
                "recognition": "korean_PP-OCRv5_mobile_rec",
            },
        },
        "timing": {
            "frame_load_or_extraction_seconds": extraction_seconds,
            "model_init_seconds": model_init_seconds,
            "ocr_seconds": ocr_seconds,
            "ocr_frames_per_second": len(images) / ocr_seconds,
            "total_seconds": perf_counter() - started,
        },
        "summary": summarize(samples),
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"timing": result["timing"], "summary": result["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
