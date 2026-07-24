#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from video_chat_ocr import (
    TextBox,
    build_parser,
    create_easyocr_reader,
    draw_preview,
    easyocr_boxes,
    estimate_chat_crop,
    relpath,
    write_json_atomic,
)


def text_box_to_json(text_box: TextBox) -> dict[str, Any]:
    return {
        "box": text_box.box.to_json(),
        "text": text_box.text,
        "confidence": round(text_box.confidence, 4),
    }


def iter_frames(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    frames = []
    for sample in manifest["samples"]:
        shared = {
            "id": sample["id"],
            "role": sample["role"],
            "video_path": sample["video_path"],
        }
        for frame in sample["frames"]:
            frames.append({**shared, **frame})
    return frames


def write_contact_sheet(
    previews: list[tuple[Path, str]],
    output_path: Path,
    columns: int = 3,
) -> None:
    import cv2
    import numpy as np

    cell_width = 480
    cell_height = 320
    header_height = 28
    rows = math.ceil(len(previews) / columns)
    sheet = np.full((rows * cell_height, columns * cell_width, 3), 24, dtype=np.uint8)

    for index, (preview_path, label) in enumerate(previews):
        image = cv2.imread(str(preview_path))
        if image is None:
            raise RuntimeError(f"Could not read preview: {preview_path}")
        target_width = cell_width
        target_height = cell_height - header_height
        scale = min(target_width / image.shape[1], target_height / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
        )
        row, column = divmod(index, columns)
        x = column * cell_width + (target_width - resized.shape[1]) // 2
        y = row * cell_height + header_height + (target_height - resized.shape[0]) // 2
        sheet[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        cv2.putText(
            sheet,
            label,
            (column * cell_width + 8, row * cell_height + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"Could not write contact sheet: {output_path}")


def detector_defaults(module_path: Path, gpu: bool) -> argparse.Namespace:
    args = build_parser().parse_args(["detect", "unused-video"])
    args.easyocr_module_path = str(module_path.resolve())
    args.no_model_download = True
    args.gpu = gpu
    return args


def evaluate_frames(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = args.manifest.expanduser().resolve()
    manifest_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = iter_frames(manifest)
    detector_args = detector_defaults(args.easyocr_module_path, args.gpu)
    reader = create_easyocr_reader(detector_args)
    preview_dir = args.preview_dir.expanduser().resolve()
    preview_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    previews: list[tuple[Path, str]] = []
    total_started = perf_counter()
    total_ocr_seconds = 0.0
    for index, frame in enumerate(frames, start=1):
        frame_path = (manifest_dir / frame["path"]).resolve()
        preview_path = preview_dir / frame_path.name
        ocr_started = perf_counter()
        boxes, frame_width, frame_height = easyocr_boxes(
            reader,
            frame_path,
            detector_args.ocr_scale,
            detector_args.min_confidence,
            detector_args.min_chars,
        )
        ocr_seconds = perf_counter() - ocr_started
        total_ocr_seconds += ocr_seconds
        candidate = estimate_chat_crop(
            boxes=boxes,
            frame_width=frame_width,
            frame_height=frame_height,
            window_fracs=detector_args.window_fracs,
            window_step=detector_args.window_step,
            min_boxes=detector_args.min_boxes,
            min_lines=detector_args.min_lines,
            min_vertical_coverage=detector_args.min_vertical_coverage,
            right_edge_bonus=detector_args.right_edge_bonus,
            pad_x_frac=detector_args.pad_x_frac,
            pad_y_frac=detector_args.pad_y_frac,
            snap_pixels=detector_args.snap_pixels,
        )
        crop = candidate.crop if candidate else None
        layout_box = candidate.layout_box if candidate else None
        selected = candidate.selected if candidate else []
        draw_preview(frame_path, preview_path, crop, layout_box, selected)

        sample = {
            key: frame[key]
            for key in ("id", "role", "video_path", "slot", "fraction", "time_seconds", "timecode")
            if key in frame
        }
        sample.update(
            frame_path=relpath(frame_path, manifest_dir),
            preview_path=relpath(preview_path, manifest_dir),
            frame_size={"w": frame_width, "h": frame_height},
            crop=crop.to_json() if crop else None,
            layout_box=layout_box.to_json() if layout_box else None,
            score=round(candidate.score, 3) if candidate else 0.0,
            ocr_box_count=len(boxes),
            selected_box_count=len(selected),
            ocr_seconds=round(ocr_seconds, 3),
            all_boxes=[text_box_to_json(box) for box in boxes],
            selected_boxes=[text_box_to_json(box) for box in selected],
        )
        samples.append(sample)
        slot = frame.get("slot", frame.get("fraction", ""))
        previews.append((preview_path, f"{frame['id']} {frame['role']} {slot} crop={'yes' if crop else 'no'}"))
        print(f"[{index}/{len(frames)}] {frame_path.name}: boxes={len(boxes)} crop={'yes' if crop else 'no'}", flush=True)

    total_elapsed_seconds = perf_counter() - total_started
    result = {
        "schema_version": 1,
        "source_manifest": str(manifest_path),
        "settings": {
            "languages": detector_args.langs,
            "gpu": detector_args.gpu,
            "easyocr_module_path": str(args.easyocr_module_path.expanduser().resolve()),
            "model_download_enabled": False,
            "ocr_scale": detector_args.ocr_scale,
            "min_confidence": detector_args.min_confidence,
            "min_chars": detector_args.min_chars,
            "min_boxes": detector_args.min_boxes,
            "min_lines": detector_args.min_lines,
            "min_vertical_coverage": detector_args.min_vertical_coverage,
            "right_edge_bonus": detector_args.right_edge_bonus,
            "window_fracs": detector_args.window_fracs,
            "window_step": detector_args.window_step,
            "pad_x_frac": detector_args.pad_x_frac,
            "pad_y_frac": detector_args.pad_y_frac,
            "snap_pixels": detector_args.snap_pixels,
        },
        "samples": samples,
        "total_ocr_seconds": round(total_ocr_seconds, 3),
        "total_elapsed_seconds": round(total_elapsed_seconds, 3),
    }
    write_json_atomic(args.output.expanduser().resolve(), result)
    write_contact_sheet(previews, args.contact_sheet.expanduser().resolve())
    return result


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the current chat-crop detector on a frozen frame manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    parser.add_argument("--easyocr-module-path", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    return parser


def main() -> int:
    args = build_cli_parser().parse_args()
    result = evaluate_frames(args)
    print(f"Wrote {args.output.expanduser().resolve()}")
    print(f"OCR seconds: {result['total_ocr_seconds']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
