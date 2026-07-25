from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from adaptive_ocr.clips import prepare_clips
from adaptive_ocr.models import ValidationError
from adaptive_ocr.qa import validate_dataset
from adaptive_ocr.server import serve
from adaptive_ocr.splits import create_video_splits
from adaptive_ocr.storage import (
    DatasetError,
    atomic_write_json,
    dataset_paths,
    import_candidates,
    init_dataset,
    load_candidates,
    read_jsonl,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adaptive-ocr",
        description="Build and review the temporal chat-region validation corpus.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser(
        "init", help="create a new, empty validation corpus"
    )
    init_parser.add_argument("dataset")

    import_parser = subparsers.add_parser(
        "import-candidates",
        help="validate and append candidate tracks from a JSONL file",
    )
    import_parser.add_argument("dataset")
    import_parser.add_argument("input")

    split_parser = subparsers.add_parser(
        "split",
        help="freeze deterministic development/holdout assignments by video",
    )
    split_parser.add_argument("dataset")
    split_parser.add_argument("--dataset-version", required=True)
    split_parser.add_argument("--seed", required=True)
    split_parser.add_argument("--holdout-fraction", type=float, default=0.2)

    clips_parser = subparsers.add_parser(
        "prepare-clips", help="create 2-4 second MP4 review clips with FFmpeg"
    )
    clips_parser.add_argument("dataset")
    clips_parser.add_argument("--video-root", required=True)
    clips_parser.add_argument("--ffmpeg", default="ffmpeg")
    clips_parser.add_argument("--overwrite", action="store_true")

    serve_parser = subparsers.add_parser("serve", help="start the local review UI")
    serve_parser.add_argument("dataset")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8765)

    validate_parser = subparsers.add_parser(
        "validate", help="validate corpus structure and stage-one gates"
    )
    validate_parser.add_argument("dataset")
    validate_parser.add_argument(
        "--strict",
        action="store_true",
        help="fail while any stage-one gate is incomplete",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            paths = init_dataset(args.dataset)
            print(f"Created validation corpus: {paths.root}")
            return 0

        paths = dataset_paths(args.dataset)
        if args.command == "import-candidates":
            incoming = read_jsonl(Path(args.input).expanduser().resolve())
            count = import_candidates(paths, incoming)
            print(f"Imported {count} candidate tracks.")
            return 0
        if args.command == "split":
            if paths.splits.exists():
                raise DatasetError(
                    f"split is already frozen at {paths.splits}; create a new "
                    "dataset version to change it"
                )
            candidates = load_candidates(paths)
            split_data = create_video_splits(
                candidates,
                dataset_version=args.dataset_version,
                seed=args.seed,
                holdout_fraction=args.holdout_fraction,
            )
            atomic_write_json(paths.splits, split_data)
            counts = {
                split: list(split_data["videos"].values()).count(split)
                for split in ("development", "holdout")
            }
            print(
                "Frozen video split: "
                f"{counts['development']} development, {counts['holdout']} holdout."
            )
            return 0
        if args.command == "prepare-clips":
            summary = prepare_clips(
                paths,
                args.video_root,
                ffmpeg=args.ffmpeg,
                overwrite=args.overwrite,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 1 if summary["failed"] else 0
        if args.command == "serve":
            if not 0 <= args.port <= 65_535:
                parser.error("--port must be between 0 and 65535")
            serve(paths, host=args.host, port=args.port)
            return 0
        if args.command == "validate":
            report = validate_dataset(paths)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            if report["errors"]:
                return 1
            if args.strict and report["gate_failures"]:
                return 1
            return 0
        parser.error(f"unknown command: {args.command}")
    except (DatasetError, ValidationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2
