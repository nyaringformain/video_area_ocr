from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from adaptive_ocr.corpus_export import (
    CorpusExportError,
    build_regression_candidates,
    build_validation_candidates,
)
from adaptive_ocr.storage import atomic_write_jsonl


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export reproducible stage-1 candidate manifests."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validation = subparsers.add_parser(
        "validation", help="export the 16-video blind validation manifest"
    )
    validation.add_argument("--spec", required=True)
    validation.add_argument("--legacy-root", required=True)
    validation.add_argument("--video-root", required=True)
    validation.add_argument("--output", required=True)

    regression = subparsers.add_parser(
        "regression", help="export the frozen legacy audit regression manifest"
    )
    regression.add_argument("--audit-dir", required=True)
    regression.add_argument("--transition-spec", required=True)
    regression.add_argument("--legacy-root", required=True)
    regression.add_argument("--video-root", required=True)
    regression.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        legacy_root = Path(args.legacy_root)
        video_root = Path(args.video_root)
        if args.command == "validation":
            records = build_validation_candidates(
                _read_json(Path(args.spec)),
                legacy_root=legacy_root,
                video_root=video_root,
            )
        else:
            audit_dir = Path(args.audit_dir)
            records = build_regression_candidates(
                _read_json(audit_dir / "side_change_candidates.json"),
                _read_json(audit_dir / "manual_review.json"),
                _read_json(Path(args.transition_spec)),
                legacy_root=legacy_root,
                video_root=video_root,
            )
        output = Path(args.output).expanduser().resolve()
        atomic_write_jsonl(output, records)
        source_counts = {
            source: sum(record["candidate_source"] == source for record in records)
            for source in ("layout_audit", "detector", "random", "stress")
        }
        print(
            json.dumps(
                {
                    "output": str(output),
                    "tracks": len(records),
                    "videos": len({record["video_id"] for record in records}),
                    "candidate_sources": source_counts,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except (CorpusExportError, KeyError, TypeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
