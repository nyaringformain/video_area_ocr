from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from adaptive_ocr.corpus_export import (
    CorpusExportError,
    build_regression_candidates,
    build_validation_candidates,
)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False),
        encoding="utf-8",
    )


def timeline(video_path: Path, *, side: str = "R") -> dict:
    x = 1200 if side == "R" else 0
    return {
        "schema_version": 1,
        "video_path": str(video_path),
        "duration_seconds": 1200.0,
        "frame_size": {"w": 1920, "h": 1080},
        "samples": [
            {
                "time_seconds": seconds,
                "crop": {"x": x, "y": 0, "w": 600, "h": 800},
                "preview_path": f"previews/sample-{sample_index}.jpg",
            }
            for sample_index, seconds in enumerate((300.0, 600.0, 900.0))
        ],
    }


class ValidationCandidateExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.legacy_root = self.root / "legacy"
        self.video_root = self.root / "videos"
        self.audit_manifest = (
            self.legacy_root
            / "runs"
            / "adaptive_layout_audit_20260724"
            / "side_change_candidates.json"
        )
        write_json(self.audit_manifest, [])

        self.spec = {
            "schema_version": 1,
            "dataset_version": "test-v1",
            "seed": "frozen",
            "audit_manifest": str(
                self.audit_manifest.relative_to(self.legacy_root)
            ),
            "videos": [],
        }
        for index in range(16):
            video_path = self.video_root / f"video-{index:02d}.mkv"
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video_path.write_bytes(b"video")
            timeline_path = (
                self.legacy_root
                / "runs"
                / "nfs_full_mkv_20260722"
                / f"video-{index:02d}.mkv.ocr"
                / "crop_timeline.json"
            )
            write_json(timeline_path, timeline(video_path))
            self.spec["videos"].append(
                {
                    "video_id": f"val-v{index + 1:02d}",
                    "video_path": video_path.relative_to(self.video_root).as_posix(),
                    "stress_hypotheses": ["moving_background"],
                }
            )

    def test_builds_deterministic_balanced_300_track_manifest(self) -> None:
        first = build_validation_candidates(
            self.spec,
            legacy_root=self.legacy_root,
            video_root=self.video_root,
        )
        second = build_validation_candidates(
            self.spec,
            legacy_root=self.legacy_root,
            video_root=self.video_root,
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first), 300)
        self.assertEqual(len({record["track_id"] for record in first}), 300)
        self.assertEqual(
            Counter(record["candidate_source"] for record in first),
            {
                "layout_audit": 16,
                "detector": 32,
                "random": 124,
                "stress": 128,
            },
        )

    def test_rejects_video_already_seen_in_legacy_audit(self) -> None:
        selected = self.spec["videos"][0]
        timeline_path = (
            "runs/nfs_full_mkv_20260722/"
            f"{selected['video_path']}.ocr/crop_timeline.json"
        )
        write_json(
            self.audit_manifest,
            [{"index": 1, "timeline": timeline_path}],
        )

        with self.assertRaisesRegex(CorpusExportError, "already in"):
            build_validation_candidates(
                self.spec,
                legacy_root=self.legacy_root,
                video_root=self.video_root,
            )


class RegressionCandidateExportTests(unittest.TestCase):
    def test_uses_localized_transition_and_representative_negative(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy_root = root / "legacy"
            video_root = root / "videos"
            audit_candidates = []
            for index, sides in ((1, ["R", "R", "L"]), (2, ["L", "R"])):
                video_path = video_root / f"audit-{index}.mkv"
                video_path.parent.mkdir(parents=True, exist_ok=True)
                video_path.write_bytes(b"video")
                relative_timeline = (
                    f"runs/nfs_full_mkv_20260722/audit-{index}.mkv.ocr/"
                    "crop_timeline.json"
                )
                write_json(
                    legacy_root / relative_timeline,
                    timeline(video_path),
                )
                audit_candidates.append(
                    {
                        "index": index,
                        "timeline": relative_timeline,
                        "detected_sides": sides,
                        "previews": [
                            (
                                f"{relative_timeline.removesuffix('crop_timeline.json')}"
                                f"previews/sample-{sample_index}.jpg"
                            )
                            for sample_index in (
                                range(3) if index == 1 else range(1, 3)
                            )
                        ],
                    }
                )

            manual_review = {
                "confirmed_candidates": [{"index": 1}],
                "false_candidate_indices": [2],
                "dominant_false_candidate_causes": ["game UI text"],
            }
            transition_spec = {
                "schema_version": 1,
                "dataset_version": "regression-test-v1",
                "transitions": {
                    "1": {
                        "transition_seconds": 500.0,
                        "before_seconds": 499.75,
                        "after_seconds": 500.25,
                        "start_seconds": 498.5,
                        "end_seconds": 501.5,
                        "candidate_bbox_norm": [0.0, 0.0, 1.0, 1.0],
                        "before_bbox_norm": [0.7, 0.0, 0.3, 0.5],
                        "after_bbox_norm": [0.0, 0.0, 0.3, 0.5],
                        "before_side": "R",
                        "after_side": "L",
                        "evidence": "manual frame localization",
                    }
                },
            }

            records = build_regression_candidates(
                audit_candidates,
                manual_review,
                transition_spec,
                legacy_root=legacy_root,
                video_root=video_root,
            )

            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["track_id"], "audit-001-transition")
            self.assertEqual(records[0]["start_seconds"], 498.5)
            self.assertEqual(
                records[0]["metadata"]["audit_outcome"], "confirmed_change"
            )
            self.assertEqual(records[1]["track_id"], "audit-002-negative")
            self.assertEqual(records[1]["start_seconds"], 598.5)
            self.assertEqual(records[1]["metadata"]["sample_index"], 1)


if __name__ == "__main__":
    unittest.main()
