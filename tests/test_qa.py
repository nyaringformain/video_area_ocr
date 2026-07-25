from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from adaptive_ocr.qa import bbox_sets_agree, validate_dataset
from adaptive_ocr.splits import create_video_splits
from adaptive_ocr.storage import (
    atomic_write_json,
    atomic_write_jsonl,
    import_candidates,
    init_dataset,
)
from tests.helpers import candidate, editable_label


class DatasetQaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.paths = init_dataset(Path(self.temporary.name) / "corpus")

    def build_ready_corpus(self) -> None:
        classes = [
            "stream_chat",
            "subtitle",
            "game_ui",
            "in_game_chat",
            "document_or_web",
            "mixed",
            "none",
            "uncertain",
        ]
        stressors = [
            "transparent",
            "moving_background",
            "animated_emote",
            "occluded",
            "multiple_text_regions",
            "dense_chat",
            "small_font",
        ]
        sources = ["layout_audit", "detector", "random", "stress"]
        records = []
        for index in range(300):
            record = candidate(
                index,
                video_id=f"video-{index % 12:02d}",
                source=sources[index % len(sources)],
            )
            records.append(record)
        import_candidates(self.paths, records)
        split_data = create_video_splits(
            records,
            dataset_version="qa-v1",
            seed="frozen",
            holdout_fraction=0.25,
        )
        atomic_write_json(self.paths.splits, split_data)
        for record in records:
            (self.paths.clips / f"{record['track_id']}.mp4").write_bytes(b"clip")

        label_revisions = []
        for index, record in enumerate(records):
            reference = None
            if index == 0:
                reference = {
                    "messages": ["정답 메시지"],
                    "source": "manual transcript",
                    "display_offset_seconds": 1.25,
                    "offset_evidence": "두 프레임에서 직접 확인",
                }
            payload = editable_label(
                classes[index % len(classes)],
                stressors=[stressors[index]] if index < len(stressors) else [],
                reference=reference,
            )
            label_revisions.append(
                {
                    "schema_version": 1,
                    "revision_id": f"r-a-{index:03d}",
                    "track_id": record["track_id"],
                    "reviewer": "reviewer-a",
                    "reviewed_at": "2026-07-24T00:00:00Z",
                    "parent_revision_id": None,
                    **payload,
                }
            )
        for index in range(30):
            classification = classes[index % len(classes)]
            if index == 0:
                classification = "mixed"
            label_revisions.append(
                {
                    "schema_version": 1,
                    "revision_id": f"r-b-{index:03d}",
                    "track_id": records[index]["track_id"],
                    "reviewer": "reviewer-b",
                    "reviewed_at": "2026-07-24T00:00:00Z",
                    "parent_revision_id": None,
                    **editable_label(
                        classification,
                        stressors=(
                            [stressors[index]]
                            if index < len(stressors)
                            else []
                        ),
                        reference=(
                            {
                                "messages": ["정답 메시지"],
                                "source": "manual transcript",
                                "display_offset_seconds": 1.25,
                                "offset_evidence": "두 프레임에서 직접 확인",
                            }
                            if index == 0
                            else None
                        ),
                    ),
                }
            )
        atomic_write_jsonl(self.paths.labels, label_revisions)

    def test_ready_corpus_passes_structural_and_gate_checks(self) -> None:
        self.build_ready_corpus()

        report = validate_dataset(self.paths)

        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["gate_failures"], [])
        self.assertEqual(report["metrics"]["double_reviewed_tracks"], 30)
        self.assertEqual(report["metrics"]["disagreement_tracks"], 1)
        self.assertTrue((self.paths.qa / "disagreements.json").is_file())

    def test_empty_corpus_is_incomplete_but_not_structurally_invalid(self) -> None:
        report = validate_dataset(self.paths)

        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["errors"], [])
        self.assertTrue(report["gate_failures"])

    def test_bbox_agreement_is_order_independent(self) -> None:
        first = [[0.1, 0.1, 0.2, 0.2], [0.6, 0.2, 0.2, 0.3]]
        second = [first[1], first[0]]

        self.assertTrue(bbox_sets_agree(first, second))


if __name__ == "__main__":
    unittest.main()
