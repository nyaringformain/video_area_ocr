from __future__ import annotations

import unittest
from datetime import datetime, timezone

from adaptive_ocr.models import (
    ValidationError,
    validate_candidate,
    validate_label_revision,
)
from tests.helpers import candidate, editable_label


class CandidateValidationTests(unittest.TestCase):
    def test_valid_candidate_is_normalized(self) -> None:
        result = validate_candidate(candidate())

        self.assertEqual(result["start_seconds"], 10.0)
        self.assertEqual(result["candidate_bbox_norm"], [0.62, 0.08, 0.34, 0.84])

    def test_track_must_be_two_to_four_seconds(self) -> None:
        record = candidate()
        record["end_seconds"] = 11.99

        with self.assertRaisesRegex(ValidationError, "between 2 and 4"):
            validate_candidate(record)

    def test_bbox_must_stay_inside_frame(self) -> None:
        record = candidate()
        record["candidate_bbox_norm"] = [0.8, 0.1, 0.3, 0.2]

        with self.assertRaisesRegex(ValidationError, "inside"):
            validate_candidate(record)

    def test_video_path_cannot_escape_root(self) -> None:
        record = candidate()
        record["video_path"] = "../secret.mkv"

        with self.assertRaisesRegex(ValidationError, "relative"):
            validate_candidate(record)


class LabelValidationTests(unittest.TestCase):
    def make_revision(self, classification: str = "uncertain") -> dict:
        return {
            "schema_version": 1,
            "revision_id": "r-001",
            "track_id": "track-000",
            "reviewer": "reviewer-a",
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "parent_revision_id": None,
            **editable_label(classification),
        }

    def test_stream_chat_requires_bbox(self) -> None:
        revision = self.make_revision("stream_chat")
        revision["chat_bboxes_norm"] = []

        with self.assertRaisesRegex(ValidationError, "require at least one"):
            validate_label_revision(revision)

    def test_non_chat_class_rejects_stream_bbox(self) -> None:
        revision = self.make_revision("subtitle")
        revision["chat_bboxes_norm"] = [[0.1, 0.1, 0.2, 0.2]]

        with self.assertRaisesRegex(ValidationError, "must not contain"):
            validate_label_revision(revision)

    def test_true_layout_change_requires_time(self) -> None:
        revision = self.make_revision()
        revision["temporal"]["layout_change"] = True

        with self.assertRaisesRegex(ValidationError, "is required"):
            validate_label_revision(revision)

    def test_multiline_notes_are_valid(self) -> None:
        revision = self.make_revision()
        revision["notes"] = "첫 줄\n둘째 줄"

        result = validate_label_revision(revision)

        self.assertEqual(result["notes"], "첫 줄\n둘째 줄")

    def test_naive_review_timestamp_is_rejected(self) -> None:
        revision = self.make_revision()
        revision["reviewed_at"] = "2026-07-24T12:00:00"

        with self.assertRaisesRegex(ValidationError, "timezone"):
            validate_label_revision(revision)

    def test_reference_requires_offset_evidence(self) -> None:
        revision = self.make_revision()
        revision["reference"] = {
            "messages": ["메시지"],
            "source": "manual",
            "display_offset_seconds": None,
            "offset_evidence": "",
        }

        with self.assertRaisesRegex(ValidationError, "must not be empty"):
            validate_label_revision(revision)


if __name__ == "__main__":
    unittest.main()
