from __future__ import annotations

import unittest

from adaptive_ocr.models import ValidationError
from adaptive_ocr.splits import create_video_splits, validate_video_splits
from tests.helpers import candidate


class VideoSplitTests(unittest.TestCase):
    def test_split_is_deterministic_and_video_level(self) -> None:
        records = []
        for index in range(12):
            records.append(candidate(index, video_id=f"video-{index:02d}"))
            extra = candidate(index + 100, video_id=f"video-{index:02d}")
            extra["track_id"] = f"extra-{index:02d}"
            records.append(extra)

        first = create_video_splits(
            records,
            dataset_version="v1",
            seed="fixed",
            holdout_fraction=0.25,
        )
        second = create_video_splits(
            reversed(records),
            dataset_version="v1",
            seed="fixed",
            holdout_fraction=0.25,
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first["videos"]), 12)
        self.assertEqual(list(first["videos"].values()).count("holdout"), 3)

    def test_at_least_two_videos_are_required(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            create_video_splits(
                [candidate()],
                dataset_version="v1",
                seed="fixed",
                holdout_fraction=0.2,
            )

    def test_validation_detects_missing_video(self) -> None:
        data = {
            "schema_version": 1,
            "dataset_version": "v1",
            "seed": "fixed",
            "holdout_fraction": 0.5,
            "videos": {
                "video-00": "development",
                "video-01": "holdout",
            },
        }

        with self.assertRaisesRegex(ValidationError, "missing candidate"):
            validate_video_splits(
                data,
                expected_video_ids={"video-00", "video-01", "video-02"},
            )


if __name__ == "__main__":
    unittest.main()
