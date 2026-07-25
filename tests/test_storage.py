from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from adaptive_ocr.storage import (
    DatasetError,
    atomic_write_json,
    import_candidates,
    init_dataset,
    load_labels,
    save_label_revision,
)
from tests.helpers import candidate, editable_label


class DatasetStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.paths = init_dataset(Path(self.temporary.name) / "corpus")

    def test_init_refuses_to_overwrite_corpus(self) -> None:
        with self.assertRaisesRegex(DatasetError, "refusing to overwrite"):
            init_dataset(self.paths.root)

    def test_candidate_ids_are_immutable(self) -> None:
        import_candidates(self.paths, [candidate()])

        with self.assertRaisesRegex(DatasetError, "duplicate track_id"):
            import_candidates(self.paths, [candidate()])

    def test_video_id_cannot_map_to_two_paths(self) -> None:
        first = candidate(0, video_id="video-shared")
        second = candidate(1, video_id="video-shared")
        second["video_path"] = "videos/a-different-file.mkv"

        with self.assertRaisesRegex(DatasetError, "maps to both"):
            import_candidates(self.paths, [first, second])

    def test_split_freezes_candidate_manifest(self) -> None:
        atomic_write_json(
            self.paths.splits,
            {
                "schema_version": 1,
                "dataset_version": "v1",
                "seed": "seed",
                "holdout_fraction": 0.5,
                "videos": {"a": "development", "b": "holdout"},
            },
        )

        with self.assertRaisesRegex(DatasetError, "manifest is frozen"):
            import_candidates(self.paths, [candidate()])

    def test_label_updates_append_revision_chain(self) -> None:
        import_candidates(self.paths, [candidate()])
        first = save_label_revision(
            self.paths, "track-000", "reviewer-a", editable_label()
        )
        second_fields = editable_label()
        second_fields["notes"] = "updated"
        second = save_label_revision(
            self.paths, "track-000", "reviewer-a", second_fields
        )

        labels = load_labels(self.paths, known_track_ids={"track-000"})
        self.assertEqual(len(labels), 2)
        self.assertIsNone(first["parent_revision_id"])
        self.assertEqual(second["parent_revision_id"], first["revision_id"])
        self.assertEqual(labels[0]["notes"], "")
        self.assertEqual(labels[1]["notes"], "updated")

    def test_system_fields_cannot_be_overridden(self) -> None:
        import_candidates(self.paths, [candidate()])
        payload = editable_label()
        payload["track_id"] = "another-track"

        with self.assertRaisesRegex(DatasetError, "unknown editable"):
            save_label_revision(
                self.paths, "track-000", "reviewer-a", payload
            )

    def test_layout_change_time_must_be_inside_track(self) -> None:
        import_candidates(self.paths, [candidate()])
        payload = editable_label()
        payload["temporal"]["layout_change"] = True
        payload["temporal"]["layout_change_seconds"] = 14.0

        with self.assertRaisesRegex(DatasetError, "inside"):
            save_label_revision(
                self.paths, "track-000", "reviewer-a", payload
            )


if __name__ == "__main__":
    unittest.main()
