from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from adaptive_ocr.clips import prepare_clips, resolve_video_path
from adaptive_ocr.storage import DatasetError, import_candidates, init_dataset
from tests.helpers import candidate


class ClipPreparationTests(unittest.TestCase):
    def test_resolve_video_path_rejects_escape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(DatasetError, "escapes"):
                resolve_video_path(Path(directory), "../video.mkv")

    def test_prepare_clips_uses_atomic_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = init_dataset(root / "corpus")
            record = candidate()
            import_candidates(paths, [record])
            source = root / "videos" / record["video_path"]
            source.parent.mkdir(parents=True)
            source.write_bytes(b"fake source")
            commands = []

            def fake_runner(command, **kwargs):
                commands.append(command)
                Path(command[-1]).write_bytes(b"fake mp4")
                return subprocess.CompletedProcess(command, 0, "", "")

            summary = prepare_clips(paths, root / "videos", runner=fake_runner)

            self.assertEqual(summary["created"], 1)
            self.assertEqual(summary["failed"], [])
            self.assertEqual(
                (paths.clips / "track-000.mp4").read_bytes(), b"fake mp4"
            )
            self.assertIn("-ss", commands[0])
            self.assertIn("-t", commands[0])
            self.assertEqual(
                commands[0][commands[0].index("-abort_on") + 1],
                "empty_output",
            )
            self.assertIn(
                "fps=30,scale='trunc(min(1280,iw)/2)*2':-2,format=yuv420p",
                commands[0],
            )


if __name__ == "__main__":
    unittest.main()
