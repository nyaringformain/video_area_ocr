import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from video_chat_ocr import (
    Box,
    CommandError,
    CropDetector,
    TextBox,
    build_parser,
    estimate_chat_crop,
    extract_frame,
    run_video_batch,
    sample_times_from_fractions,
)


FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080


def make_box(
    x: int,
    y: int,
    width: int,
    height: int,
    confidence: float,
    text: str,
) -> TextBox:
    return TextBox(
        box=Box(x=x, y=y, w=width, h=height),
        text=text,
        confidence=confidence,
    )


def estimate_with_cli_defaults(boxes: list[TextBox]):
    args = build_parser().parse_args(["detect", "video.mkv"])
    return estimate_chat_crop(
        boxes=boxes,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
        window_fracs=args.window_fracs,
        window_step=args.window_step,
        min_boxes=args.min_boxes,
        min_lines=args.min_lines,
        min_vertical_coverage=args.min_vertical_coverage,
        right_edge_bonus=args.right_edge_bonus,
        pad_x_frac=args.pad_x_frac,
        pad_y_frac=args.pad_y_frac,
        snap_pixels=args.snap_pixels,
    )


def sparse_right_chat() -> list[TextBox]:
    return [
        make_box(
            x=1380 + (index % 2) * 8,
            y=40 + index * 88,
            width=120 + index * 18,
            height=32,
            confidence=0.95,
            text=f"chat {index}",
        )
        for index in range(6)
    ]


class ChatCropRegressionTests(unittest.TestCase):
    def test_sparse_six_line_right_edge_chat_is_detected_by_defaults(self) -> None:
        candidate = estimate_with_cli_defaults(sparse_right_chat())

        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertGreater(candidate.crop.cx, FRAME_WIDTH / 2)

    def test_aligned_chat_beats_dense_multi_column_document_text(self) -> None:
        document_boxes = [
            make_box(
                x=170 + column * 78 + (row % 2) * 5,
                y=20 + row * 88,
                width=42,
                height=16,
                confidence=0.55,
                text=f"doc {row}-{column}",
            )
            for row in range(5)
            for column in range(5)
        ]

        candidate = estimate_with_cli_defaults(document_boxes + sparse_right_chat())

        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertGreater(candidate.crop.cx, FRAME_WIDTH / 2)


class EasyOcrStorageTests(unittest.TestCase):
    def test_configured_module_path_avoids_readonly_home_and_disables_download(self) -> None:
        with TemporaryDirectory() as temp_dir:
            module_path = Path(temp_dir) / "easyocr"
            args = build_parser().parse_args(
                [
                    "detect",
                    "video.mkv",
                    "--easyocr-module-path",
                    str(module_path),
                    "--no-model-download",
                ]
            )
            reader = object()
            reader_constructor = Mock(return_value=reader)

            with patch.dict(
                "sys.modules",
                {"easyocr": SimpleNamespace(Reader=reader_constructor)},
            ):
                detector = CropDetector(args, Path(temp_dir) / "output")
                self.assertIs(detector.get_reader(), reader)

            reader_constructor.assert_called_once_with(
                ["ko", "en"],
                gpu=False,
                model_storage_directory=str(module_path.resolve() / "model"),
                user_network_directory=str(module_path.resolve() / "user_network"),
                download_enabled=False,
            )


class VideoBatchTests(unittest.TestCase):
    def test_failure_is_recorded_without_stopping_later_videos(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "videos"
            output_dir = root / "runs"
            videos = [
                input_dir / "first.mkv",
                input_dir / "broken.mkv",
                input_dir / "nested" / "last.mp4",
            ]
            processed = []

            def process_video(video_path: Path, video_output: Path) -> None:
                processed.append((video_path.name, video_output.relative_to(output_dir).as_posix()))
                if video_path.name == "broken.mkv":
                    raise RuntimeError("invalid NAL unit\n" + "decoder noise\n" * 500)

            manifest = run_video_batch(videos, input_dir, output_dir, process_video)

            self.assertEqual([name for name, _ in processed], ["first.mkv", "broken.mkv", "last.mp4"])
            self.assertEqual(manifest["succeeded"], 2)
            self.assertEqual(manifest["failed"], 1)
            self.assertEqual(
                [entry["status"] for entry in manifest["videos"]],
                ["success", "failed", "success"],
            )
            self.assertEqual(manifest["videos"][1]["error_type"], "RuntimeError")
            self.assertIn("invalid NAL unit", manifest["videos"][1]["error"])
            self.assertLessEqual(len(manifest["videos"][1]["error"]), 4000)
            self.assertTrue(manifest["videos"][1]["error_truncated"])
            self.assertEqual(
                processed[2][1],
                "nested/last.mp4.ocr",
            )

            persisted = json.loads((output_dir / "batch_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted, manifest)

    def test_resume_skips_completed_videos_after_interruption(self) -> None:
        class SimulatedInterruption(BaseException):
            pass

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "videos"
            output_dir = root / "runs"
            videos = [input_dir / "first.mkv", input_dir / "second.mkv", input_dir / "last.mkv"]
            first_pass = []

            def interrupt_on_second(video_path: Path, _video_output: Path) -> None:
                first_pass.append(video_path.name)
                if video_path.name == "second.mkv":
                    raise SimulatedInterruption

            with self.assertRaises(SimulatedInterruption):
                run_video_batch(videos, input_dir, output_dir, interrupt_on_second)

            partial = json.loads((output_dir / "batch_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(first_pass, ["first.mkv", "second.mkv"])
            self.assertEqual(partial["completed"], 1)
            self.assertEqual(partial["total"], 3)

            resumed = []

            def finish(video_path: Path, _video_output: Path) -> None:
                resumed.append(video_path.name)

            manifest = run_video_batch(videos, input_dir, output_dir, finish, resume=True)

            self.assertEqual(resumed, ["second.mkv", "last.mkv"])
            self.assertEqual(manifest["completed"], 3)
            self.assertEqual(manifest["succeeded"], 3)


class FractionalSamplingTests(unittest.TestCase):
    def test_cli_fraction_samples_are_bounded_to_three_fixed_times(self) -> None:
        args = build_parser().parse_args(
            ["detect", "video.mkv", "--sample-fractions", "0.25,0.5,0.75"]
        )

        self.assertEqual(args.sample_fractions, [0.25, 0.5, 0.75])
        self.assertEqual(
            sample_times_from_fractions(10.0, 110.0, args.sample_fractions),
            [35.0, 60.0, 85.0],
        )


class FrameExtractionTests(unittest.TestCase):
    def test_zero_exit_without_frame_preserves_ffmpeg_stderr(self) -> None:
        completed = SimpleNamespace(
            returncode=0,
            stdout="",
            stderr="Invalid NAL unit size (354527624 > 1940)",
        )

        with TemporaryDirectory() as temp_dir, patch(
            "video_chat_ocr.require_command"
        ), patch("video_chat_ocr.subprocess.run", return_value=completed):
            with self.assertRaisesRegex(CommandError, "Invalid NAL unit size"):
                extract_frame(Path("broken.mkv"), 10406.796, Path(temp_dir) / "frame.png")


if __name__ == "__main__":
    unittest.main()
