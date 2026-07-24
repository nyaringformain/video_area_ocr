import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import paddle_chat_ocr

from paddle_chat_ocr import (
    OcrBox,
    OcrRow,
    TemporalRowTracker,
    group_ocr_boxes,
    normalize_for_match,
    parse_crop,
    reconcile_observations,
    rows_from_paddle_output,
    select_video_shard,
    write_events,
)


def row(text: str, y: int, confidence: float = 0.95) -> OcrRow:
    return OcrRow(text=text, confidence=confidence, x=10, y=y, w=180, h=24)


class TextNormalizationTests(unittest.TestCase):
    def test_nfkc_casefold_and_whitespace_are_used_only_for_matching(self) -> None:
        self.assertEqual(normalize_for_match(" Ａ B\t씨 "), "ab씨")

    def test_repeated_text_similarity_reuses_the_levenshtein_result(self) -> None:
        left = "cache-probe-alpha"
        right = "cache-probe-omega"
        cache_clear = getattr(paddle_chat_ocr.text_similarity, "cache_clear", None)
        if cache_clear is not None:
            cache_clear()

        with patch.object(
            paddle_chat_ocr,
            "levenshtein",
            wraps=paddle_chat_ocr.levenshtein,
        ) as levenshtein:
            scores = [
                paddle_chat_ocr.text_similarity(left, right) for _ in range(5)
            ]

        self.assertEqual(scores, [scores[0]] * 5)
        self.assertEqual(levenshtein.call_count, 1)


class OcrRowGroupingTests(unittest.TestCase):
    def test_boxes_on_the_same_visual_line_are_joined_in_reading_order(self) -> None:
        boxes = [
            OcrBox(text="안녕하세요", confidence=0.95, x1=72, y1=12, x2=170, y2=36),
            OcrBox(text="사용자", confidence=0.90, x1=10, y1=10, x2=62, y2=35),
            OcrBox(text="다음 줄", confidence=0.98, x1=12, y1=58, x2=100, y2=84),
        ]

        rows = group_ocr_boxes(boxes, scale=1.0)

        self.assertEqual([item.text for item in rows], ["사용자 안녕하세요", "다음 줄"])
        self.assertAlmostEqual(rows[0].confidence, (0.90 * 3 + 0.95 * 5) / 8)
        self.assertEqual((rows[0].x, rows[0].y, rows[0].w, rows[0].h), (10, 10, 160, 26))

    def test_tiny_artifact_is_removed_and_scaled_coordinates_return_to_crop_space(self) -> None:
        output = {
            "res": {
                "rec_texts": ["정상 메시지", "1"],
                "rec_scores": [0.98, 0.60],
                "rec_boxes": [[15, 30, 300, 78], [30, 6, 45, 15]],
            }
        }

        rows = rows_from_paddle_output(output, scale=1.5, min_confidence=0.40)

        self.assertEqual([item.text for item in rows], ["정상 메시지"])
        self.assertEqual((rows[0].x, rows[0].y, rows[0].w, rows[0].h), (10, 20, 190, 32))


class TemporalRowTrackerTests(unittest.TestCase):
    def test_alignment_computes_each_track_canonical_variant_once(self) -> None:
        track = paddle_chat_ocr._Track.create(
            event_id=1,
            timestamp=0.0,
            row=row("variant-00", 100, 0.50),
            initial_snapshot=False,
        )
        for index in range(1, 12):
            track.add(index * 0.25, row(f"variant-{index:02}", 100, 0.50))
        candidates = [row(f"candidate-{index:02}", 100, 0.50) for index in range(8)]
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        similarity_calls = 0
        original_similarity = paddle_chat_ocr.text_similarity

        def counting_similarity(left: str, right: str) -> float:
            nonlocal similarity_calls
            similarity_calls += 1
            return original_similarity(left, right)

        with patch.object(paddle_chat_ocr, "text_similarity", counting_similarity):
            tracker._align([track], candidates)

        variant_count = len(track.variants)
        self.assertEqual(
            similarity_calls,
            variant_count**2 + variant_count * len(candidates),
        )

    def test_adding_an_observation_invalidates_the_canonical_variant(self) -> None:
        track = paddle_chat_ocr._Track.create(
            event_id=1,
            timestamp=0.0,
            row=row("cat", 100, 0.10),
            initial_snapshot=False,
        )
        self.assertEqual(track.canonical_variant().normalized, "cat")

        track.add(0.25, row("dog", 100, 0.99))

        self.assertEqual(track.canonical_variant().normalized, "dog")

    def test_repeated_frames_and_upward_scroll_emit_each_message_once(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("첫 번째", 100), row("두 번째", 140)])
        tracker.update(0.25, [row("첫 번째", 100), row("두 번째", 140)])
        tracker.update(0.50, [row("첫 번째", 60), row("두 번째", 100), row("세 번째", 140)])

        events = tracker.finish(2.0)

        self.assertEqual([event.text for event in events], ["첫 번째", "두 번째", "세 번째"])
        self.assertEqual([event.observation_count for event in events], [3, 3, 1])

    def test_one_missed_ocr_frame_does_not_duplicate_a_message(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("잠깐 누락", 100)])
        tracker.update(0.25, [])
        tracker.update(0.50, [row("잠깐 누락", 80)])

        events = tracker.finish(2.0)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].observation_count, 2)

    def test_temporal_consensus_prefers_the_repeated_ocr_variant(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("안녕하세요", 100, 0.72)])
        tracker.update(0.25, [row("안녕하세오", 80, 0.65)])
        tracker.update(0.50, [row("안녕하세요", 60, 0.96)])

        events = tracker.finish(2.0)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text, "안녕하세요")
        self.assertEqual(events[0].observation_count, 3)

    def test_low_confidence_text_changes_at_the_same_position_are_one_track(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("?E??????", 100, 0.48)])
        tracker.update(0.25, [row("????????", 100, 0.52)])
        tracker.update(0.50, [row("??????????????", 100, 0.57)])

        events = tracker.finish(2.0)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text, "??????????????")
        self.assertEqual(events[0].observation_count, 3)

    def test_wide_question_run_survives_long_ocr_gaps_and_scroll(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(
            0.00,
            [OcrRow("?t?TTTT???", 0.40, x=10, y=137, w=167, h=15)],
        )
        tracker.update(3.25, [OcrRow("?????", 0.52, x=10, y=90, w=167, h=16)])
        tracker.update(3.50, [OcrRow("??????", 0.55, x=10, y=90, w=167, h=16)])
        tracker.update(3.75, [OcrRow("?????", 0.51, x=10, y=90, w=167, h=16)])
        tracker.update(8.50, [OcrRow("??E???????", 0.47, x=9, y=42, w=169, h=19)])

        events = tracker.finish(10.0)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text, "?" * 19)
        self.assertEqual(events[0].observation_count, 5)

    def test_scroll_motion_is_applied_to_temporarily_missing_rows(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(
            0.00,
            [
                OcrRow("??????????", 0.52, x=10, y=100, w=167, h=16),
                row("아래 메시지", 140),
            ],
        )
        tracker.update(0.25, [row("아래 메시지", 90)])
        tracker.update(
            3.25,
            [
                OcrRow("????????", 0.50, x=10, y=50, w=167, h=16),
                row("아래 메시지", 90),
            ],
        )

        events = tracker.finish(4.0)

        question_events = [event for event in events if set(event.text) == {"?"}]
        self.assertEqual(len(question_events), 1)
        self.assertEqual(question_events[0].observation_count, 2)

    def test_top_row_can_reappear_after_a_short_clipping_gap(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [OcrRow("?", 0.99, x=10, y=44, w=12, h=15)])
        tracker.update(2.00, [])
        tracker.update(2.25, [OcrRow("?", 0.99, x=10, y=44, w=12, h=15)])

        events = tracker.finish(4.0)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].observation_count, 2)

    def test_low_confidence_repeated_symbol_does_not_replace_short_high_confidence_message(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("?", 100, 0.98)])
        tracker.update(0.25, [row("77?", 100, 0.43)])

        events = tracker.finish(2.0)

        self.assertEqual([event.text for event in events], ["?", "77?"])

    def test_high_confidence_different_text_at_the_same_position_is_new(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("첫 문장", 100, 0.98)])
        tracker.update(0.25, [row("전혀 다른 문장", 100, 0.97)])

        events = tracker.finish(2.0)

        self.assertEqual([event.text for event in events], ["첫 문장", "전혀 다른 문장"])

    def test_low_confidence_laughter_variants_at_the_same_position_are_merged(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("ㅋㅋ", 100, 0.70)])
        tracker.update(0.25, [row("크ㅋ", 100, 0.55)])
        tracker.update(0.50, [row("7ㅋ", 100, 0.45)])
        tracker.update(0.75, [row("ㅋㅋ", 100, 0.65)])

        events = tracker.finish(2.0)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text, "ㅋㅋ")
        self.assertEqual(events[0].observation_count, 4)

    def test_late_detection_above_an_existing_row_is_ordered_before_it(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("나중 메시지", 140)])
        tracker.update(0.25, [row("먼저 있었던 메시지", 80), row("나중 메시지", 140)])
        tracker.update(0.50, [row("먼저 있었던 메시지", 60), row("나중 메시지", 120)])

        events = tracker.finish(2.0)

        self.assertEqual([event.text for event in events], ["먼저 있었던 메시지", "나중 메시지"])
        self.assertEqual([event.sequence_index for event in events], [1, 2])

    def test_identical_new_message_at_the_bottom_is_not_deduplicated(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("ㅋㅋㅋ", 100)])
        tracker.update(0.25, [row("ㅋㅋㅋ", 60), row("ㅋㅋㅋ", 140)])

        events = tracker.finish(2.0)

        self.assertEqual([event.text for event in events], ["ㅋㅋㅋ", "ㅋㅋㅋ"])
        self.assertEqual([event.observation_count for event in events], [2, 1])

    def test_unmatched_top_clipped_variants_are_not_new_messages(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("기존 메시지", 80)])
        tracker.update(0.25, [row("전혀 다르게 오인", 0), row("기존 메시지", 60)])
        tracker.update(0.50, [row("또 다르게 오인", 1), row("기존 메시지", 40)])

        events = tracker.finish(2.0)

        self.assertEqual([event.text for event in events], ["기존 메시지"])


class CropParsingTests(unittest.TestCase):
    def test_crop_uses_x_y_width_height(self) -> None:
        crop = parse_crop("100,20,400,900")
        self.assertEqual((crop.x, crop.y, crop.w, crop.h), (100, 20, 400, 900))

    def test_video_shards_are_deterministic_and_disjoint(self) -> None:
        videos = [Path(f"video-{index}.mkv") for index in range(5)]

        first = select_video_shard(videos, shard_count=2, shard_index=0)
        second = select_video_shard(videos, shard_count=2, shard_index=1)

        self.assertEqual(first, [videos[0], videos[2], videos[4]])
        self.assertEqual(second, [videos[1], videos[3]])
        self.assertEqual(set(first).intersection(second), set())


class BatchWorkerIsolationTests(unittest.TestCase):
    def test_batch_runs_each_video_in_a_fresh_python_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            input_root = Path(directory) / "inputs"
            output_root = Path(directory) / "outputs"
            input_root.mkdir()
            for name in ("first.mkv", "second.mkv"):
                (input_root / name).touch()
            args = paddle_chat_ocr.build_parser().parse_args(
                [
                    "batch",
                    str(input_root),
                    "--output",
                    str(output_root),
                    "--device",
                    "cpu",
                ]
            )

            with (
                patch.object(
                    paddle_chat_ocr,
                    "create_backend",
                    side_effect=AssertionError("backend must be created in the worker"),
                ) as create_backend,
                patch.object(
                    paddle_chat_ocr.subprocess,
                    "run",
                    return_value=SimpleNamespace(returncode=0),
                ) as run,
            ):
                result = paddle_chat_ocr.batch_command(args)

        self.assertEqual(result, 0)
        create_backend.assert_not_called()
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            command = call.args[0]
            self.assertEqual(command[:3], [
                paddle_chat_ocr.sys.executable,
                str(Path(paddle_chat_ocr.__file__).resolve()),
                "extract",
            ])

    def test_worker_command_preserves_extraction_settings(self) -> None:
        parser = paddle_chat_ocr.build_parser()
        batch_args = parser.parse_args(
            [
                "batch",
                "inputs",
                "--crop",
                "10,20,300,400",
                "--right-fraction",
                "0.25",
                "--start",
                "12.5",
                "--end",
                "30",
                "--fps",
                "2",
                "--scale",
                "1.25",
                "--batch-size",
                "4",
                "--recognition-batch-size",
                "16",
                "--device",
                "cpu",
                "--model-cache",
                "models",
                "--min-confidence",
                "0.5",
                "--change-threshold",
                "0.1",
                "--max-ocr-gap-seconds",
                "2",
                "--match-threshold",
                "0.6",
                "--grace-seconds",
                "2.5",
                "--top-edge-margin",
                "3",
                "--question-grace-seconds",
                "7",
                "--no-observations",
            ]
        )
        video_path = Path("/videos/한글 영상.mkv")
        output_dir = Path("/outputs/한글 영상.mkv.ocr")
        timeline = Path("/timelines/한글 영상.json")

        command = paddle_chat_ocr.build_extract_worker_command(
            video_path,
            output_dir,
            batch_args,
            timeline,
        )
        worker_args = parser.parse_args(command[2:])

        self.assertEqual(worker_args.video, str(video_path))
        self.assertEqual(worker_args.output, str(output_dir))
        self.assertEqual(worker_args.crop_timeline, str(timeline))
        self.assertEqual(
            paddle_chat_ocr.extraction_settings(worker_args),
            paddle_chat_ocr.extraction_settings(batch_args),
        )


class ObservationReconciliationTests(unittest.TestCase):
    def test_saved_rows_can_be_reconciled_without_rerunning_ocr(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as file:
                for timestamp, text, y in [
                    (0.0, "첫 채팅", 100),
                    (0.25, "첫 채팅", 80),
                    (0.25, "둘째 채팅", 120),
                ]:
                    item = row(text, y).to_json()
                    file.write(
                        json.dumps(
                            {"time_seconds": timestamp, "rows": [item]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            events, frame_count = reconcile_observations(path, 0.55, 1.0, 2)

        self.assertEqual(frame_count, 3)
        self.assertEqual([event.text for event in events], ["첫 채팅", "둘째 채팅"])

    def test_clean_output_keeps_raw_uncertain_events_available(self) -> None:
        tracker = TemporalRowTracker(match_threshold=0.55, grace_seconds=1.0)
        tracker.update(0.00, [row("정상 채팅", 100, 0.90), row("0", 140, 0.45)])
        tracker.update(0.25, [row("정상 채팅", 100, 0.92)])
        events = tracker.finish(2.0)

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            write_events(output_dir, events)
            raw = [json.loads(line) for line in (output_dir / "chat.jsonl").read_text().splitlines()]
            clean = [
                json.loads(line)
                for line in (output_dir / "chat.clean.jsonl").read_text().splitlines()
            ]

        self.assertEqual([item["text"] for item in raw], ["정상 채팅", "0"])
        self.assertEqual([item["quality"] for item in raw], ["accepted", "uncertain"])
        self.assertEqual([item["text"] for item in clean], ["정상 채팅"])


if __name__ == "__main__":
    unittest.main()
