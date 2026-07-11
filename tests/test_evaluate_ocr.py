import unittest

import cv2
import numpy as np

from evaluate_ocr import (
    align_messages,
    best_match,
    classify_ocr_rows,
    classify_screen,
    create_argument_parser,
    select_burst_samples,
    select_burst_samples_with_metadata,
    summarize,
    summarize_bursts,
)


class ScreenClassifierTests(unittest.TestCase):
    def test_low_ocr_row_count_is_recorded_without_claiming_loading(self) -> None:
        classification = classify_ocr_rows(["×"])

        self.assertEqual(classification["screen_type"], "normal")
        self.assertEqual(classification["row_count"], 1)
        self.assertEqual(classification["debug_markers"], [])

    def test_multiple_minecraft_hud_markers_are_classified_as_debug_overlay(self) -> None:
        rows = [
            "Minecraft 26.1.2 OptiFine",
            "Integrated server @ 2.3/50.0 ms",
            "Block: 1305 43 697",
            "Facing: north (Towards negative Z)",
        ]

        classification = classify_ocr_rows(rows)

        self.assertEqual(classification["screen_type"], "debug_overlay")
        self.assertEqual(
            classification["debug_markers"],
            ["minecraft", "optifine", "integrated_server", "block_coordinates", "facing"],
        )

    def test_chat_about_minecraft_mods_is_not_a_debug_overlay(self) -> None:
        rows = ["Minecraft 재밌다", "OptiFine 설정 바꿨어요"]

        classification = classify_ocr_rows(rows)

        self.assertEqual(classification["screen_type"], "normal")

    def test_low_edge_saturated_frame_is_classified_as_loading_even_with_ocr_noise(self) -> None:
        hsv = np.zeros((40, 40, 3), dtype=np.uint8)
        hsv[:, :, 0] = 120
        hsv[:, :, 1] = 173
        hsv[:, :, 2] = 30
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        classification = classify_screen(image, ["별", "빛", "OCR", "잡음"])

        self.assertEqual(classification["screen_type"], "loading_or_waiting")
        self.assertLess(classification["edge_ratio"], 0.01)
        self.assertGreater(classification["mean_saturation"], 150)

    def test_standard_summary_reports_visible_and_normal_screen_metrics(self) -> None:
        normal = best_match("cat", ["cat"])
        normal["classification"] = {"screen_type": "normal"}
        loading = best_match("dog", [])
        loading["classification"] = {"screen_type": "loading_or_waiting"}
        samples = [
            {"ground_truth": "cat", "results": {"1.5": normal}},
            {"ground_truth": "dog", "results": {"1.5": loading}},
        ]

        summary = summarize(samples, 1.5)

        slices = summary["diagnostic_slices"]
        self.assertEqual(summary["screen_type_counts"], {"normal": 1, "loading_or_waiting": 1})
        self.assertEqual(summary["scope"], "raw_all_selected_samples")
        self.assertEqual(slices["excluding_loading_or_waiting_heuristic"]["samples"], 1)
        self.assertEqual(slices["excluding_loading_or_waiting_heuristic"]["character_accuracy"], 1.0)
        self.assertEqual(
            slices["excluding_loading_and_debug_heuristics"],
            slices["excluding_loading_or_waiting_heuristic"],
        )


class BurstSelectionTests(unittest.TestCase):
    def test_selects_non_overlapping_trailing_windows_with_four_events(self) -> None:
        messages = [
            {"playerMessageTime": seconds * 1000, "content": f"메시지{seconds}"}
            for seconds in [0, 1, 2, 3, 4, 9, 10, 11, 12]
        ]

        samples = select_burst_samples(
            messages,
            duration_seconds=20,
            display_offset_seconds=5,
            window_seconds=5,
            min_messages=4,
            max_messages=5,
            stratum_seconds=10,
        )

        self.assertEqual([sample["message_time_seconds"] for sample in samples], [3, 12])
        self.assertEqual(
            [message["ground_truth"] for message in samples[0]["ground_truth_messages"]],
            ["메시지0", "메시지1", "메시지2", "메시지3"],
        )
        self.assertEqual(samples[0]["raw_event_count"], 4)
        self.assertEqual(samples[1]["stratum_index"], 1)

    def test_windows_exactly_five_seconds_apart_do_not_share_boundary_message(self) -> None:
        messages = [
            {"playerMessageTime": seconds * 1000, "content": f"메시지{seconds}"}
            for seconds in [0, 1, 2, 3, 6, 7, 8]
        ]

        samples = select_burst_samples(
            messages,
            duration_seconds=20,
            display_offset_seconds=5,
            window_seconds=5,
            min_messages=4,
            max_messages=5,
            stratum_seconds=10,
        )

        self.assertEqual([sample["message_time_seconds"] for sample in samples], [3])

    def test_millisecond_boundary_is_compared_without_float_rounding(self) -> None:
        messages = [
            {"playerMessageTime": milliseconds, "content": str(milliseconds)}
            for milliseconds in [3008, 4008, 5008, 8008]
        ]

        samples = select_burst_samples(
            messages,
            duration_seconds=20,
            display_offset_seconds=5,
            window_seconds=5,
            min_messages=4,
            max_messages=5,
            stratum_seconds=10,
        )

        self.assertEqual(samples, [])

    def test_same_timestamp_events_are_all_included_before_selecting_an_anchor(self) -> None:
        messages = [
            {"playerMessageTime": milliseconds, "content": f"메시지{index}"}
            for index, milliseconds in enumerate([0, 1000, 2000, 3000, 3000])
        ]

        samples = select_burst_samples(
            messages,
            duration_seconds=20,
            display_offset_seconds=5,
            window_seconds=5,
            min_messages=4,
            max_messages=5,
            stratum_seconds=10,
        )

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["message_time_seconds"], 3.0)
        self.assertEqual(samples[0]["raw_event_count"], 5)
        self.assertEqual(samples[0]["scored_reference_count"], 5)

    def test_anchor_is_excluded_when_display_offset_would_seek_before_video_start(self) -> None:
        messages = [
            {"playerMessageTime": seconds * 1000, "content": str(seconds)}
            for seconds in [0, 1, 2, 3]
        ]

        samples = select_burst_samples(
            messages,
            duration_seconds=20,
            display_offset_seconds=-5,
            window_seconds=5,
            min_messages=4,
            max_messages=5,
            stratum_seconds=10,
        )

        self.assertEqual(samples, [])

    def test_records_non_text_and_truncated_messages_outside_scored_references(self) -> None:
        messages = [
            {"playerMessageTime": index * 500, "content": "{:emote:}" if index == 0 else f"메시지{index}"}
            for index in range(7)
        ]

        sample = select_burst_samples(
            messages,
            duration_seconds=20,
            display_offset_seconds=5,
            window_seconds=5,
            min_messages=7,
            max_messages=5,
            stratum_seconds=10,
        )[0]

        self.assertEqual(sample["raw_event_count"], 7)
        self.assertEqual(sample["non_text_event_count"], 1)
        self.assertEqual(sample["normalized_text_event_count"], 6)
        self.assertEqual(sample["truncated_text_event_count"], 1)
        self.assertEqual(sample["scored_reference_count"], 5)

    def test_cli_exposes_burst_selection_defaults(self) -> None:
        args = create_argument_parser().parse_args(["video.ts", "t_*.json.gz", "--selection", "burst"])

        self.assertEqual(args.burst_window_seconds, 5.0)
        self.assertEqual(args.burst_min_messages, 4)
        self.assertEqual(args.burst_max_messages, 5)

    def test_selection_metadata_distinguishes_qualifying_anchors_from_selected_windows(self) -> None:
        messages = [
            {"playerMessageTime": seconds * 1000, "content": f"메시지{seconds}"}
            for seconds in [0, 1, 2, 3, 4, 9, 10, 11, 12]
        ]

        samples, metadata = select_burst_samples_with_metadata(
            messages,
            duration_seconds=20,
            display_offset_seconds=5,
            window_seconds=5,
            min_messages=4,
            max_messages=5,
            stratum_seconds=10,
        )

        self.assertEqual(len(samples), 2)
        self.assertEqual(metadata["qualifying_anchor_count"], 3)
        self.assertEqual(metadata["selected_window_count"], 2)
        self.assertEqual(metadata["window_bounds"], "(anchor-window, anchor]")


class BurstAlignmentTests(unittest.TestCase):
    def test_one_message_can_match_two_adjacent_ocr_rows(self) -> None:
        ground_truth_messages = [
            {"message_time_seconds": 1.0, "ground_truth": "안녕하세요"},
            {"message_time_seconds": 2.0, "ground_truth": "반갑습니다"},
        ]

        result = align_messages(ground_truth_messages, ["안녕", "하세요", "반갑습니다"])

        self.assertEqual(result["distance"], 0)
        self.assertEqual(
            [alignment["row_indices"] for alignment in result["alignments"]],
            [[0, 1], [2]],
        )
        self.assertEqual(
            result["message_counts"],
            {
                "references": 2,
                "predicted_spans": 2,
                "accepted_matches": 2,
                "unmatched_or_rejected_predictions": 0,
                "missed_or_rejected_references": 0,
            },
        )

    def test_alignment_maximizes_accepted_message_matches_before_character_cost(self) -> None:
        ground_truth_messages = [
            {"message_time_seconds": 1.0, "ground_truth": "a"},
            {"message_time_seconds": 2.0, "ground_truth": "b"},
        ]

        result = align_messages(ground_truth_messages, ["b", "ab"])

        self.assertEqual(result["message_counts"]["accepted_matches"], 1)
        self.assertEqual(result["alignments"][1]["text"], "b")
        self.assertTrue(result["alignments"][1]["accepted"])

    def test_unmatched_ocr_row_reduces_precision_without_inflating_target_cer(self) -> None:
        ground_truth_messages = [
            {"message_time_seconds": 1.0, "ground_truth": "cat"},
            {"message_time_seconds": 2.0, "ground_truth": "dog"},
        ]

        result = align_messages(ground_truth_messages, ["cat", "광고", "dog"])

        self.assertEqual(result["distance"], 0)
        self.assertEqual(result["alignment_cost"], 2)
        self.assertEqual(result["insertions"], [{"row_index": 1, "text": "광고", "cost": 2}])
        self.assertEqual(result["target_message_recall"], 1.0)
        self.assertAlmostEqual(result["reference_window_alignment_precision"], 2 / 3)

    def test_unrelated_long_ocr_row_is_not_charged_to_a_short_missed_reference(self) -> None:
        result = align_messages(
            [{"message_time_seconds": 1.0, "ground_truth": "헐"}],
            ["무관한긴문자열"],
        )

        self.assertEqual(result["distance"], 1)
        self.assertEqual(result["cer"], 1.0)
        self.assertEqual(result["alignments"][0]["operation"], "delete")
        self.assertEqual(result["insertions"][0]["text"], "무관한긴문자열")

    def test_rejected_two_row_candidate_does_not_collapse_two_predictions(self) -> None:
        ground_truth_messages = [
            {"message_time_seconds": 1.0, "ground_truth": "ok"},
            {"message_time_seconds": 2.0, "ground_truth": "zzzzzz"},
        ]

        result = align_messages(ground_truth_messages, ["ok", "abc", "def"])

        self.assertEqual(result["message_counts"]["predicted_spans"], 3)
        self.assertEqual(result["message_counts"]["accepted_matches"], 1)
        self.assertEqual(result["message_counts"]["unmatched_or_rejected_predictions"], 2)
        self.assertAlmostEqual(result["reference_window_alignment_precision"], 1 / 3)

    def test_summary_micro_aggregates_character_and_message_errors(self) -> None:
        first = align_messages(
            [
                {"message_time_seconds": 1.0, "ground_truth": "cat"},
                {"message_time_seconds": 2.0, "ground_truth": "dog"},
            ],
            ["cat", "광고", "dog"],
        )
        first["classification"] = {"screen_type": "normal"}
        second = align_messages(
            [{"message_time_seconds": 3.0, "ground_truth": "bird"}],
            [],
        )
        second["classification"] = {"screen_type": "loading_or_waiting"}
        samples = [{"results": {"1.5": first}}, {"results": {"1.5": second}}]

        summary = summarize_bursts(samples, 1.5)

        self.assertEqual(summary["samples"], 2)
        self.assertEqual(summary["messages"], 3)
        self.assertEqual(summary["characters"], 10)
        self.assertEqual(summary["distance"], 4)
        self.assertEqual(summary["accepted_message_matches"], 2)
        self.assertEqual(summary["unmatched_or_rejected_predictions"], 1)
        self.assertEqual(summary["missed_or_rejected_references"], 1)
        self.assertAlmostEqual(summary["target_message_recall"], 2 / 3)
        self.assertAlmostEqual(summary["reference_window_alignment_precision"], 2 / 3)
        self.assertEqual(summary["screen_type_counts"], {"normal": 1, "loading_or_waiting": 1})
        self.assertEqual(summary["scope"], "raw_all_selected_samples")
        slices = summary["diagnostic_slices"]
        self.assertEqual(slices["excluding_loading_or_waiting_heuristic"]["samples"], 1)
        self.assertEqual(slices["excluding_loading_or_waiting_heuristic"]["messages"], 2)
        self.assertEqual(
            slices["excluding_loading_and_debug_heuristics"],
            slices["excluding_loading_or_waiting_heuristic"],
        )

    def test_summary_reports_the_threshold_used_by_alignment(self) -> None:
        result = align_messages(
            [{"message_time_seconds": 1.0, "ground_truth": "abc"}],
            ["axc"],
            message_match_cer_threshold=0.5,
        )
        result["classification"] = {"screen_type": "normal"}

        summary = summarize_bursts([{"results": {"1.5": result}}], 1.5)

        self.assertEqual(summary["message_match_cer_threshold"], 0.5)
        self.assertEqual(summary["accepted_message_matches"], 1)


if __name__ == "__main__":
    unittest.main()
