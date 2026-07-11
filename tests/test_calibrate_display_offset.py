import unittest

from calibrate_display_offset import (
    choose_offsets_by_stratum,
    cross_validate_burst_offsets,
    evaluate_offset_mapping,
    make_stratified_folds,
    overlapping_burst_indices,
    summarize_cross_validation_repeats,
)
from evaluate_ocr import align_messages, best_match


def calibration_sample(time: float, truth: str, stratum: int, distance: int) -> dict:
    match = best_match(truth, [truth])
    match["distance"] = distance
    match["cer"] = distance / len(truth)
    return {
        "message_time_seconds": time,
        "ground_truth": truth,
        "stratum_index": stratum,
        "results": {"1.5": match},
    }


def burst_sample(time: float, truth: str, stratum: int, recognized: str) -> dict:
    references = [{"message_time_seconds": time, "ground_truth": truth}]
    match = align_messages(references, [recognized])
    match["classification"] = {"screen_type": "normal"}
    return {
        "message_time_seconds": time,
        "ground_truth_messages": references,
        "stratum_index": stratum,
        "results": {"1.5": match},
    }


class DisplayOffsetCalibrationTests(unittest.TestCase):
    def test_selects_lowest_distance_per_stratum_and_prefers_default_on_tie(self) -> None:
        runs = {
            4.0: {
                "samples": [
                    calibration_sample(1, "abcd", 0, 0),
                    calibration_sample(11, "abcd", 1, 1),
                ]
            },
            5.0: {
                "samples": [
                    calibration_sample(1, "abcd", 0, 2),
                    calibration_sample(11, "abcd", 1, 1),
                ]
            },
        }

        mapping, diagnostics = choose_offsets_by_stratum(runs, 1.5, default_offset=5.0)

        self.assertEqual(mapping, {0: 4.0, 1: 5.0})
        self.assertEqual(diagnostics[0]["distance_margin_vs_runner_up"], 2)
        self.assertEqual(diagnostics[1]["distance_margin_vs_runner_up"], 0)

    def test_overlap_uses_any_scored_burst_reference_timestamp(self) -> None:
        calibration_run = {
            "samples": [calibration_sample(2, "b", 0, 0)]
        }
        burst_run = {
            "samples": [
                {
                    "message_time_seconds": 3,
                    "ground_truth_messages": [
                        {"message_time_seconds": 1, "ground_truth": "a"},
                        {"message_time_seconds": 2, "ground_truth": "b"},
                    ],
                },
                {
                    "message_time_seconds": 8,
                    "ground_truth_messages": [
                        {"message_time_seconds": 7, "ground_truth": "c"}
                    ],
                },
            ]
        }

        self.assertEqual(overlapping_burst_indices(calibration_run, burst_run), [0])

    def test_evaluation_applies_mapping_and_excludes_overlap(self) -> None:
        burst_runs = {
            4.0: {
                "samples": [
                    burst_sample(1, "cat", 0, "cat"),
                    burst_sample(11, "dog", 1, "bad"),
                    burst_sample(12, "owl", 1, "owl"),
                ]
            },
            5.0: {
                "samples": [
                    burst_sample(1, "cat", 0, "bad"),
                    burst_sample(11, "dog", 1, "dog"),
                    burst_sample(12, "owl", 1, "bad"),
                ]
            },
        }

        mapped, fixed = evaluate_offset_mapping(
            burst_runs,
            mapping={0: 4.0, 1: 5.0},
            excluded_indices={2},
            scale=1.5,
        )

        self.assertEqual(mapped["samples"], 2)
        self.assertEqual(mapped["distance"], 0)
        self.assertEqual(mapped["selected_frame_counts_by_offset_seconds"], {"4.0": 1, "5.0": 1})
        self.assertEqual(fixed[4.0]["samples"], 2)
        self.assertEqual(fixed[5.0]["samples"], 2)

    def test_stratified_folds_are_balanced_within_each_stratum(self) -> None:
        samples = [
            {"stratum_index": stratum}
            for stratum in [0] * 7 + [1] * 8
        ]

        assignments = make_stratified_folds(samples, fold_count=3, seed=42)

        for stratum in [0, 1]:
            counts = [
                sum(
                    assignment == fold and sample["stratum_index"] == stratum
                    for sample, assignment in zip(samples, assignments)
                )
                for fold in range(3)
            ]
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_cross_validation_evaluates_every_window_once(self) -> None:
        burst_runs = {4.0: {"samples": []}, 5.0: {"samples": []}}
        for index in range(12):
            stratum = index // 6
            truth = f"메시지{index}"
            burst_runs[4.0]["samples"].append(
                burst_sample(index, truth, stratum, truth if index % 2 == 0 else "오류")
            )
            burst_runs[5.0]["samples"].append(
                burst_sample(index, truth, stratum, truth if index % 2 == 1 else "오류")
            )

        result = cross_validate_burst_offsets(
            burst_runs,
            scale=1.5,
            default_offset=5.0,
            fold_count=3,
            seed=42,
        )

        self.assertEqual(result["summary"]["samples"], 12)
        self.assertEqual(result["global_offset_summary"]["samples"], 12)
        self.assertEqual(sorted(result["fold_assignments"]), [0] * 4 + [1] * 4 + [2] * 4)
        self.assertEqual(sum(fold["evaluation_windows"] for fold in result["folds"]), 12)

        robustness = summarize_cross_validation_repeats(
            burst_runs,
            scale=1.5,
            default_offset=5.0,
            fold_count=3,
            first_seed=10,
            repeat_count=2,
        )
        self.assertEqual(robustness["repeat_count"], 2)
        self.assertEqual(robustness["seed_range"], [10, 11])
        self.assertEqual(len(robustness["comparisons"]), 2)


if __name__ == "__main__":
    unittest.main()
