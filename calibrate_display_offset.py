#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

from evaluate_ocr import summarize_burst_samples, summarize_bursts


def parse_run(value: str) -> tuple[float, Path]:
    try:
        offset_text, path_text = value.split("=", 1)
        offset = float(offset_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("run must be OFFSET=EVALUATION_JSON") from exc
    path = Path(path_text).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"evaluation JSON does not exist: {path}")
    return offset, path


def sample_identity(sample: dict[str, Any], selection: str) -> tuple[Any, ...]:
    if selection == "burst":
        references = tuple(
            (message["message_time_seconds"], message["ground_truth"])
            for message in sample["ground_truth_messages"]
        )
        return sample["message_time_seconds"], references
    return sample["message_time_seconds"], sample["ground_truth"]


def load_paired_runs(
    run_arguments: list[tuple[float, Path]],
    expected_selection: str,
    scale: float,
) -> tuple[dict[float, dict[str, Any]], dict[float, str]]:
    if len(run_arguments) < 2:
        raise ValueError("At least two paired runs are required")
    runs: dict[float, dict[str, Any]] = {}
    paths: dict[float, str] = {}
    for offset, path in run_arguments:
        if offset in runs:
            raise ValueError(f"Duplicate offset: {offset:g}")
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("selection") != expected_selection:
            raise ValueError(
                f"Expected {expected_selection} run for offset {offset:g}, got {run.get('selection')}"
            )
        recorded_offset = float(run["display_offset_seconds"])
        if recorded_offset != offset:
            raise ValueError(
                f"Offset label {offset:g} does not match recorded offset {recorded_offset:g}"
            )
        if any(str(scale) not in sample.get("results", {}) for sample in run["samples"]):
            raise ValueError(f"Scale {scale:g} is missing from offset {offset:g}")
        runs[offset] = run
        paths[offset] = str(path)

    baseline_offset = next(iter(runs))
    baseline = runs[baseline_offset]
    comparable_fields = ("video", "crop", "engine", "preprocess", "sample_count")
    baseline_identities = [
        sample_identity(sample, expected_selection) for sample in baseline["samples"]
    ]
    for offset, run in runs.items():
        for field in comparable_fields:
            if run.get(field) != baseline.get(field):
                raise ValueError(f"Paired run mismatch at offset {offset:g}: {field}")
        identities = [sample_identity(sample, expected_selection) for sample in run["samples"]]
        if identities != baseline_identities:
            raise ValueError(f"Paired sample identity mismatch at offset {offset:g}")
    return runs, paths


def single_message_metrics(samples: list[dict[str, Any]], scale: float) -> dict[str, Any]:
    key = str(scale)
    characters = sum(len(sample["ground_truth"]) for sample in samples)
    distance = sum(sample["results"][key]["distance"] for sample in samples)
    exact = sum(sample["results"][key]["distance"] == 0 for sample in samples)
    return {
        "samples": len(samples),
        "characters": characters,
        "distance": distance,
        "character_error_rate": distance / characters if characters else 0.0,
        "exact_match_rate": exact / len(samples) if samples else 0.0,
    }


def choose_offsets_by_stratum(
    calibration_runs: dict[float, dict[str, Any]],
    scale: float,
    default_offset: float,
) -> tuple[dict[int, float], dict[int, dict[str, Any]]]:
    if default_offset not in calibration_runs:
        raise ValueError("Default offset must be one of the calibration offsets")
    baseline = calibration_runs[default_offset]
    strata = sorted({int(sample["stratum_index"]) for sample in baseline["samples"]})
    mapping: dict[int, float] = {}
    diagnostics: dict[int, dict[str, Any]] = {}
    for stratum in strata:
        by_offset: dict[float, dict[str, Any]] = {}
        for offset, run in calibration_runs.items():
            samples = [
                sample for sample in run["samples"] if int(sample["stratum_index"]) == stratum
            ]
            by_offset[offset] = single_message_metrics(samples, scale)
        selected = min(
            by_offset,
            key=lambda offset: (
                by_offset[offset]["distance"],
                abs(offset - default_offset),
                offset,
            ),
        )
        mapping[stratum] = selected
        ranked = sorted(by_offset, key=lambda offset: (by_offset[offset]["distance"], offset))
        runner_up = ranked[1] if len(ranked) > 1 else selected
        diagnostics[stratum] = {
            "selected_offset_seconds": selected,
            "distance_margin_vs_runner_up": (
                by_offset[runner_up]["distance"] - by_offset[selected]["distance"]
            ),
            "metrics_by_offset_seconds": {
                str(offset): metrics for offset, metrics in sorted(by_offset.items())
            },
        }
    return mapping, diagnostics


def overlapping_burst_indices(
    calibration_run: dict[str, Any],
    burst_run: dict[str, Any],
) -> list[int]:
    calibration_times = {
        sample["message_time_seconds"] for sample in calibration_run["samples"]
    }
    return [
        index
        for index, sample in enumerate(burst_run["samples"])
        if any(
            message["message_time_seconds"] in calibration_times
            for message in sample["ground_truth_messages"]
        )
    ]


def evaluate_offset_mapping(
    burst_runs: dict[float, dict[str, Any]],
    mapping: dict[int, float],
    excluded_indices: set[int],
    scale: float,
) -> tuple[dict[str, Any], dict[float, dict[str, Any]]]:
    baseline = next(iter(burst_runs.values()))
    selected_samples = []
    selected_counts: dict[float, int] = {offset: 0 for offset in burst_runs}
    for index, baseline_sample in enumerate(baseline["samples"]):
        if index in excluded_indices:
            continue
        stratum = int(baseline_sample["stratum_index"])
        if stratum not in mapping:
            raise ValueError(f"No calibrated offset for evaluation stratum {stratum}")
        offset = mapping[stratum]
        selected_samples.append(copy.deepcopy(burst_runs[offset]["samples"][index]))
        selected_counts[offset] += 1

    mapped_summary = summarize_bursts(selected_samples, scale)
    mapped_summary["selected_frame_counts_by_offset_seconds"] = {
        str(offset): count for offset, count in sorted(selected_counts.items())
    }
    fixed_summaries = {}
    for offset, run in burst_runs.items():
        samples = [
            sample for index, sample in enumerate(run["samples"]) if index not in excluded_indices
        ]
        fixed_summaries[offset] = summarize_bursts(samples, scale)
    return mapped_summary, fixed_summaries


def make_stratified_folds(
    samples: list[dict[str, Any]],
    fold_count: int,
    seed: int,
) -> list[int]:
    if fold_count < 2:
        raise ValueError("Cross-validation requires at least two folds")
    indices_by_stratum: dict[int, list[int]] = {}
    for index, sample in enumerate(samples):
        indices_by_stratum.setdefault(int(sample["stratum_index"]), []).append(index)
    assignments = [-1] * len(samples)
    rng = random.Random(seed)
    for stratum, indices in sorted(indices_by_stratum.items()):
        if len(indices) < fold_count:
            raise ValueError(
                f"Stratum {stratum} has {len(indices)} samples, fewer than {fold_count} folds"
            )
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            assignments[index] = position % fold_count
    return assignments


def choose_burst_offsets_by_stratum(
    burst_runs: dict[float, dict[str, Any]],
    training_indices: list[int],
    scale: float,
    default_offset: float,
) -> tuple[dict[int, float], dict[int, dict[str, Any]]]:
    baseline = burst_runs[default_offset]
    strata = sorted(
        {int(baseline["samples"][index]["stratum_index"]) for index in training_indices}
    )
    mapping: dict[int, float] = {}
    diagnostics: dict[int, dict[str, Any]] = {}
    for stratum in strata:
        stratum_indices = [
            index
            for index in training_indices
            if int(baseline["samples"][index]["stratum_index"]) == stratum
        ]
        by_offset = {
            offset: summarize_burst_samples(
                [run["samples"][index] for index in stratum_indices], scale
            )
            for offset, run in burst_runs.items()
        }
        selected = min(
            by_offset,
            key=lambda offset: (
                by_offset[offset]["distance"],
                abs(offset - default_offset),
                offset,
            ),
        )
        mapping[stratum] = selected
        ranked = sorted(by_offset, key=lambda offset: (by_offset[offset]["distance"], offset))
        runner_up = ranked[1] if len(ranked) > 1 else selected
        diagnostics[stratum] = {
            "training_windows": len(stratum_indices),
            "selected_offset_seconds": selected,
            "distance_margin_vs_runner_up": (
                by_offset[runner_up]["distance"] - by_offset[selected]["distance"]
            ),
            "distance_by_offset_seconds": {
                str(offset): summary["distance"] for offset, summary in sorted(by_offset.items())
            },
        }
    return mapping, diagnostics


def cross_validate_burst_offsets(
    burst_runs: dict[float, dict[str, Any]],
    scale: float,
    default_offset: float,
    fold_count: int,
    seed: int,
) -> dict[str, Any]:
    baseline = burst_runs[default_offset]
    fold_assignments = make_stratified_folds(baseline["samples"], fold_count, seed)
    selected_by_index: dict[int, dict[str, Any]] = {}
    selected_counts = {offset: 0 for offset in burst_runs}
    global_selected_by_index: dict[int, dict[str, Any]] = {}
    global_selected_counts = {offset: 0 for offset in burst_runs}
    folds = []
    for fold in range(fold_count):
        evaluation_indices = [
            index for index, assignment in enumerate(fold_assignments) if assignment == fold
        ]
        training_indices = [
            index for index, assignment in enumerate(fold_assignments) if assignment != fold
        ]
        mapping, diagnostics = choose_burst_offsets_by_stratum(
            burst_runs, training_indices, scale, default_offset
        )
        global_training_metrics = {
            offset: summarize_burst_samples(
                [run["samples"][index] for index in training_indices], scale
            )
            for offset, run in burst_runs.items()
        }
        global_offset = min(
            global_training_metrics,
            key=lambda offset: (
                global_training_metrics[offset]["distance"],
                abs(offset - default_offset),
                offset,
            ),
        )
        for index in evaluation_indices:
            stratum = int(baseline["samples"][index]["stratum_index"])
            offset = mapping[stratum]
            selected_by_index[index] = copy.deepcopy(burst_runs[offset]["samples"][index])
            selected_counts[offset] += 1
            global_selected_by_index[index] = copy.deepcopy(
                burst_runs[global_offset]["samples"][index]
            )
            global_selected_counts[global_offset] += 1
        folds.append(
            {
                "fold": fold,
                "training_windows": len(training_indices),
                "evaluation_windows": len(evaluation_indices),
                "offset_by_stratum": {str(k): v for k, v in sorted(mapping.items())},
                "global_offset_seconds": global_offset,
                "global_training_distance_by_offset_seconds": {
                    str(offset): summary["distance"]
                    for offset, summary in sorted(global_training_metrics.items())
                },
                "calibration_diagnostics": {
                    str(k): v for k, v in sorted(diagnostics.items())
                },
            }
        )
    if len(selected_by_index) != len(baseline["samples"]):
        raise RuntimeError("Cross-validation did not evaluate every burst window exactly once")
    selected_samples = [selected_by_index[index] for index in range(len(selected_by_index))]
    summary = summarize_bursts(selected_samples, scale)
    summary["selected_frame_counts_by_offset_seconds"] = {
        str(offset): count for offset, count in sorted(selected_counts.items())
    }
    global_selected_samples = [
        global_selected_by_index[index] for index in range(len(global_selected_by_index))
    ]
    global_summary = summarize_bursts(global_selected_samples, scale)
    global_summary["selected_frame_counts_by_offset_seconds"] = {
        str(offset): count for offset, count in sorted(global_selected_counts.items())
    }
    return {
        "fold_count": fold_count,
        "random_seed": seed,
        "split": "stratified by time stratum; every window evaluated once out of fold",
        "summary": summary,
        "global_offset_summary": global_summary,
        "fold_assignments": fold_assignments,
        "folds": folds,
    }


def summarize_cross_validation_repeats(
    burst_runs: dict[float, dict[str, Any]],
    scale: float,
    default_offset: float,
    fold_count: int,
    first_seed: int,
    repeat_count: int,
) -> dict[str, Any]:
    if repeat_count < 1:
        raise ValueError("Cross-validation repeats must be positive")
    comparisons = []
    for seed in range(first_seed, first_seed + repeat_count):
        result = cross_validate_burst_offsets(
            burst_runs, scale, default_offset, fold_count, seed
        )
        stratum = result["summary"]
        global_offset = result["global_offset_summary"]
        comparisons.append(
            {
                "seed": seed,
                "distance_delta": stratum["distance"] - global_offset["distance"],
                "one_minus_cer_delta": (
                    stratum["one_minus_character_error_rate"]
                    - global_offset["one_minus_character_error_rate"]
                ),
                "exact_match_rate_delta": (
                    stratum["exact_match_rate"] - global_offset["exact_match_rate"]
                ),
                "target_message_recall_delta": (
                    stratum["target_message_recall"] - global_offset["target_message_recall"]
                ),
            }
        )
    distance_deltas = [comparison["distance_delta"] for comparison in comparisons]

    def mean(key: str) -> float:
        return sum(comparison[key] for comparison in comparisons) / len(comparisons)

    return {
        "repeat_count": repeat_count,
        "seed_range": [first_seed, first_seed + repeat_count - 1],
        "stratum_minus_global": {
            "mean_distance_delta": mean("distance_delta"),
            "minimum_distance_delta": min(distance_deltas),
            "maximum_distance_delta": max(distance_deltas),
            "distance_improved_repeats": sum(delta < 0 for delta in distance_deltas),
            "distance_tied_repeats": sum(delta == 0 for delta in distance_deltas),
            "distance_worsened_repeats": sum(delta > 0 for delta in distance_deltas),
            "mean_one_minus_cer_delta_percentage_points": 100
            * mean("one_minus_cer_delta"),
            "mean_exact_match_rate_delta_percentage_points": 100
            * mean("exact_match_rate_delta"),
            "mean_target_message_recall_delta_percentage_points": 100
            * mean("target_message_recall_delta"),
        },
        "comparisons": comparisons,
    }


def create_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit stratum-level display offsets on isolated messages and evaluate burst OCR."
    )
    parser.add_argument(
        "--calibration",
        action="append",
        type=parse_run,
        required=True,
        metavar="OFFSET=JSON",
    )
    parser.add_argument(
        "--evaluation",
        action="append",
        type=parse_run,
        required=True,
        metavar="OFFSET=JSON",
    )
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--default-offset", type=float, default=5.0)
    parser.add_argument("--cross-validation-folds", type=int, default=5)
    parser.add_argument("--cross-validation-repeats", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    return parser


def main() -> int:
    args = create_argument_parser().parse_args()
    calibration_runs, calibration_paths = load_paired_runs(
        args.calibration, "stratified-random", args.scale
    )
    burst_runs, evaluation_paths = load_paired_runs(args.evaluation, "burst", args.scale)
    if set(calibration_runs) != set(burst_runs):
        raise ValueError("Calibration and evaluation offsets must match")

    mapping, strata = choose_offsets_by_stratum(
        calibration_runs, args.scale, args.default_offset
    )
    overlap_indices = overlapping_burst_indices(
        calibration_runs[args.default_offset], burst_runs[args.default_offset]
    )
    mapped_summary, fixed_summaries = evaluate_offset_mapping(
        burst_runs, mapping, set(overlap_indices), args.scale
    )
    cross_validation = cross_validate_burst_offsets(
        burst_runs,
        args.scale,
        args.default_offset,
        args.cross_validation_folds,
        args.random_seed,
    )
    cross_validation_robustness = summarize_cross_validation_repeats(
        burst_runs,
        args.scale,
        args.default_offset,
        args.cross_validation_folds,
        args.random_seed,
        args.cross_validation_repeats,
    )
    result = {
        "methodology": {
            "calibration_population": "300 stratified-random isolated messages",
            "calibration_objective": "minimum micro character edit distance within each stratum",
            "tie_break": f"prefer the offset closest to default {args.default_offset:g} seconds",
            "evaluation_population": "non-overlapping burst windows without calibration target messages",
            "leakage_control": "exclude any burst window containing a calibration target timestamp",
            "caveat": (
                "Calibration and evaluation use the same recording; this tests within-video "
                "time alignment, not generalization to other recordings."
            ),
        },
        "scale": args.scale,
        "default_offset_seconds": args.default_offset,
        "calibration_inputs": {str(k): v for k, v in sorted(calibration_paths.items())},
        "evaluation_inputs": {str(k): v for k, v in sorted(evaluation_paths.items())},
        "calibration_global_metrics_by_offset_seconds": {
            str(offset): single_message_metrics(run["samples"], args.scale)
            for offset, run in sorted(calibration_runs.items())
        },
        "offset_by_stratum": {str(k): v for k, v in sorted(mapping.items())},
        "calibration_strata": {str(k): v for k, v in sorted(strata.items())},
        "evaluation_overlap": {
            "excluded_burst_windows": len(overlap_indices),
            "included_burst_windows": len(next(iter(burst_runs.values()))["samples"])
            - len(overlap_indices),
            "excluded_sample_indices": overlap_indices,
        },
        "mapped_offset_summary": mapped_summary,
        "fixed_offset_summaries": {
            str(offset): summary for offset, summary in sorted(fixed_summaries.items())
        },
        "burst_cross_validation": cross_validation,
        "burst_cross_validation_robustness": cross_validation_robustness,
        "fixed_offset_summaries_all_burst_windows": {
            str(offset): summarize_bursts(run["samples"], args.scale)
            for offset, run in sorted(burst_runs.items())
        },
    }
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")
    print(f"Offset map: {result['offset_by_stratum']}")
    print(
        f"Mapped holdout: 1-CER={mapped_summary['one_minus_character_error_rate']:.1%}, "
        f"target_recall={mapped_summary['target_message_recall']:.1%}, "
        f"windows={mapped_summary['samples']}"
    )
    cross_validated = cross_validation["summary"]
    global_cross_validated = cross_validation["global_offset_summary"]
    print(
        f"Burst {args.cross_validation_folds}-fold OOF: "
        f"1-CER={cross_validated['one_minus_character_error_rate']:.1%}, "
        f"target_recall={cross_validated['target_message_recall']:.1%}, "
        f"windows={cross_validated['samples']}"
    )
    print(
        f"Burst {args.cross_validation_folds}-fold global OOF: "
        f"1-CER={global_cross_validated['one_minus_character_error_rate']:.1%}, "
        f"target_recall={global_cross_validated['target_message_recall']:.1%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
