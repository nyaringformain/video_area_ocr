#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from adaptive_sampler_experiment import FrameScore, select_event_frames
from evaluate_ocr import best_match, load_messages, normalize_text
from paddle_chat_ocr import iter_observations


def load_scores(path: Path) -> list[FrameScore]:
    scores = []
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line in file:
            payload = json.loads(line)
            scores.append(FrameScore(**payload))
    return scores


def references_for_window(
    messages: list[dict[str, Any]],
    start_seconds: float,
    duration_seconds: float,
    display_offset_seconds: float,
) -> list[dict[str, Any]]:
    end_seconds = start_seconds + duration_seconds
    references = []
    for message in messages:
        timestamp = int(message.get("playerMessageTime", 0)) / 1000 + display_offset_seconds
        ground_truth = normalize_text(str(message.get("content") or ""))
        if ground_truth and start_seconds <= timestamp < end_seconds:
            references.append(
                {
                    "timestamp": timestamp,
                    "ground_truth": ground_truth,
                }
            )
    return references


def score_strategy(
    selected_timestamps: list[float],
    observations: list[tuple[float, list[Any]]],
    references: list[dict[str, Any]],
    before_seconds: float,
    after_seconds: float,
) -> dict[str, Any]:
    selected_keys = {round(timestamp, 3) for timestamp in selected_timestamps}
    selected_observations = [
        (
            timestamp,
            [normalize_text(row.text) for row in rows if normalize_text(row.text)],
        )
        for timestamp, rows in observations
        if round(timestamp, 3) in selected_keys
    ]
    details = []
    for reference in references:
        candidates = [
            (timestamp, rows)
            for timestamp, rows in selected_observations
            if reference["timestamp"] - before_seconds
            <= timestamp
            <= reference["timestamp"] + after_seconds
        ]
        matches = [
            {
                "timestamp": timestamp,
                **best_match(reference["ground_truth"], rows),
            }
            for timestamp, rows in candidates
        ]
        best = (
            min(matches, key=lambda item: (item["cer"], item["distance"], item["timestamp"]))
            if matches
            else {
                "timestamp": None,
                "text": "",
                "distance": len(reference["ground_truth"]),
                "cer": 1.0,
                "rows": [],
            }
        )
        details.append(
            {
                **reference,
                "best": best,
                "accepted": best["cer"] <= 0.30,
            }
        )
    accepted = sum(detail["accepted"] for detail in details)
    return {
        "selected_frames": len(selected_observations),
        "reference_count": len(references),
        "accepted_references": accepted,
        "target_message_recall": accepted / len(references) if references else None,
        "details": details,
    }


def aggregate(
    windows: dict[str, dict[str, dict[str, Any]]],
    strategy: str,
    oracle_strategy: str,
) -> dict[str, Any]:
    rows = [window[strategy] for window in windows.values()]
    oracle_rows = [window[oracle_strategy] for window in windows.values()]
    references = sum(row["reference_count"] for row in rows)
    accepted = sum(row["accepted_references"] for row in rows)
    oracle_accepted = sum(row["accepted_references"] for row in oracle_rows)
    return {
        "selected_frames": sum(row["selected_frames"] for row in rows),
        "reference_count": references,
        "accepted_references": accepted,
        "target_message_recall": accepted / references if references else None,
        "oracle_accepted_references": oracle_accepted,
        "retained_oracle_recall": accepted / oracle_accepted if oracle_accepted else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare event and fixed-rate samplers using saved 12fps OCR observations."
    )
    parser.add_argument("--sampler-root", type=Path, required=True)
    parser.add_argument("--observation-root", type=Path, required=True)
    parser.add_argument("--chat-json", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--before-seconds", type=float, default=0.25)
    parser.add_argument("--after-seconds", type=float, default=0.75)
    args = parser.parse_args()

    sampler_summary = json.loads(
        (args.sampler_root / "summary.json").read_text(encoding="utf-8")
    )
    settings = sampler_summary["settings"]
    probe_fps = float(settings["probe_fps"])
    fixed_stride = round(probe_fps / 4.0)
    if fixed_stride <= 0 or abs(probe_fps / fixed_stride - 4.0) > 1e-6:
        parser.error("probe fps must be an integer multiple of 4fps")

    messages = load_messages(args.chat_json)
    window_results: dict[str, dict[str, dict[str, Any]]] = {}
    for label, window in sampler_summary["windows"].items():
        observations_path = args.observation_root / label / "observations.jsonl.gz"
        observations = list(iter_observations(observations_path))
        scores = load_scores(args.sampler_root / f"{label}.scores.jsonl.gz")
        references = references_for_window(
            messages,
            float(window["start_seconds"]),
            float(window["duration_seconds"]),
            float(settings["display_offset_seconds"]),
        )
        strategies: dict[str, list[float]] = {
            "fixed_12fps": [timestamp for timestamp, _rows in observations],
            "fixed_4fps": [
                timestamp
                for index, (timestamp, _rows) in enumerate(observations)
                if index % fixed_stride == 0
            ],
        }
        for feature, threshold_rows in sampler_summary["features"].items():
            for threshold_row in threshold_rows:
                quantile = float(threshold_row["quantile"])
                selected = select_event_frames(
                    scores,
                    feature,
                    float(threshold_row["threshold"]),
                    float(settings["confirm_delay_seconds"]),
                    float(settings["cooldown_seconds"]),
                    float(settings["heartbeat_seconds"]),
                )
                strategy = f"event_{feature}_q{quantile:g}"
                strategies[strategy] = [selection.timestamp for selection in selected]

        window_results[label] = {
            strategy: score_strategy(
                timestamps,
                observations,
                references,
                args.before_seconds,
                args.after_seconds,
            )
            for strategy, timestamps in strategies.items()
        }

    strategy_names = list(next(iter(window_results.values())))
    result = {
        "schema_version": 1,
        "settings": {
            "sampler_root": str(args.sampler_root.resolve()),
            "observation_root": str(args.observation_root.resolve()),
            "message_window_seconds": {
                "before": args.before_seconds,
                "after": args.after_seconds,
            },
            "message_match_cer_threshold": 0.30,
        },
        "windows": window_results,
        "aggregate": {
            strategy: aggregate(window_results, strategy, "fixed_12fps")
            for strategy in strategy_names
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
