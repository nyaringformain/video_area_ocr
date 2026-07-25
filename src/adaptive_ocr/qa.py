from __future__ import annotations

import itertools
import json
import math
from importlib.resources import files
from pathlib import Path
from typing import Any

from adaptive_ocr.models import (
    CANDIDATE_SOURCES,
    CLASSIFICATIONS,
    STRESSORS,
    ValidationError,
    validate_candidate,
    validate_label_revision,
)
from adaptive_ocr.splits import validate_video_splits
from adaptive_ocr.storage import (
    DatasetError,
    DatasetPaths,
    atomic_write_json,
    latest_label_revisions,
    read_json,
    read_jsonl,
)

MIN_CANDIDATE_TRACKS = 250


def bbox_iou(first: list[float], second: list[float]) -> float:
    first_x2 = first[0] + first[2]
    first_y2 = first[1] + first[3]
    second_x2 = second[0] + second[2]
    second_y2 = second[1] + second[3]
    intersection_width = max(0.0, min(first_x2, second_x2) - max(first[0], second[0]))
    intersection_height = max(
        0.0, min(first_y2, second_y2) - max(first[1], second[1])
    )
    intersection = intersection_width * intersection_height
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return intersection / union if union else 0.0


def bbox_sets_agree(
    first: list[list[float]],
    second: list[list[float]],
    *,
    minimum_iou: float = 0.5,
) -> bool:
    if len(first) != len(second):
        return False
    unmatched = set(range(len(second)))
    for bbox in first:
        if not unmatched:
            return False
        best_index = max(unmatched, key=lambda index: bbox_iou(bbox, second[index]))
        if bbox_iou(bbox, second[best_index]) < minimum_iou:
            return False
        unmatched.remove(best_index)
    return True


def _label_differences(
    first: dict[str, Any], second: dict[str, Any]
) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    if first["classification"] != second["classification"]:
        differences.append(
            {
                "field": "classification",
                "first": first["classification"],
                "second": second["classification"],
            }
        )
    if not bbox_sets_agree(
        first["chat_bboxes_norm"], second["chat_bboxes_norm"]
    ):
        differences.append(
            {
                "field": "chat_bboxes_norm",
                "first": first["chat_bboxes_norm"],
                "second": second["chat_bboxes_norm"],
                "agreement_threshold": "same count and matched IoU >= 0.5",
            }
        )
    for field, first_value in first["temporal"].items():
        second_value = second["temporal"][field]
        if first_value != second_value:
            differences.append(
                {
                    "field": f"temporal.{field}",
                    "first": first_value,
                    "second": second_value,
                }
            )
    if set(first["stressors"]) != set(second["stressors"]):
        differences.append(
            {
                "field": "stressors",
                "first": sorted(first["stressors"]),
                "second": sorted(second["stressors"]),
            }
        )
    return differences


def build_disagreement_report(
    latest: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
    by_track: dict[str, list[dict[str, Any]]] = {}
    for (track_id, _reviewer), label in latest.items():
        by_track.setdefault(track_id, []).append(label)

    comparisons: list[dict[str, Any]] = []
    disagreement_tracks: set[str] = set()
    for track_id, labels in sorted(by_track.items()):
        labels.sort(key=lambda label: label["reviewer"])
        for first, second in itertools.combinations(labels, 2):
            differences = _label_differences(first, second)
            if differences:
                disagreement_tracks.add(track_id)
            comparisons.append(
                {
                    "track_id": track_id,
                    "reviewers": [first["reviewer"], second["reviewer"]],
                    "agrees": not differences,
                    "differences": differences,
                }
            )
    return {
        "schema_version": 1,
        "comparison_count": len(comparisons),
        "disagreement_track_count": len(disagreement_tracks),
        "comparisons": comparisons,
    }


def _read_records_with_errors(
    path: Path,
    validator: Any,
    errors: list[str],
    **validator_kwargs: Any,
) -> list[dict[str, Any]]:
    try:
        raw_records = read_jsonl(path)
    except DatasetError as exc:
        errors.append(str(exc))
        return []
    valid: list[dict[str, Any]] = []
    for index, record in enumerate(raw_records, start=1):
        try:
            valid.append(
                validator(
                    record,
                    f"{path}:{index}",
                    **validator_kwargs,
                )
            )
        except ValidationError as exc:
            errors.append(str(exc))
    return valid


def validate_dataset(paths: DatasetPaths) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    gate_failures: list[str] = []

    try:
        actual_schema = read_json(paths.schema)
        expected_schema = json.loads(
            files("adaptive_ocr")
            .joinpath("schemas", "label_schema.json")
            .read_text(encoding="utf-8")
        )
        if actual_schema != expected_schema:
            errors.append(
                f"{paths.schema}: differs from the packaged schema; create a new "
                "dataset version instead of editing the schema in place"
            )
    except DatasetError as exc:
        errors.append(str(exc))

    candidates = _read_records_with_errors(
        paths.candidates, validate_candidate, errors
    )
    track_ids = [candidate["track_id"] for candidate in candidates]
    duplicate_track_ids = sorted(
        track_id for track_id in set(track_ids) if track_ids.count(track_id) > 1
    )
    if duplicate_track_ids:
        errors.append(
            "duplicate track_id values: " + ", ".join(duplicate_track_ids)
        )

    video_path_by_id: dict[str, str] = {}
    for candidate in candidates:
        previous = video_path_by_id.setdefault(
            candidate["video_id"], candidate["video_path"]
        )
        if previous != candidate["video_path"]:
            errors.append(
                f"video_id {candidate['video_id']!r} maps to multiple paths"
            )

    known_track_ids = set(track_ids)
    candidates_by_id = {
        candidate["track_id"]: candidate for candidate in candidates
    }
    labels = _read_records_with_errors(
        paths.labels,
        validate_label_revision,
        errors,
        known_track_ids=known_track_ids,
    )
    revision_ids: set[str] = set()
    previous_by_review: dict[tuple[str, str], str] = {}
    for label in labels:
        revision_id = label["revision_id"]
        if revision_id in revision_ids:
            errors.append(f"duplicate revision_id: {revision_id}")
        revision_ids.add(revision_id)
        key = (label["track_id"], label["reviewer"])
        expected_parent = previous_by_review.get(key)
        if label["parent_revision_id"] != expected_parent:
            errors.append(
                f"revision {revision_id} has parent "
                f"{label['parent_revision_id']!r}; expected {expected_parent!r}"
            )
        previous_by_review[key] = revision_id
        change_seconds = label["temporal"]["layout_change_seconds"]
        candidate = candidates_by_id.get(label["track_id"])
        if (
            change_seconds is not None
            and candidate is not None
            and not (
                candidate["start_seconds"]
                <= change_seconds
                <= candidate["end_seconds"]
            )
        ):
            errors.append(
                f"revision {revision_id} layout_change_seconds is outside its track"
            )

    split_data: dict[str, Any] | None = None
    try:
        split_data = validate_video_splits(
            read_json(paths.splits),
            expected_video_ids=set(video_path_by_id),
            path=str(paths.splits),
        )
    except (DatasetError, ValidationError) as exc:
        gate_failures.append(str(exc))

    latest = latest_label_revisions(labels)
    reviewers_by_track: dict[str, set[str]] = {}
    classes_seen: set[str] = set()
    stressors_seen: set[str] = set()
    referenced_track_ids: set[str] = set()
    for (track_id, reviewer), label in latest.items():
        reviewers_by_track.setdefault(track_id, set()).add(reviewer)
        classes_seen.add(label["classification"])
        stressors_seen.update(label["stressors"])
        if label["reference"] is not None:
            referenced_track_ids.add(track_id)

    missing_classes = sorted(set(CLASSIFICATIONS) - classes_seen)
    missing_stressors = sorted(set(STRESSORS) - stressors_seen)
    missing_sources = sorted(
        set(CANDIDATE_SOURCES)
        - {candidate["candidate_source"] for candidate in candidates}
    )
    if missing_classes:
        gate_failures.append(
            "missing required label classes: " + ", ".join(missing_classes)
        )
    if missing_stressors:
        gate_failures.append(
            "missing required stressor coverage: " + ", ".join(missing_stressors)
        )
    if missing_sources:
        gate_failures.append(
            "missing candidate source coverage: " + ", ".join(missing_sources)
        )

    video_count = len(video_path_by_id)
    if not 12 <= video_count <= 16:
        gate_failures.append(
            f"validation corpus must contain 12-16 videos; found {video_count}"
        )
    if not candidates:
        gate_failures.append("candidate manifest is empty")
    elif len(candidates) < MIN_CANDIDATE_TRACKS:
        gate_failures.append(
            "validation corpus needs approximately 300 tracks; "
            f"accepted minimum is {MIN_CANDIDATE_TRACKS}, found {len(candidates)}"
        )
    elif len(candidates) > 350:
        warnings.append(
            f"plan target is approximately 300 tracks; found {len(candidates)}"
        )

    doubly_reviewed = {
        track_id
        for track_id, reviewers in reviewers_by_track.items()
        if len(reviewers) >= 2
    }
    required_double_reviews = math.ceil(len(candidates) * 0.10)
    if len(doubly_reviewed) < required_double_reviews:
        gate_failures.append(
            "double review coverage is below 10%: "
            f"{len(doubly_reviewed)}/{len(candidates)} tracks "
            f"(required {required_double_reviews})"
        )
    if not referenced_track_ids:
        gate_failures.append(
            "OCR evaluation subset has no reference messages or offset evidence"
        )
    unreviewed_track_ids = sorted(
        known_track_ids - reviewers_by_track.keys()
    )
    if unreviewed_track_ids:
        gate_failures.append(
            f"{len(unreviewed_track_ids)}/{len(candidates)} candidate tracks "
            "have no review"
        )

    missing_clips = [
        candidate["track_id"]
        for candidate in candidates
        if not (paths.clips / f"{candidate['track_id']}.mp4").is_file()
    ]
    if missing_clips:
        gate_failures.append(
            f"review clips are missing for {len(missing_clips)}/{len(candidates)} tracks"
        )

    disagreements = build_disagreement_report(latest)
    status = "invalid" if errors else ("incomplete" if gate_failures else "ready")
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "errors": errors,
        "gate_failures": gate_failures,
        "warnings": warnings,
        "metrics": {
            "candidate_tracks": len(candidates),
            "videos": video_count,
            "label_revisions": len(labels),
            "reviewed_tracks": len(reviewers_by_track),
            "unreviewed_tracks": len(unreviewed_track_ids),
            "double_reviewed_tracks": len(doubly_reviewed),
            "required_double_review_tracks": required_double_reviews,
            "referenced_tracks": len(referenced_track_ids),
            "missing_clips": len(missing_clips),
            "split_counts": (
                {
                    name: list(split_data["videos"].values()).count(name)
                    for name in ("development", "holdout")
                }
                if split_data
                else None
            ),
            "latest_review_class_counts": {
                classification: sum(
                    label["classification"] == classification
                    for label in latest.values()
                )
                for classification in CLASSIFICATIONS
            },
            "latest_review_stressor_counts": {
                stressor: sum(
                    stressor in label["stressors"] for label in latest.values()
                )
                for stressor in STRESSORS
            },
            "candidate_source_counts": {
                source: sum(
                    candidate["candidate_source"] == source
                    for candidate in candidates
                )
                for source in CANDIDATE_SOURCES
            },
            "disagreement_tracks": disagreements["disagreement_track_count"],
        },
        "missing_coverage": {
            "classes": missing_classes,
            "stressors": missing_stressors,
            "candidate_sources": missing_sources,
            "clip_track_ids": missing_clips,
            "unreviewed_track_ids": unreviewed_track_ids,
        },
    }
    paths.qa.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.qa / "dataset_report.json", report)
    atomic_write_json(paths.qa / "disagreements.json", disagreements)
    return report
