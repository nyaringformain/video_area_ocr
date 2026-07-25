from __future__ import annotations

import hashlib
from typing import Any, Iterable

from adaptive_ocr.models import SCHEMA_VERSION, ValidationError


SPLIT_NAMES = ("development", "holdout")


def create_video_splits(
    candidates: Iterable[dict[str, Any]],
    *,
    dataset_version: str,
    seed: str,
    holdout_fraction: float,
) -> dict[str, Any]:
    if not dataset_version.strip():
        raise ValueError("dataset_version must not be empty")
    if not seed.strip():
        raise ValueError("seed must not be empty")
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")

    video_ids = sorted({candidate["video_id"] for candidate in candidates})
    if len(video_ids) < 2:
        raise ValueError("at least two videos are required for a video-level split")

    ranked = sorted(
        video_ids,
        key=lambda video_id: (
            hashlib.sha256(f"{seed}\0{video_id}".encode()).digest(),
            video_id,
        ),
    )
    holdout_count = round(len(ranked) * holdout_fraction)
    holdout_count = min(max(holdout_count, 1), len(ranked) - 1)
    holdout = set(ranked[:holdout_count])
    assignments = {
        video_id: ("holdout" if video_id in holdout else "development")
        for video_id in video_ids
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "videos": assignments,
    }


def validate_video_splits(
    value: Any,
    *,
    expected_video_ids: set[str] | None = None,
    path: str = "video_splits",
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(path, "must be an object")
    expected_keys = {
        "schema_version",
        "dataset_version",
        "seed",
        "holdout_fraction",
        "videos",
    }
    missing = expected_keys - value.keys()
    unknown = value.keys() - expected_keys
    if missing:
        raise ValidationError(path, f"missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ValidationError(path, f"unknown fields: {', '.join(sorted(unknown))}")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ValidationError(f"{path}.schema_version", "must equal 1")
    if not isinstance(value["dataset_version"], str) or not value[
        "dataset_version"
    ].strip():
        raise ValidationError(f"{path}.dataset_version", "must not be empty")
    if not isinstance(value["seed"], str) or not value["seed"].strip():
        raise ValidationError(f"{path}.seed", "must not be empty")
    fraction = value["holdout_fraction"]
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not 0 < fraction < 1
    ):
        raise ValidationError(
            f"{path}.holdout_fraction", "must be between 0 and 1"
        )
    videos = value["videos"]
    if not isinstance(videos, dict) or not videos:
        raise ValidationError(f"{path}.videos", "must be a non-empty object")
    for video_id, split in videos.items():
        if not isinstance(video_id, str) or not video_id:
            raise ValidationError(f"{path}.videos", "video IDs must be non-empty")
        if split not in SPLIT_NAMES:
            raise ValidationError(
                f"{path}.videos.{video_id}",
                f"must be one of: {', '.join(SPLIT_NAMES)}",
            )
    if set(videos.values()) != set(SPLIT_NAMES):
        raise ValidationError(path, "both development and holdout must be non-empty")
    if expected_video_ids is not None:
        actual_ids = set(videos)
        missing_ids = sorted(expected_video_ids - actual_ids)
        extra_ids = sorted(actual_ids - expected_video_ids)
        if missing_ids:
            raise ValidationError(
                f"{path}.videos",
                "missing candidate video IDs: " + ", ".join(missing_ids),
            )
        if extra_ids:
            raise ValidationError(
                f"{path}.videos",
                "contains unknown video IDs: " + ", ".join(extra_ids),
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": value["dataset_version"],
        "seed": value["seed"],
        "holdout_fraction": float(fraction),
        "videos": dict(sorted(videos.items())),
    }
