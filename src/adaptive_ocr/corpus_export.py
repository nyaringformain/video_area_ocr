from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from adaptive_ocr.models import validate_bbox, validate_candidate


class CorpusExportError(ValueError):
    """Raised when legacy artifacts cannot produce a trustworthy manifest."""


_FALLBACK_BBOX = [0.6, 0.0, 0.4, 1.0]
_RANDOM_PROPOSALS = (
    ("detected", None),
    ("mirrored_detected", None),
    ("right_band", [0.6, 0.0, 0.4, 1.0]),
    ("left_band", [0.0, 0.0, 0.4, 1.0]),
    ("center_band", [0.3, 0.0, 0.4, 1.0]),
    ("top_band", [0.0, 0.0, 1.0, 0.35]),
    ("bottom_band", [0.0, 0.65, 1.0, 0.35]),
    ("full_frame", [0.0, 0.0, 1.0, 1.0]),
)


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise CorpusExportError(f"missing input: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CorpusExportError(
            f"{path}:{exc.lineno}:{exc.colno}: invalid JSON: {exc.msg}"
        ) from exc


def _relative_video_path(video_path: str, video_root: Path) -> str:
    resolved_root = video_root.expanduser().resolve()
    resolved_video = Path(video_path).expanduser().resolve()
    try:
        return resolved_video.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise CorpusExportError(
            f"video is outside video root: {resolved_video} (root {resolved_root})"
        ) from exc


def _normalized_crop(
    crop: dict[str, Any] | None,
    frame_size: dict[str, Any],
) -> list[float]:
    if crop is None:
        return list(_FALLBACK_BBOX)
    width = frame_size.get("w")
    height = frame_size.get("h")
    if (
        isinstance(width, bool)
        or not isinstance(width, (int, float))
        or width <= 0
        or isinstance(height, bool)
        or not isinstance(height, (int, float))
        or height <= 0
    ):
        raise CorpusExportError(f"invalid frame size: {frame_size!r}")
    bbox = [
        max(0.0, float(crop["x"]) / width),
        max(0.0, float(crop["y"]) / height),
        min(1.0, float(crop["w"]) / width),
        min(1.0, float(crop["h"]) / height),
    ]
    bbox[2] = min(bbox[2], 1.0 - bbox[0])
    bbox[3] = min(bbox[3], 1.0 - bbox[1])
    return [round(value, 6) for value in validate_bbox(bbox)]


def _track_bounds(center_seconds: float, duration_seconds: float) -> tuple[float, float]:
    if duration_seconds < 3:
        raise CorpusExportError(
            f"video is too short for a 3-second track: {duration_seconds}"
        )
    start = min(max(0.0, center_seconds - 1.5), duration_seconds - 3.0)
    return round(start, 6), round(start + 3.0, 6)


def _overlaps_existing(
    center_seconds: float,
    occupied_centers: list[float],
    *,
    minimum_gap_seconds: float = 6.0,
) -> bool:
    return any(
        abs(center_seconds - existing) < minimum_gap_seconds
        for existing in occupied_centers
    )


def _nearest_detected_bbox(
    samples: list[dict[str, Any]],
    center_seconds: float,
    frame_size: dict[str, Any],
) -> tuple[list[float], int | None]:
    with_crops = [
        (index, sample)
        for index, sample in enumerate(samples)
        if sample.get("crop") is not None
    ]
    if not with_crops:
        return list(_FALLBACK_BBOX), None
    index, sample = min(
        with_crops,
        key=lambda item: abs(float(item[1]["time_seconds"]) - center_seconds),
    )
    return _normalized_crop(sample["crop"], frame_size), index


def _mirror_bbox(bbox: list[float]) -> list[float]:
    return [
        round(1.0 - bbox[0] - bbox[2], 6),
        bbox[1],
        bbox[2],
        bbox[3],
    ]


def _bbox_contains(outer: list[float], inner: list[float]) -> bool:
    epsilon = 1e-9
    return (
        outer[0] <= inner[0] + epsilon
        and outer[1] <= inner[1] + epsilon
        and outer[0] + outer[2] + epsilon >= inner[0] + inner[2]
        and outer[1] + outer[3] + epsilon >= inner[1] + inner[3]
    )


def _timeline_index(legacy_root: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    index: dict[str, tuple[Path, dict[str, Any]]] = {}
    pattern = "runs/nfs_full_*_20260722/**/crop_timeline.json"
    for timeline_path in sorted(legacy_root.glob(pattern)):
        timeline = _read_json(timeline_path)
        video_path = timeline.get("video_path")
        if not isinstance(video_path, str):
            raise CorpusExportError(f"{timeline_path}: missing video_path")
        resolved = str(Path(video_path).expanduser().resolve())
        if resolved in index:
            raise CorpusExportError(f"duplicate timeline for video: {resolved}")
        index[resolved] = (timeline_path, timeline)
    if not index:
        raise CorpusExportError(
            f"no legacy crop timelines found below {legacy_root / 'runs'}"
        )
    return index


def _audit_video_paths(legacy_root: Path, audit_manifest: str) -> set[str]:
    manifest_path = legacy_root / audit_manifest
    records = _read_json(manifest_path)
    if not isinstance(records, list):
        raise CorpusExportError(f"{manifest_path}: expected an array")
    paths: set[str] = set()
    for record in records:
        timeline_path = legacy_root / record["timeline"]
        timeline = _read_json(timeline_path)
        paths.add(str(Path(timeline["video_path"]).expanduser().resolve()))
    return paths


def _seeded_random(seed: str, video_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}\0{video_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _candidate(
    *,
    track_id: str,
    video_id: str,
    video_path: str,
    start_seconds: float,
    end_seconds: float,
    source: str,
    bbox: list[float],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return validate_candidate(
        {
            "schema_version": 1,
            "track_id": track_id,
            "video_id": video_id,
            "video_path": video_path,
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "candidate_source": source,
            "candidate_bbox_norm": bbox,
            "metadata": metadata,
        }
    )


def build_validation_candidates(
    spec: dict[str, Any],
    *,
    legacy_root: Path,
    video_root: Path,
) -> list[dict[str, Any]]:
    if spec.get("schema_version") != 1:
        raise CorpusExportError("validation spec schema_version must equal 1")
    videos = spec.get("videos")
    if not isinstance(videos, list) or len(videos) != 16:
        raise CorpusExportError("validation spec must select exactly 16 videos")
    seed = spec.get("seed")
    if not isinstance(seed, str) or not seed:
        raise CorpusExportError("validation spec seed must be a non-empty string")
    dataset_version = spec.get("dataset_version")
    if not isinstance(dataset_version, str) or not dataset_version:
        raise CorpusExportError(
            "validation spec dataset_version must be a non-empty string"
        )
    audit_manifest = spec.get("audit_manifest")
    if not isinstance(audit_manifest, str) or not audit_manifest:
        raise CorpusExportError(
            "validation spec audit_manifest must be a non-empty string"
        )

    resolved_legacy_root = legacy_root.expanduser().resolve()
    resolved_video_root = video_root.expanduser().resolve()
    timelines = _timeline_index(resolved_legacy_root)
    excluded_audit_paths = _audit_video_paths(
        resolved_legacy_root, audit_manifest
    )

    records: list[dict[str, Any]] = []
    seen_video_ids: set[str] = set()
    seen_video_paths: set[str] = set()
    for video_index, selection in enumerate(videos, start=1):
        if not isinstance(selection, dict):
            raise CorpusExportError(f"videos[{video_index - 1}] must be an object")
        video_id = selection.get("video_id")
        video_path = selection.get("video_path")
        hypotheses = selection.get("stress_hypotheses")
        if not isinstance(video_id, str) or not isinstance(video_path, str):
            raise CorpusExportError(
                f"videos[{video_index - 1}] needs video_id and video_path"
            )
        if (
            not isinstance(hypotheses, list)
            or not hypotheses
            or not all(isinstance(value, str) and value for value in hypotheses)
        ):
            raise CorpusExportError(
                f"videos[{video_index - 1}].stress_hypotheses must be strings"
            )
        if video_id in seen_video_ids:
            raise CorpusExportError(f"duplicate selected video_id: {video_id}")
        if video_path in seen_video_paths:
            raise CorpusExportError(f"duplicate selected video_path: {video_path}")
        seen_video_ids.add(video_id)
        seen_video_paths.add(video_path)

        source_path = (resolved_video_root / video_path).resolve()
        if not source_path.is_file():
            raise CorpusExportError(f"selected video does not exist: {source_path}")
        if str(source_path) in excluded_audit_paths:
            raise CorpusExportError(
                f"blind validation video is already in the legacy audit: {video_path}"
            )
        try:
            timeline_path, timeline = timelines[str(source_path)]
        except KeyError as exc:
            raise CorpusExportError(
                f"no legacy crop timeline for selected video: {video_path}"
            ) from exc

        duration = float(timeline["duration_seconds"])
        frame_size = timeline["frame_size"]
        samples = timeline.get("samples")
        if not isinstance(samples, list) or len(samples) != 3:
            raise CorpusExportError(
                f"{timeline_path}: expected exactly three timeline samples"
            )
        timeline_relative = timeline_path.relative_to(resolved_legacy_root).as_posix()
        occupied_centers: list[float] = []

        for sample_index, sample in enumerate(samples):
            center = float(sample["time_seconds"])
            occupied_centers.append(center)
            start, end = _track_bounds(center, duration)
            source = "layout_audit" if sample_index == 0 else "detector"
            source_code = "layout" if source == "layout_audit" else "det"
            records.append(
                _candidate(
                    track_id=f"{video_id}-{source_code}-{sample_index + 1:02d}",
                    video_id=video_id,
                    video_path=video_path,
                    start_seconds=start,
                    end_seconds=end,
                    source=source,
                    bbox=_normalized_crop(sample.get("crop"), frame_size),
                    metadata={
                        "generator": "legacy_timeline_sample",
                        "timeline_path": timeline_relative,
                        "sample_index": sample_index,
                        "sample_time_seconds": center,
                        "detector_missing": sample.get("crop") is None,
                    },
                )
            )

        rng = _seeded_random(seed, video_id)
        random_count = 8 if video_index <= 12 else 7
        random_centers: list[float] = []
        attempts = 0
        while len(random_centers) < random_count:
            attempts += 1
            if attempts > 10_000:
                raise CorpusExportError(
                    f"could not place non-overlapping random tracks for {video_id}"
                )
            center = rng.uniform(3.0, duration - 3.0)
            if _overlaps_existing(center, occupied_centers):
                continue
            occupied_centers.append(center)
            random_centers.append(center)

        for random_index, center in enumerate(random_centers):
            detected_bbox, nearest_sample = _nearest_detected_bbox(
                samples, center, frame_size
            )
            proposal_name, fixed_bbox = _RANDOM_PROPOSALS[random_index]
            if proposal_name == "detected":
                bbox = detected_bbox
            elif proposal_name == "mirrored_detected":
                bbox = _mirror_bbox(detected_bbox)
            else:
                assert fixed_bbox is not None
                bbox = list(fixed_bbox)
            start, end = _track_bounds(center, duration)
            records.append(
                _candidate(
                    track_id=f"{video_id}-random-{random_index + 1:02d}",
                    video_id=video_id,
                    video_path=video_path,
                    start_seconds=start,
                    end_seconds=end,
                    source="random",
                    bbox=bbox,
                    metadata={
                        "generator": "deterministic_random",
                        "seed": seed,
                        "proposal": proposal_name,
                        "nearest_detected_sample_index": nearest_sample,
                    },
                )
            )

        stress_jitter = min(45.0, duration / 100.0)
        for stress_index in range(8):
            base_center = duration * (stress_index + 1) / 9
            center = base_center + rng.uniform(-stress_jitter, stress_jitter)
            center = min(max(3.0, center), duration - 3.0)
            placement_attempts = 0
            while _overlaps_existing(center, occupied_centers):
                placement_attempts += 1
                if placement_attempts > 10_000:
                    raise CorpusExportError(
                        f"could not place stress tracks for {video_id}"
                    )
                span = duration - 6.0
                center = 3.0 + ((center - 3.0 + 7.0) % span)
            occupied_centers.append(center)
            bbox, nearest_sample = _nearest_detected_bbox(
                samples, center, frame_size
            )
            start, end = _track_bounds(center, duration)
            records.append(
                _candidate(
                    track_id=f"{video_id}-stress-{stress_index + 1:02d}",
                    video_id=video_id,
                    video_path=video_path,
                    start_seconds=start,
                    end_seconds=end,
                    source="stress",
                    bbox=bbox,
                    metadata={
                        "generator": "stratified_stress",
                        "seed": seed,
                        "stratum": stress_index,
                        "hypotheses": list(hypotheses),
                        "nearest_detected_sample_index": nearest_sample,
                    },
                )
            )

    if len(records) != 300:
        raise CorpusExportError(
            f"validation export must contain 300 tracks; built {len(records)}"
        )
    return records


def _representative_audit_sample(
    candidate: dict[str, Any],
    samples: list[dict[str, Any]],
) -> int:
    sides = candidate.get("detected_sides")
    previews = candidate.get("previews")
    if (
        not isinstance(sides, list)
        or not isinstance(previews, list)
        or len(sides) != len(previews)
    ):
        raise CorpusExportError(
            f"audit candidate {candidate.get('index')}: side/preview mismatch"
        )
    sample_indices: list[int] = []
    for preview in previews:
        matches = [
            index
            for index, sample in enumerate(samples)
            if isinstance(sample.get("preview_path"), str)
            and preview.endswith(sample["preview_path"])
        ]
        if len(matches) != 1:
            raise CorpusExportError(
                f"audit candidate {candidate.get('index')}: could not map "
                f"preview to one timeline sample: {preview}"
            )
        sample_indices.append(matches[0])

    counts = Counter(sides)
    rarest_count = min(counts.values())
    rare_sides = [
        side for side, count in counts.items() if count == rarest_count
    ]
    preferred_side = next(
        (side for side in rare_sides if side != "R"),
        rare_sides[0],
    )
    for preview_index, side in enumerate(sides):
        if side == preferred_side:
            return sample_indices[preview_index]
    raise AssertionError("at least one representative sample must exist")


def build_regression_candidates(
    audit_candidates: list[dict[str, Any]],
    manual_review: dict[str, Any],
    transition_spec: dict[str, Any],
    *,
    legacy_root: Path,
    video_root: Path,
) -> list[dict[str, Any]]:
    confirmed = {
        int(record["index"]): record
        for record in manual_review.get("confirmed_candidates", [])
    }
    false_indices = {
        int(index) for index in manual_review.get("false_candidate_indices", [])
    }
    audit_indices = {int(record["index"]) for record in audit_candidates}
    if confirmed.keys() | false_indices != audit_indices:
        raise CorpusExportError(
            "manual review does not classify every legacy audit candidate"
        )
    if confirmed.keys() & false_indices:
        raise CorpusExportError(
            "manual review marks an audit candidate both confirmed and false"
        )
    transitions = transition_spec.get("transitions")
    if transition_spec.get("schema_version") != 1 or not isinstance(
        transitions, dict
    ):
        raise CorpusExportError("invalid transition override spec")
    expected_transition_keys = {str(index) for index in confirmed}
    if set(transitions) != expected_transition_keys:
        missing = sorted(expected_transition_keys - set(transitions))
        extra = sorted(set(transitions) - expected_transition_keys)
        raise CorpusExportError(
            f"transition overrides must match confirmed audit indices; "
            f"missing={missing}, extra={extra}"
        )
    dataset_version = transition_spec.get("dataset_version")
    if not isinstance(dataset_version, str) or not dataset_version:
        raise CorpusExportError(
            "transition spec dataset_version must be a non-empty string"
        )

    resolved_legacy_root = legacy_root.expanduser().resolve()
    resolved_video_root = video_root.expanduser().resolve()
    records: list[dict[str, Any]] = []
    for audit_candidate in sorted(
        audit_candidates, key=lambda record: int(record["index"])
    ):
        index = int(audit_candidate["index"])
        timeline_path = resolved_legacy_root / audit_candidate["timeline"]
        timeline = _read_json(timeline_path)
        source_path = Path(timeline["video_path"]).expanduser().resolve()
        if not source_path.is_file():
            raise CorpusExportError(f"legacy audit video does not exist: {source_path}")
        video_path = _relative_video_path(str(source_path), resolved_video_root)
        duration = float(timeline["duration_seconds"])
        frame_size = timeline["frame_size"]
        samples = timeline["samples"]

        if index in confirmed:
            override = transitions[str(index)]
            transition_seconds = float(override["transition_seconds"])
            if not 0 <= transition_seconds <= duration:
                raise CorpusExportError(
                    f"transition {index} is outside its video duration"
                )
            before_seconds = float(override["before_seconds"])
            after_seconds = float(override["after_seconds"])
            start = float(override["start_seconds"])
            end = float(override["end_seconds"])
            if (
                end - start < 2
                or end - start > 4
                or not 0 <= start < end <= duration
                or not start
                <= before_seconds
                <= transition_seconds
                <= after_seconds
                <= end
            ):
                raise CorpusExportError(
                    f"transition {index} has inconsistent evidence/track times"
                )
            before_side = override["before_side"]
            after_side = override["after_side"]
            evidence = override["evidence"]
            if (
                before_side not in {"L", "C", "R"}
                or after_side not in {"L", "C", "R"}
                or before_side == after_side
                or not isinstance(evidence, str)
                or not evidence
            ):
                raise CorpusExportError(
                    f"transition {index} has invalid side/evidence metadata"
                )
            before_bbox = validate_bbox(
                override["before_bbox_norm"],
                f"transition override {index}.before_bbox_norm",
            )
            after_bbox = validate_bbox(
                override["after_bbox_norm"],
                f"transition override {index}.after_bbox_norm",
            )
            bbox = validate_bbox(
                override["candidate_bbox_norm"],
                f"transition override {index}.candidate_bbox_norm",
            )
            if not _bbox_contains(bbox, before_bbox) or not _bbox_contains(
                bbox, after_bbox
            ):
                raise CorpusExportError(
                    f"transition {index} candidate bbox must contain both "
                    "before and after chat bboxes"
                )
            suffix = "transition"
            metadata = {
                "generator": "localized_layout_transition",
                "dataset_version": dataset_version,
                "audit_index": index,
                "audit_outcome": "confirmed_change",
                "transition_seconds": transition_seconds,
                "before_seconds": before_seconds,
                "after_seconds": after_seconds,
                "before_side": before_side,
                "after_side": after_side,
                "before_bbox_norm": before_bbox,
                "after_bbox_norm": after_bbox,
                "evidence": evidence,
                "timeline_path": audit_candidate["timeline"],
                "detected_sides": audit_candidate["detected_sides"],
            }
        else:
            sample_index = _representative_audit_sample(
                audit_candidate, samples
            )
            sample = samples[sample_index]
            center = float(sample["time_seconds"])
            start, end = _track_bounds(center, duration)
            bbox = _normalized_crop(sample.get("crop"), frame_size)
            suffix = "negative"
            metadata = {
                "generator": "legacy_audit_hard_negative",
                "dataset_version": dataset_version,
                "audit_index": index,
                "audit_outcome": "hard_negative",
                "sample_index": sample_index,
                "sample_time_seconds": center,
                "timeline_path": audit_candidate["timeline"],
                "detected_sides": audit_candidate["detected_sides"],
                "dominant_false_candidate_causes": manual_review.get(
                    "dominant_false_candidate_causes", []
                ),
            }

        records.append(
            _candidate(
                track_id=f"audit-{index:03d}-{suffix}",
                video_id=f"audit-v{index:03d}",
                video_path=video_path,
                start_seconds=start,
                end_seconds=end,
                source="layout_audit",
                bbox=bbox,
                metadata=metadata,
            )
        )

    return records
