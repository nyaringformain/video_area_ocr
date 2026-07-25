from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path
from typing import Any, Iterable

from adaptive_ocr.models import (
    SCHEMA_VERSION,
    validate_candidate,
    validate_label_revision,
)


class DatasetError(RuntimeError):
    """Raised when dataset storage is missing, corrupt, or would be overwritten."""


@dataclass(frozen=True)
class DatasetPaths:
    root: Path
    schema: Path
    candidates: Path
    labels: Path
    splits: Path
    clips: Path
    qa: Path


_WRITE_LOCK = threading.Lock()


def dataset_paths(root: str | os.PathLike[str]) -> DatasetPaths:
    root_path = Path(root).expanduser().resolve()
    return DatasetPaths(
        root=root_path,
        schema=root_path / "label_schema.json",
        candidates=root_path / "candidate_tracks.jsonl",
        labels=root_path / "labels.jsonl",
        splits=root_path / "video_splits.json",
        clips=root_path / "clips",
        qa=root_path / "qa",
    )


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    lines = [
        json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        for record in records
    ]
    atomic_write_text(path, "".join(f"{line}\n" for line in lines))


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise DatasetError(f"missing required file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(
            f"{path}:{exc.lineno}:{exc.colno}: invalid JSON: {exc.msg}"
        ) from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        handle = path.open("r", encoding="utf-8")
    except FileNotFoundError as exc:
        raise DatasetError(f"missing required file: {path}") from exc
    records: list[dict[str, Any]] = []
    with handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"{path}:{line_number}:{exc.colno}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise DatasetError(f"{path}:{line_number}: record must be an object")
            records.append(record)
    return records


def init_dataset(root: str | os.PathLike[str]) -> DatasetPaths:
    paths = dataset_paths(root)
    if paths.root.exists() and not paths.root.is_dir():
        raise DatasetError(
            f"refusing to overwrite non-directory path: {paths.root}"
        )
    if paths.root.exists() and any(paths.root.iterdir()):
        raise DatasetError(
            f"refusing to overwrite non-empty directory: {paths.root}"
        )
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.clips.mkdir(exist_ok=True)
    paths.qa.mkdir(exist_ok=True)
    schema_text = (
        files("adaptive_ocr")
        .joinpath("schemas", "label_schema.json")
        .read_text(encoding="utf-8")
    )
    atomic_write_text(paths.schema, schema_text.rstrip() + "\n")
    atomic_write_jsonl(paths.candidates, [])
    atomic_write_jsonl(paths.labels, [])
    return paths


def load_candidates(paths: DatasetPaths) -> list[dict[str, Any]]:
    records = read_jsonl(paths.candidates)
    return [
        validate_candidate(record, f"{paths.candidates}:{index}")
        for index, record in enumerate(records, start=1)
    ]


def load_labels(
    paths: DatasetPaths,
    *,
    known_track_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    records = read_jsonl(paths.labels)
    return [
        validate_label_revision(
            record,
            f"{paths.labels}:{index}",
            known_track_ids=known_track_ids,
        )
        for index, record in enumerate(records, start=1)
    ]


def import_candidates(
    paths: DatasetPaths, incoming_records: Iterable[dict[str, Any]]
) -> int:
    if paths.splits.exists():
        raise DatasetError(
            "candidate manifest is frozen because video_splits.json exists; "
            "create a new dataset version to add tracks"
        )
    existing = load_candidates(paths)
    existing_ids = {record["track_id"] for record in existing}
    video_paths_by_id = {
        record["video_id"]: record["video_path"] for record in existing
    }
    normalized: list[dict[str, Any]] = []
    incoming_ids: set[str] = set()
    for index, record in enumerate(incoming_records, start=1):
        candidate = validate_candidate(record, f"incoming candidate {index}")
        track_id = candidate["track_id"]
        if track_id in existing_ids or track_id in incoming_ids:
            raise DatasetError(
                f"candidate manifest is immutable; duplicate track_id: {track_id}"
            )
        previous_path = video_paths_by_id.get(candidate["video_id"])
        if previous_path is not None and previous_path != candidate["video_path"]:
            raise DatasetError(
                f"video_id {candidate['video_id']!r} maps to both "
                f"{previous_path!r} and {candidate['video_path']!r}"
            )
        video_paths_by_id[candidate["video_id"]] = candidate["video_path"]
        incoming_ids.add(track_id)
        normalized.append(candidate)
    with _WRITE_LOCK:
        atomic_write_jsonl(paths.candidates, [*existing, *normalized])
    return len(normalized)


def latest_label_revisions(
    labels: Iterable[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for label in labels:
        latest[(label["track_id"], label["reviewer"])] = label
    return latest


def save_label_revision(
    paths: DatasetPaths,
    track_id: str,
    reviewer: str,
    editable_fields: dict[str, Any],
) -> dict[str, Any]:
    candidates = load_candidates(paths)
    candidates_by_id = {
        candidate["track_id"]: candidate for candidate in candidates
    }
    known_ids = set(candidates_by_id)
    if track_id not in known_ids:
        raise DatasetError(f"unknown track_id: {track_id}")
    editable_keys = {
        "classification",
        "chat_bboxes_norm",
        "temporal",
        "stressors",
        "reference",
        "notes",
    }
    unknown_keys = editable_fields.keys() - editable_keys
    missing_keys = editable_keys - editable_fields.keys()
    if unknown_keys:
        raise DatasetError(
            "unknown editable label fields: " + ", ".join(sorted(unknown_keys))
        )
    if missing_keys:
        raise DatasetError(
            "missing editable label fields: " + ", ".join(sorted(missing_keys))
        )

    with _WRITE_LOCK:
        labels = load_labels(paths, known_track_ids=known_ids)
        latest = latest_label_revisions(labels).get((track_id, reviewer))
        revision = {
            "schema_version": SCHEMA_VERSION,
            "revision_id": f"r-{uuid.uuid4().hex}",
            "track_id": track_id,
            "reviewer": reviewer,
            "reviewed_at": datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "parent_revision_id": (
                latest["revision_id"] if latest is not None else None
            ),
            **editable_fields,
        }
        normalized = validate_label_revision(
            revision, known_track_ids=known_ids
        )
        change_seconds = normalized["temporal"]["layout_change_seconds"]
        candidate = candidates_by_id[track_id]
        if change_seconds is not None and not (
            candidate["start_seconds"]
            <= change_seconds
            <= candidate["end_seconds"]
        ):
            raise DatasetError(
                "layout_change_seconds must fall inside the candidate track"
            )
        atomic_write_jsonl(paths.labels, [*labels, normalized])
    return normalized
