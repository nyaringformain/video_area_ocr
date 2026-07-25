from __future__ import annotations

import math
import re
from copy import deepcopy
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any


SCHEMA_VERSION = 1

CLASSIFICATIONS = (
    "stream_chat",
    "subtitle",
    "game_ui",
    "in_game_chat",
    "document_or_web",
    "mixed",
    "none",
    "uncertain",
)

CANDIDATE_SOURCES = ("layout_audit", "detector", "random", "stress")
INSERTION_EDGES = ("top", "bottom", "left", "right", "none", "unknown")
SCROLL_DIRECTIONS = ("up", "down", "left", "right", "none", "mixed", "unknown")
STRESSORS = (
    "transparent",
    "moving_background",
    "animated_emote",
    "occluded",
    "multiple_text_regions",
    "dense_chat",
    "small_font",
)

TEMPORAL_BOOLEAN_FIELDS = (
    "existing_rows_move",
    "geometry_persistent",
    "in_place_text_replacement",
    "animation_only",
    "layout_change",
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_CANDIDATE_REQUIRED = {
    "schema_version",
    "track_id",
    "video_id",
    "video_path",
    "start_seconds",
    "end_seconds",
    "candidate_source",
    "candidate_bbox_norm",
}
_CANDIDATE_OPTIONAL = {"metadata"}
_LABEL_KEYS = {
    "schema_version",
    "revision_id",
    "track_id",
    "reviewer",
    "reviewed_at",
    "parent_revision_id",
    "classification",
    "chat_bboxes_norm",
    "temporal",
    "stressors",
    "reference",
    "notes",
}
_TEMPORAL_KEYS = {
    "insertion_edge",
    "scroll_direction",
    *TEMPORAL_BOOLEAN_FIELDS,
    "layout_change_seconds",
}
_REFERENCE_KEYS = {
    "messages",
    "source",
    "display_offset_seconds",
    "offset_evidence",
}


class ValidationError(ValueError):
    """Raised when a corpus record violates its versioned contract."""

    def __init__(self, path: str, message: str):
        self.path = path
        self.message = message
        super().__init__(f"{path}: {message}")


def _require_object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(path, "must be an object")
    return value


def _require_string(
    value: Any,
    path: str,
    *,
    min_length: int = 1,
    max_length: int = 10_000,
) -> str:
    if not isinstance(value, str):
        raise ValidationError(path, "must be a string")
    if len(value) < min_length:
        raise ValidationError(path, "must not be empty")
    if len(value) > max_length:
        raise ValidationError(path, f"must be at most {max_length} characters")
    if any(ord(char) < 32 and char not in "\t\n\r" for char in value):
        raise ValidationError(path, "must not contain control characters")
    return value


def _require_id(value: Any, path: str) -> str:
    text = _require_string(value, path, max_length=128)
    if not _ID_RE.fullmatch(text):
        raise ValidationError(
            path,
            "must start with an ASCII letter or digit and contain only "
            "letters, digits, '.', '_', ':', or '-'",
        )
    return text


def _require_number(value: Any, path: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(path, "must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValidationError(path, "must be finite")
    if minimum is not None and number < minimum:
        raise ValidationError(path, f"must be at least {minimum}")
    return number


def validate_bbox(value: Any, path: str = "bbox") -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValidationError(path, "must be [x, y, width, height]")
    x = _require_number(value[0], f"{path}[0]", minimum=0)
    y = _require_number(value[1], f"{path}[1]", minimum=0)
    width = _require_number(value[2], f"{path}[2]", minimum=0)
    height = _require_number(value[3], f"{path}[3]", minimum=0)
    if width <= 0 or height <= 0:
        raise ValidationError(path, "width and height must be greater than zero")
    if x > 1 or y > 1 or width > 1 or height > 1:
        raise ValidationError(path, "all coordinates must be at most 1")
    epsilon = 1e-9
    if x + width > 1 + epsilon or y + height > 1 + epsilon:
        raise ValidationError(path, "bbox must stay inside the normalized frame")
    return [x, y, width, height]


def validate_candidate(record: Any, path: str = "candidate") -> dict[str, Any]:
    data = _require_object(record, path)
    missing = _CANDIDATE_REQUIRED - data.keys()
    if missing:
        raise ValidationError(path, f"missing fields: {', '.join(sorted(missing))}")
    unknown = data.keys() - _CANDIDATE_REQUIRED - _CANDIDATE_OPTIONAL
    if unknown:
        raise ValidationError(path, f"unknown fields: {', '.join(sorted(unknown))}")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValidationError(f"{path}.schema_version", "must equal 1")

    track_id = _require_id(data["track_id"], f"{path}.track_id")
    video_id = _require_id(data["video_id"], f"{path}.video_id")
    video_path = _require_string(
        data["video_path"], f"{path}.video_path", max_length=4_096
    )
    if "\\" in video_path:
        raise ValidationError(
            f"{path}.video_path", "must use forward slashes as separators"
        )
    if "\n" in video_path or "\r" in video_path or "\t" in video_path:
        raise ValidationError(
            f"{path}.video_path", "must not contain control whitespace"
        )
    parsed_path = PurePosixPath(video_path)
    if parsed_path.is_absolute() or ".." in parsed_path.parts or video_path in {"", "."}:
        raise ValidationError(
            f"{path}.video_path", "must be a safe path relative to the video root"
        )

    start = _require_number(
        data["start_seconds"], f"{path}.start_seconds", minimum=0
    )
    end = _require_number(data["end_seconds"], f"{path}.end_seconds", minimum=0)
    duration = end - start
    if duration < 2 - 1e-9 or duration > 4 + 1e-9:
        raise ValidationError(
            path, "track duration must be between 2 and 4 seconds inclusive"
        )

    source = data["candidate_source"]
    if source not in CANDIDATE_SOURCES:
        raise ValidationError(
            f"{path}.candidate_source",
            f"must be one of: {', '.join(CANDIDATE_SOURCES)}",
        )
    bbox = validate_bbox(data["candidate_bbox_norm"], f"{path}.candidate_bbox_norm")

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "track_id": track_id,
        "video_id": video_id,
        "video_path": video_path,
        "start_seconds": start,
        "end_seconds": end,
        "candidate_source": source,
        "candidate_bbox_norm": bbox,
    }
    if "metadata" in data:
        metadata = _require_object(data["metadata"], f"{path}.metadata")
        result["metadata"] = deepcopy(metadata)
    return result


def _validate_temporal(value: Any, path: str) -> dict[str, Any]:
    data = _require_object(value, path)
    missing = _TEMPORAL_KEYS - data.keys()
    unknown = data.keys() - _TEMPORAL_KEYS
    if missing:
        raise ValidationError(path, f"missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ValidationError(path, f"unknown fields: {', '.join(sorted(unknown))}")

    insertion_edge = data["insertion_edge"]
    if insertion_edge not in INSERTION_EDGES:
        raise ValidationError(
            f"{path}.insertion_edge",
            f"must be one of: {', '.join(INSERTION_EDGES)}",
        )
    scroll_direction = data["scroll_direction"]
    if scroll_direction not in SCROLL_DIRECTIONS:
        raise ValidationError(
            f"{path}.scroll_direction",
            f"must be one of: {', '.join(SCROLL_DIRECTIONS)}",
        )

    result: dict[str, Any] = {
        "insertion_edge": insertion_edge,
        "scroll_direction": scroll_direction,
    }
    for field in TEMPORAL_BOOLEAN_FIELDS:
        field_value = data[field]
        if field_value is not None and not isinstance(field_value, bool):
            raise ValidationError(f"{path}.{field}", "must be true, false, or null")
        result[field] = field_value

    change_seconds = data["layout_change_seconds"]
    if change_seconds is not None:
        change_seconds = _require_number(
            change_seconds, f"{path}.layout_change_seconds", minimum=0
        )
    if data["layout_change"] is True and change_seconds is None:
        raise ValidationError(
            f"{path}.layout_change_seconds",
            "is required when layout_change is true",
        )
    if data["layout_change"] is not True and change_seconds is not None:
        raise ValidationError(
            f"{path}.layout_change_seconds",
            "must be null unless layout_change is true",
        )
    result["layout_change_seconds"] = change_seconds
    return result


def _validate_reference(value: Any, path: str) -> dict[str, Any] | None:
    if value is None:
        return None
    data = _require_object(value, path)
    missing = _REFERENCE_KEYS - data.keys()
    unknown = data.keys() - _REFERENCE_KEYS
    if missing:
        raise ValidationError(path, f"missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ValidationError(path, f"unknown fields: {', '.join(sorted(unknown))}")
    messages = data["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValidationError(f"{path}.messages", "must be a non-empty array")
    normalized_messages = [
        _require_string(message, f"{path}.messages[{index}]", max_length=10_000)
        for index, message in enumerate(messages)
    ]
    source = _require_string(data["source"], f"{path}.source", max_length=1_024)
    offset = data["display_offset_seconds"]
    if offset is not None:
        offset = _require_number(offset, f"{path}.display_offset_seconds")
    evidence = _require_string(
        data["offset_evidence"],
        f"{path}.offset_evidence",
        min_length=1,
        max_length=10_000,
    )
    return {
        "messages": normalized_messages,
        "source": source,
        "display_offset_seconds": offset,
        "offset_evidence": evidence,
    }


def validate_label_revision(
    record: Any,
    path: str = "label",
    *,
    known_track_ids: set[str] | None = None,
) -> dict[str, Any]:
    data = _require_object(record, path)
    missing = _LABEL_KEYS - data.keys()
    unknown = data.keys() - _LABEL_KEYS
    if missing:
        raise ValidationError(path, f"missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ValidationError(path, f"unknown fields: {', '.join(sorted(unknown))}")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValidationError(f"{path}.schema_version", "must equal 1")

    revision_id = _require_id(data["revision_id"], f"{path}.revision_id")
    track_id = _require_id(data["track_id"], f"{path}.track_id")
    if known_track_ids is not None and track_id not in known_track_ids:
        raise ValidationError(f"{path}.track_id", "does not exist in candidate manifest")
    reviewer = _require_id(data["reviewer"], f"{path}.reviewer")
    reviewed_at = _require_string(
        data["reviewed_at"], f"{path}.reviewed_at", max_length=64
    )
    try:
        parsed_time = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError(
            f"{path}.reviewed_at", "must be an ISO 8601 date-time"
        ) from exc
    if parsed_time.tzinfo is None:
        raise ValidationError(f"{path}.reviewed_at", "must include a timezone")

    parent = data["parent_revision_id"]
    if parent is not None:
        parent = _require_id(parent, f"{path}.parent_revision_id")
        if parent == revision_id:
            raise ValidationError(
                f"{path}.parent_revision_id", "cannot equal revision_id"
            )

    classification = data["classification"]
    if classification not in CLASSIFICATIONS:
        raise ValidationError(
            f"{path}.classification",
            f"must be one of: {', '.join(CLASSIFICATIONS)}",
        )
    bboxes = data["chat_bboxes_norm"]
    if not isinstance(bboxes, list):
        raise ValidationError(f"{path}.chat_bboxes_norm", "must be an array")
    if len(bboxes) > 8:
        raise ValidationError(
            f"{path}.chat_bboxes_norm", "must contain at most 8 bboxes"
        )
    normalized_bboxes = [
        validate_bbox(bbox, f"{path}.chat_bboxes_norm[{index}]")
        for index, bbox in enumerate(bboxes)
    ]
    if classification in {"stream_chat", "mixed"} and not normalized_bboxes:
        raise ValidationError(
            f"{path}.chat_bboxes_norm",
            "stream_chat and mixed labels require at least one stream-chat bbox",
        )
    if (
        classification
        not in {"stream_chat", "mixed", "uncertain"}
        and normalized_bboxes
    ):
        raise ValidationError(
            f"{path}.chat_bboxes_norm",
            "non-stream-chat labels must not contain stream-chat bboxes",
        )

    temporal = _validate_temporal(data["temporal"], f"{path}.temporal")
    stressors = data["stressors"]
    if not isinstance(stressors, list):
        raise ValidationError(f"{path}.stressors", "must be an array")
    if len(set(stressors)) != len(stressors):
        raise ValidationError(f"{path}.stressors", "must not contain duplicates")
    unknown_stressors = sorted(set(stressors) - set(STRESSORS))
    if unknown_stressors:
        raise ValidationError(
            f"{path}.stressors",
            f"unknown values: {', '.join(unknown_stressors)}",
        )

    reference = _validate_reference(data["reference"], f"{path}.reference")
    notes = _require_string(
        data["notes"], f"{path}.notes", min_length=0, max_length=10_000
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "revision_id": revision_id,
        "track_id": track_id,
        "reviewer": reviewer,
        "reviewed_at": reviewed_at,
        "parent_revision_id": parent,
        "classification": classification,
        "chat_bboxes_norm": normalized_bboxes,
        "temporal": temporal,
        "stressors": list(stressors),
        "reference": reference,
        "notes": notes,
    }


def default_label_payload() -> dict[str, Any]:
    """Return the editable fields used for a new review."""

    return {
        "classification": "uncertain",
        "chat_bboxes_norm": [],
        "temporal": {
            "insertion_edge": "unknown",
            "scroll_direction": "unknown",
            "existing_rows_move": None,
            "geometry_persistent": None,
            "in_place_text_replacement": None,
            "animation_only": None,
            "layout_change": None,
            "layout_change_seconds": None,
        },
        "stressors": [],
        "reference": None,
        "notes": "",
    }
