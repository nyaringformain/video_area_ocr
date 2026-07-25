from __future__ import annotations

from copy import deepcopy
from typing import Any

from adaptive_ocr.models import default_label_payload


def candidate(
    index: int = 0,
    *,
    video_id: str | None = None,
    source: str = "detector",
) -> dict[str, Any]:
    selected_video_id = video_id or f"video-{index:02d}"
    return {
        "schema_version": 1,
        "track_id": f"track-{index:03d}",
        "video_id": selected_video_id,
        "video_path": f"videos/{selected_video_id}.mkv",
        "start_seconds": 10.0 + index * 5,
        "end_seconds": 13.0 + index * 5,
        "candidate_source": source,
        "candidate_bbox_norm": [0.62, 0.08, 0.34, 0.84],
    }


def editable_label(
    classification: str = "uncertain",
    *,
    stressors: list[str] | None = None,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    label = deepcopy(default_label_payload())
    label["classification"] = classification
    label["stressors"] = stressors or []
    label["reference"] = reference
    if classification in {"stream_chat", "mixed"}:
        label["chat_bboxes_norm"] = [[0.64, 0.1, 0.3, 0.8]]
    return label
