from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from adaptive_ocr.storage import DatasetError, DatasetPaths, load_candidates


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


def resolve_video_path(video_root: Path, relative_path: str) -> Path:
    root = video_root.expanduser().resolve()
    resolved = (root / relative_path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise DatasetError(f"video path escapes video root: {relative_path}") from exc
    return resolved


def prepare_clips(
    paths: DatasetPaths,
    video_root: str | os.PathLike[str],
    *,
    ffmpeg: str = "ffmpeg",
    overwrite: bool = False,
    runner: CommandRunner = subprocess.run,
) -> dict[str, Any]:
    root = Path(video_root)
    candidates = load_candidates(paths)
    paths.clips.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "total": len(candidates),
        "created": 0,
        "skipped": 0,
        "failed": [],
    }

    for candidate in candidates:
        output_path = paths.clips / f"{candidate['track_id']}.mp4"
        if output_path.exists() and not overwrite:
            summary["skipped"] += 1
            continue
        source_path = resolve_video_path(root, candidate["video_path"])
        if not source_path.is_file():
            summary["failed"].append(
                {
                    "track_id": candidate["track_id"],
                    "error": f"video does not exist: {source_path}",
                }
            )
            continue

        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{candidate['track_id']}.",
            suffix=".mp4",
            dir=paths.clips,
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        temporary_path.unlink(missing_ok=True)
        duration = candidate["end_seconds"] - candidate["start_seconds"]
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-abort_on",
            "empty_output",
            "-ss",
            f"{candidate['start_seconds']:.6f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.6f}",
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "fps=30,scale='trunc(min(1280,iw)/2)*2':-2,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            "-y",
            str(temporary_path),
        ]
        try:
            runner(
                command,
                check=True,
                text=True,
                capture_output=True,
            )
            os.replace(temporary_path, output_path)
            summary["created"] += 1
        except (OSError, subprocess.CalledProcessError) as exc:
            temporary_path.unlink(missing_ok=True)
            stderr = getattr(exc, "stderr", "") or ""
            summary["failed"].append(
                {
                    "track_id": candidate["track_id"],
                    "error": (stderr.strip() or str(exc))[-2_000:],
                }
            )
    return summary
