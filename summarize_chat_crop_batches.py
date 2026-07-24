#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from validate_chat_crop_frames import write_contact_sheet
from video_chat_ocr import write_json_atomic


def evenly_spaced(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if len(items) <= count:
        return items
    if count == 1:
        return [items[len(items) // 2]]
    return [items[round(index * (len(items) - 1) / (count - 1))] for index in range(count)]


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def summarize_manifest(manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    extensions = manifest["settings"]["extensions"]
    if len(extensions) != 1:
        raise ValueError(f"Expected one extension in {manifest_path}")
    extension = extensions[0].lower().lstrip(".")
    samples = []
    failures = []
    successful_timelines = 0
    intervals = 0
    changed_intervals = 0
    crop_count = 0
    sample_count = 0
    duration_seconds = 0.0

    for entry in manifest["videos"]:
        if entry["status"] == "failed":
            failures.append(
                {
                    "relative_path": entry["relative_path"],
                    "error_type": entry["error_type"],
                    "error_summary": entry["error"].splitlines()[0],
                    "error_chars": len(entry["error"]),
                    "error_truncated": entry.get("error_truncated", False),
                    "output_dir": entry["output_dir"],
                }
            )
            continue

        timeline_path = Path(entry["output_dir"]) / "crop_timeline.json"
        timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
        successful_timelines += 1
        duration_seconds += timeline["duration_seconds"]
        sample_count += len(timeline["samples"])
        intervals += len(timeline["intervals"])
        changed_intervals += sum(interval["changed"] for interval in timeline["intervals"])
        for sample_index, sample in enumerate(timeline["samples"]):
            crop_emitted = sample["crop"] is not None
            crop_count += crop_emitted
            preview_path = Path(entry["output_dir"]) / sample["preview_path"]
            samples.append(
                {
                    "extension": extension,
                    "relative_path": entry["relative_path"],
                    "sample_index": sample_index,
                    "timecode": sample["timecode"],
                    "crop_emitted": crop_emitted,
                    "ocr_box_count": sample["ocr_box_count"],
                    "selected_box_count": sample["selected_box_count"],
                    "preview_path": str(preview_path),
                }
            )

    root = manifest_path.parent
    result = {
        "extension": extension,
        "manifest": str(manifest_path),
        "videos": manifest["total"],
        "completed": manifest["completed"],
        "succeeded": manifest["succeeded"],
        "failed": manifest["failed"],
        "successful_timelines": successful_timelines,
        "samples": sample_count,
        "crops": crop_count,
        "no_crop_samples": sample_count - crop_count,
        "crop_emission_rate": round(crop_count / sample_count, 4) if sample_count else 0.0,
        "intervals": intervals,
        "changed_intervals": changed_intervals,
        "successful_video_duration_seconds": round(duration_seconds, 3),
        "cumulative_processing_seconds": round(
            sum(entry["elapsed_seconds"] for entry in manifest["videos"]),
            3,
        ),
        "artifact_bytes": directory_bytes(root),
        "failures": failures,
    }
    return result, samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Consolidate chat-crop batch manifests and build a review sheet.")
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--contact-sheet", required=True, type=Path)
    args = parser.parse_args()

    groups = []
    all_samples = []
    for value in args.manifests:
        group, samples = summarize_manifest(value.expanduser().resolve())
        groups.append(group)
        all_samples.extend(samples)
    groups.sort(key=lambda group: group["extension"])

    review_samples = []
    for group in groups:
        extension = group["extension"]
        extension_samples = [sample for sample in all_samples if sample["extension"] == extension]
        crop_samples = [sample for sample in extension_samples if sample["crop_emitted"]]
        no_crop_samples = [sample for sample in extension_samples if not sample["crop_emitted"]]
        review_samples.extend(evenly_spaced(crop_samples, 4))
        review_samples.extend(evenly_spaced(no_crop_samples, 2))

    previews = []
    serialized_review = []
    for index, sample in enumerate(review_samples, start=1):
        label = (
            f"{index:02d} {sample['extension'].upper()} "
            f"crop={'yes' if sample['crop_emitted'] else 'no'} "
            f"boxes={sample['ocr_box_count']}"
        )
        previews.append((Path(sample["preview_path"]), label))
        serialized_review.append({**sample, "review_label": label, "manual_verdict": None})

    total_videos = sum(group["videos"] for group in groups)
    total_completed = sum(group["completed"] for group in groups)
    total_succeeded = sum(group["succeeded"] for group in groups)
    total_failed = sum(group["failed"] for group in groups)
    total_samples = sum(group["samples"] for group in groups)
    total_crops = sum(group["crops"] for group in groups)
    summary = {
        "schema_version": 1,
        "sampling": {
            "fractions": [0.25, 0.5, 0.75],
            "refinement_iterations": 0,
            "expected_samples_per_successful_video": 3,
        },
        "totals": {
            "videos": total_videos,
            "completed": total_completed,
            "succeeded": total_succeeded,
            "failed": total_failed,
            "samples": total_samples,
            "crops": total_crops,
            "no_crop_samples": total_samples - total_crops,
            "crop_emission_rate": round(total_crops / total_samples, 4),
            "intervals": sum(group["intervals"] for group in groups),
            "changed_intervals": sum(group["changed_intervals"] for group in groups),
            "successful_video_duration_seconds": round(
                sum(group["successful_video_duration_seconds"] for group in groups),
                3,
            ),
            "cumulative_processing_seconds": round(
                sum(group["cumulative_processing_seconds"] for group in groups),
                3,
            ),
            "artifact_bytes": sum(group["artifact_bytes"] for group in groups),
        },
        "groups": groups,
        "failures": [failure for group in groups for failure in group["failures"]],
        "visual_review": {
            "method": "Evenly spaced within each extension and crop/no-crop stratum.",
            "contact_sheet": str(args.contact_sheet.expanduser().resolve()),
            "samples": serialized_review,
        },
    }
    if total_videos != 406 or total_completed != 406:
        raise ValueError(f"Expected 406 completed videos, got {total_completed}/{total_videos}")
    if total_samples != total_succeeded * 3:
        raise ValueError("Successful timelines do not all contain three samples.")

    write_json_atomic(args.output.expanduser().resolve(), summary)
    write_contact_sheet(previews, args.contact_sheet.expanduser().resolve())
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
