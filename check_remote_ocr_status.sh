#!/usr/bin/env bash
set -euo pipefail

readonly SSH_TARGET="sunha@192.168.0.50"

ssh \
  -F /dev/null \
  -o BatchMode=yes \
  -o ConnectTimeout=10 \
  -o StrictHostKeyChecking=accept-new \
  "$SSH_TARGET" \
  'bash -s' <<'REMOTE'
set -u

readonly PROJECT_ROOT="/home/sunha/video_area_ocr"

printf 'host=%s\n' "$(hostname)"
printf 'time=%s\n' "$(date --iso-8601=seconds)"

mount_status=$(findmnt -no TARGET,SOURCE,FSTYPE,OPTIONS /mnt/videos-nfs 2>/dev/null || true)
printf 'mount=%s\n' "${mount_status:-not-mounted}"

for shard in 0 1; do
  unit="video-ocr-shard-${shard}.service"
  manifest="${PROJECT_ROOT}/runs/production-shard-${shard}/batch_manifest.json"

  printf '\n[%s]\n' "$unit"
  systemctl --user show "$unit" \
    -p ActiveState \
    -p SubState \
    -p MainPID \
    -p NRestarts

  if [[ -f "$manifest" ]]; then
    python3 - "$manifest" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as manifest_file:
    manifest = json.load(manifest_file)

total = manifest["total"]
completed = manifest["completed"]
percent = completed / total * 100 if total else 0.0
print(
    f"progress={completed}/{total} ({percent:.1f}%) "
    f"succeeded={manifest['succeeded']} failed={manifest['failed']}"
)

if manifest["videos"]:
    last = manifest["videos"][-1]
    print(
        f"last_completed={last['relative_path']} "
        f"status={last['status']} elapsed={last['elapsed_seconds']}s"
    )
PY
  else
    printf 'progress=manifest-missing\n'
  fi

  latest_progress=$(
    journalctl --user -u "$unit" \
      --grep='decoded=' \
      -n 1 \
      --no-pager \
      -o cat 2>/dev/null || true
  )
  if [[ -n "$latest_progress" ]]; then
    printf 'latest=%s\n' "$latest_progress"
  fi
done

printf '\n[gpu]\n'
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi \
    --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
    --format=csv,noheader
else
  printf 'nvidia-smi=not-found\n'
fi
REMOTE
