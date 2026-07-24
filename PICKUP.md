# GPU PaddleOCR production batch

## Goal

Extract per-video chat logs from all 406 videos under
`/mnt/videos-nfs/yt-dlp-downloads` on `sunha@192.168.0.50` with PaddleOCR and
the existing crop timelines.

## Current state (2026-07-24 15:43 KST)

- Remote host: `linux02` (`sunha@192.168.0.50`)
- Remote project: `/home/sunha/video_area_ocr`
- Input: `/mnt/videos-nfs/yt-dlp-downloads`
- Outputs:
  - `/home/sunha/video_area_ocr/runs/production-shard-0`
  - `/home/sunha/video_area_ocr/runs/production-shard-1`
- Services:
  - `video-ocr-shard-0.service` (203 videos)
  - `video-ocr-shard-1.service` (203 videos)
- Both services were active with zero restarts after launch.
- Host NFS mount reports `rw`, but both services have
  `ReadOnlyPaths=/mnt/videos-nfs`, verified with a transient user service.
- User lingering is enabled, so the services survive SSH logout.

Both production services were recovered after OOM failures:

- Shard 1 was OOM-killed at 2026-07-23 22:29 KST after reaching a 17.1 GiB
  memory peak and 4.7 GiB swap peak.
- Shard 0 was OOM-killed at 2026-07-24 15:13 KST after reaching a 29.2 GiB
  memory peak and 7.8 GiB swap peak.
- `paddle_chat_ocr.py batch` now launches each video through a separate
  `extract` Python process. This preserves the batch manifest while returning
  PaddleOCR RAM and CUDA allocations to the OS at every video boundary.
- The deployed file SHA-256 is
  `9c833c81c798fa323c0e1d53a910cd1d5070f9fc68a82d58f890222f7829c5aa`.
  The pre-fix remote file is backed up as
  `/home/sunha/video_area_ocr/paddle_chat_ocr.py.bak-20260724-oom-fix`.
- Both units have persistent drop-ins under
  `~/.config/systemd/user/video-ocr-shard-{0,1}.service.d/oom-recovery.conf`
  with `Restart=on-abnormal` and `RestartSec=10s`.
- Both services resumed successfully with isolated worker processes. At
  2026-07-24 15:43 KST, shard 0 was retrying item 20/203 and shard 1 item
  13/203; both had decoded and OCRed their first 240 frames.
- A one-video GPU smoke batch completed 1/1 successfully, and no GPU process
  remained after the worker exited. The relevant local test suites pass
  32/32. Full test discovery still requires local OpenCV (`cv2`).

Production settings are 4 fps, 1.5x crop scale, OCR batch 8, recognition batch
32, `gpu:0`, observations enabled, and `--resume`. The local and remote
`paddle_chat_ocr.py` SHA-256 was
`3c258c6bada3303c0f9186fdbef7c9615ce3048b50d067d1aabd9c559ed63894` at
launch.

## Verification completed

- Current unit-test suite: 27/27 passed with `unittest`.
- Remote runtime: Python 3.12.13, Paddle 3.3.0, PaddleOCR 3.7.0, FFmpeg 8.1.2.
- Paddle sees `gpu:0`.
- Dataset: 406 videos (295 MKV, 86 WebM, 25 MP4).
- 404/406 videos have an exact matching `crop_timeline.json`.
- Both manifests were created with `total: 203` and the intended settings.
- Both workers started their first video and GPU utilization reached 100%.

## Known exceptions

The two videos without crop timelines are damaged H.264 inputs, not ordinary
crop-detection misses:

1. `[24⧸10⧸20🌙] 파피3 켠왕하기 전에 긴장풀기 【🎮파피플레이타임 3】.mkv`
   decodes through about 5,183 seconds and fails from about 5,184 seconds.
2. `[24⧸11⧸24🌙] 일요일잔잔저챗 【💬 저스트 채팅】.mkv`
   decodes through about 10,311.166 seconds and fails from about 10,311.438
   seconds.

The batch isolates per-video failures, so these files must not stop the other
404. Their valid prefixes should be recovered separately after the production
batch, using the right-side 40% crop or a manually fixed crop.

## Replacement files

The user supplied complete MP4 replacements on 2026-07-22. They were copied
without changing the damaged NFS originals to:

- `/home/sunha/video_area_ocr/replacements/[24⧸10⧸20🌙] 파피3 켠왕하기 전에 긴장풀기 【🎮파피플레이타임 3】.mp4`
  - SHA-256: `f4e775c4710f855b589baf01dfa4c72ea30750ecbecb4d9313a282e51d308c2b`
  - Existing damaged MKV is shard 1 position 48/203.
- `/home/sunha/video_area_ocr/replacements/[24⧸11⧸24🌙] 일요일잔잔저챗 【💬 저스트 채팅】.mp4`
  - SHA-256: `c5e00db6b33bcdc91ed14f8fc56cab848513097cb7b5a3c7d7119715cabb2f0f`
  - Existing damaged MKV is shard 0 position 61/203.

Local and remote hashes match. Both replacements passed targeted CUDA decode
checks around the old corruption boundaries. Full-file CUDA decode validation
was still running when this section was first written. Do not overwrite or
delete the damaged originals; process the replacements separately after their
full validation completes.

Replacement crop timelines were generated from the 25%, 50%, and 75% sample
points, and all six previews were visually confirmed to contain the correct
right-side chat area. The remote timeline root is:

`/home/sunha/video_area_ocr/replacement_timelines`

Both remote timeline files have hashes matching their local copies under
`runs/replacements_crop_20260722`.

## Monitor

```bash
ssh -F /dev/null sunha@192.168.0.50 \
  'systemctl --user status video-ocr-shard-{0,1}.service --no-pager'

ssh -F /dev/null sunha@192.168.0.50 \
  'journalctl --user -u video-ocr-shard-0.service -u video-ocr-shard-1.service -n 100 --no-pager'
```

Progress is authoritative in each output root's `batch_manifest.json`.
Completed videos contain `chat.clean.jsonl`, `chat.clean.txt`, raw chat files,
`observations.jsonl.gz`, and `summary.json`.

## Next steps

1. Confirm both services remain active and manifests advance.
2. When both finish, summarize succeeded/failed counts and inspect all failures.
3. Recover the valid prefixes of the two known damaged videos.
4. Produce a final cross-shard inventory of all per-video chat outputs.
