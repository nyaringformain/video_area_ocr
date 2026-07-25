# Adaptive Chat OCR

이 저장소는 [`ADAPTIVE_OCR_PLAN.md`](ADAPTIVE_OCR_PLAN.md)의 gate를 순서대로
통과하기 위한 새 구현입니다. 현재 범위는 **단계 1: validation corpus**입니다.
실제 라벨 데이터 없이 분류기 성능을 가정하지 않으며, 단계 2 이후 코드는
아직 만들지 않습니다.

현재 제공하는 기능:

- 버전이 고정된 `label_schema.json`
- 불변 `candidate_tracks.jsonl`과 revision 이력을 보존하는 `labels.jsonl`
- 같은 영상이 양쪽에 들어갈 수 없는 deterministic video split
- FFmpeg 기반 2~4초 검수 clip 생성
- 후보 bbox overlay, frame 이동, 라벨 편집을 지원하는 로컬 검수 UI
- schema, bbox, ID, split, class/stressor coverage, 10% 이중 검수 검증
- reviewer 간 class/bbox/시간 속성 disagreement 보고서

## 설치

Python 3.11 이상과 clip 생성을 위한 FFmpeg가 필요합니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

런타임 Python 의존성은 없습니다.

## 빠른 시작

### 1. 빈 corpus 생성

```bash
adaptive-ocr init datasets/chat-region-v1
```

생성 결과:

```text
datasets/chat-region-v1/
├── candidate_tracks.jsonl
├── clips/
├── label_schema.json
├── labels.jsonl
└── qa/
```

### 2. 후보 track 가져오기

입력은 JSONL이며 각 행은 다음 형식입니다.

```json
{"schema_version":1,"track_id":"video-a-001","video_id":"video-a","video_path":"relative/video-a.mkv","start_seconds":120.0,"end_seconds":123.0,"candidate_source":"layout_audit","candidate_bbox_norm":[0.63,0.1,0.34,0.78]}
```

실행 가능한 최소 입력은
[`examples/candidates.example.jsonl`](examples/candidates.example.jsonl)에 있습니다.
`video_path`는 `--video-root` 기준 상대 경로여야 합니다. bbox는
`[x, y, width, height]` 정규화 좌표이고 track 길이는 2~4초여야 합니다.

```bash
adaptive-ocr import-candidates datasets/chat-region-v1 candidates.jsonl
```

### 3. 검수 clip 생성

원본 영상은 읽기만 하며 수정하지 않습니다.
검수 clip은 frame 이동이 정확히 `1/30초`가 되도록 30fps MP4로 정규화됩니다.
경로와 디코딩 오류를 split 동결 전에 발견할 수 있도록 clip을 먼저 만듭니다.

```bash
adaptive-ocr prepare-clips datasets/chat-region-v1 \
  --video-root /mnt/videos-nfs/yt-dlp-downloads
```

모든 clip 생성을 확인한 뒤 영상 단위 split을 한 번만 동결합니다.

```bash
adaptive-ocr split datasets/chat-region-v1 \
  --dataset-version chat-region-v1 \
  --seed fixed-before-review \
  --holdout-fraction 0.2
```

### 4. 실제 corpus manifest 재현

현재 검증 세트 선택은
[`corpus_specs/chat-region-v1.json`](corpus_specs/chat-region-v1.json)에
고정되어 있습니다. 기존 53개 감사 영상과 겹치지 않는 16개 영상에서
300개 후보를 재현하려면 다음을 실행합니다.

```bash
PYTHONPATH=src python scripts/export_stage1_candidates.py validation \
  --spec corpus_specs/chat-region-v1.json \
  --legacy-root /home/ichigocreamsand/Projects/video_area_ocr \
  --video-root /mnt/videos-nfs/yt-dlp-downloads \
  --output candidates.chat-region-v1.jsonl
```

이미 한 번 검토된 기존 8개 실제 변경과 45개 hard negative는 blind
development/holdout에 섞지 않고 별도 회귀 세트로 보존합니다. 실제 변경
시각을 다시 국소화한
[`corpus_specs/layout-regression-v1.json`](corpus_specs/layout-regression-v1.json)
을 사용해 다음처럼 내보냅니다.

```bash
PYTHONPATH=src python scripts/export_stage1_candidates.py regression \
  --audit-dir /home/ichigocreamsand/Projects/video_area_ocr/runs/adaptive_layout_audit_20260724 \
  --transition-spec corpus_specs/layout-regression-v1.json \
  --legacy-root /home/ichigocreamsand/Projects/video_area_ocr \
  --video-root /mnt/videos-nfs/yt-dlp-downloads \
  --output candidates.layout-regression-v1.jsonl
```

### 5. 검수 UI 실행

```bash
adaptive-ocr serve datasets/chat-region-v1
```

표시된 `http://127.0.0.1:8765`를 브라우저에서 열고 reviewer ID를 입력합니다.
후보 bbox는 노란색, 라벨링한 방송 채팅 bbox는 초록색으로 표시됩니다.

### 6. QA

```bash
adaptive-ocr validate datasets/chat-region-v1
adaptive-ocr validate datasets/chat-region-v1 --strict
```

기본 검증은 구조 오류가 있을 때 실패합니다. `--strict`는 계획서의 단계 1
gate(12–16개 영상, 최소 250개 track, class/stressor coverage, 모든 track
검수, 전체 track의 10% 이상 이중 검수 포함)가 하나라도 미완료여도
실패합니다. 보고서는 `qa/dataset_report.json`과
`qa/disagreements.json`에 원자적으로 저장됩니다.

## 보존 규칙

- 후보 manifest는 append-only입니다. 이미 존재하는 `track_id`는 수정하거나
  덮어쓸 수 없습니다.
- 라벨 수정은 이전 행을 바꾸지 않고 새 revision을 추가합니다.
- split seed와 dataset version은 holdout을 보기 전에 고정합니다.
- `uncertain`은 유효한 결론입니다. 합의가 안 되는 라벨을 다수결로 덮지
  않습니다.
- 기존 production output과 원본 영상은 이 도구의 쓰기 대상이 아닙니다.

## 테스트

```bash
python -m unittest discover -s tests -v
```
