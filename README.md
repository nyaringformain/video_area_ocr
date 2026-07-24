# Video Chat OCR

인터넷 방송 녹화본에서 채팅창 후보 영역을 로컬 OCR로 찾는 작은 CLI입니다.

현재 구현 범위:

- 영상에서 30분 간격으로 샘플 프레임 추출
- 샘플 프레임 전체를 EasyOCR로 text detection
- 글자 박스가 몰린 세로 영역을 채팅창 후보로 추정
- 인접 샘플 사이 crop 위치가 바뀌면 그 구간 중간을 추가 탐색
- `crop_timeline.json`과 확인용 preview 이미지를 저장

## Ubuntu/Debian 설치

CPU 서버 기준입니다.

```bash
sudo apt update
sudo apt install -y ffmpeg python3-venv python3-pip

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# CPU 전용 PyTorch를 먼저 설치하면 불필요한 CUDA wheel 다운로드를 피하기 쉽습니다.
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt

# CPU에서 채팅 문자 인식 정확도를 우선하면 PaddleOCR도 설치
pip install -r requirements-paddle.txt
```

GPU 서버에서는 CPU용 Paddle을 설치하지 않고 CUDA 버전에 맞는 wheel을 사용하세요. CUDA 12.9 기준:

```bash
pip install -r requirements-paddle-gpu.txt
```

EasyOCR도 GPU로 돌릴 경우에는 서버 CUDA 버전에 맞는 PyTorch를 별도로 설치하세요.

EasyOCR와 PaddleOCR는 첫 실행 때 모델 파일을 다운로드합니다. 운영 서버가 외부 네트워크에 막혀 있다면, 네트워크가 되는 환경에서 한 번 실행해 모델 캐시를 준비한 뒤 서버로 옮기는 방식이 필요합니다.

## 사용법

```bash
source .venv/bin/activate

python video_chat_ocr.py detect /path/to/input.mp4 \
  --output runs/input \
  --sample-interval-minutes 30 \
  --min-refine-minutes 5 \
  --langs ko en
```

결과:

- `runs/input/crop_timeline.json`: 시간별 crop 후보와 변화 구간
- `runs/input/frames/`: OCR에 사용한 샘플 프레임
- `runs/input/previews/`: 추정된 영역을 그린 확인 이미지

preview 색상:

- 초록색: 실제 crop 후보
- 파란색: 위치 변화 판단에 쓰는 세로 layout 후보
- 노란색: 후보 영역에 포함된 OCR text box

## 위치 변화 탐색 방식

기본 흐름은 다음과 같습니다.

1. `0분, 30분, 60분...`처럼 먼저 넓게 샘플링합니다.
2. 각 샘플에서 채팅창 후보 영역을 찾습니다.
3. 인접한 두 샘플의 후보 영역이 크게 다르면 중간 시점을 추가로 검사합니다.
4. 구간 길이가 `--min-refine-minutes` 이하가 되거나 후보 영역이 안정될 때까지 반복합니다.

예를 들어 30분과 60분의 위치가 다르면 45분을 검사하고, 30분과 45분도 다르면 37분 30초를 다시 검사합니다.

## 자주 조정할 옵션

```bash
# 작은 글씨가 잘 안 잡히면 확대해서 OCR
--ocr-scale 1.5

# 변화 탐색을 더 촘촘하게
--min-refine-minutes 2

# 검출이 너무 민감하면 위치 변화 기준 완화
--change-iou-threshold 0.55
--change-center-shift-frac 0.08

# OCR 잡음이 많으면 confidence 기준 상향
--min-confidence 0.35

# 채팅창이 아주 좁거나 넓으면 후보 window 폭 조정
--window-fracs 0.15,0.22,0.30,0.40
```

## 영상별 채팅 추출 (PaddleOCR GPU)

`paddle_chat_ocr.py`는 EasyOCR를 사용하지 않고 PaddleOCR의
`PP-OCRv5_server_det` + `korean_PP-OCRv5_mobile_rec` 조합으로 채팅을
인식합니다. 같은 줄의 반복 프레임, 스크롤, 일시적인 OCR 누락과 인식
변형을 시간축에서 합쳐 영상별 채팅 로그를 만듭니다.

영상 하나를 처리할 때:

```bash
python paddle_chat_ocr.py extract /path/to/video.mkv \
  --output runs/video.mkv.ocr \
  --crop-timeline runs/video.mkv.ocr/crop_timeline.json \
  --fps 4 \
  --scale 1.5 \
  --device gpu:0
```

기존 crop 타임라인을 사용해 디렉터리 전체를 처리할 때:

```bash
python paddle_chat_ocr.py batch /path/to/videos \
  --output runs/paddle-batch \
  --timeline-root runs/crop-detection \
  --fps 4 \
  --scale 1.5 \
  --device gpu:0 \
  --resume
```

`--timeline-root`에서 해당 영상의 타임라인을 찾지 못하면 영상 오른쪽 40%를
사용합니다. 정확도가 중요하면 누락 영상에는 `--crop`을 직접 지정하거나 crop
탐지를 먼저 보완하세요.

장기 배치를 같은 GPU의 두 프로세스로 나누려면 서로 다른 출력 디렉터리를
사용합니다. shard는 정렬된 영상 목록을 교차 분할하므로 서로 겹치지 않습니다.

```bash
python paddle_chat_ocr.py batch /path/to/videos -o runs/paddle-shard-0 \
  --timeline-root runs/crop-detection --shard-count 2 --shard-index 0 --resume

python paddle_chat_ocr.py batch /path/to/videos -o runs/paddle-shard-1 \
  --timeline-root runs/crop-detection --shard-count 2 --shard-index 1 --resume
```

영상별 출력:

- `chat.clean.txt`, `chat.clean.jsonl`: 반복 관측과 신뢰도 기준을 통과한 정리본
- `chat.txt`, `chat.jsonl`: 저신뢰 후보까지 보존한 원시 채팅 이벤트
- `observations.jsonl.gz`: 프레임별 PaddleOCR 결과. GPU OCR 없이 추적 규칙을 다시 적용할 때 사용
- `summary.json`: crop, 설정, 이벤트 수, 처리 속도

저장된 관측치를 다시 조립할 때:

```bash
python paddle_chat_ocr.py reconcile \
  runs/video.mkv.ocr/observations.jsonl.gz
```

## JSON 원문 기준 OCR 평가

치지직 채팅 JSON 청크가 함께 있으면 `evaluate_ocr.py`로 OCR 결과의 문자 오류율(CER)을 측정할 수 있습니다. 영역 탐지는 가벼운 EasyOCR를 사용하고, 최종 채팅 인식은 정확도가 더 높았던 PaddleOCR를 권장합니다.

```bash
python evaluate_ocr.py \
  source_full_720p60.ts 't_*.json.gz' \
  --output runs/ocr_eval \
  --crop 0,0,400,240 \
  --start-seconds 600 \
  --interval-minutes 30 \
  --display-offset-seconds 5 \
  --engine paddleocr \
  --preprocess none \
  --scales 1.5 \
  --gpu
```

각 구간에서 다음 메시지와 6초 이상 떨어진 문자 메시지를 고르고, OCR 결과 중 가장 가까운 1~2줄을 JSON 원문과 비교합니다. `evaluation.json`에는 배율별 CER, 문자 정확도, 완전 일치율과 표본별 비교 결과가 저장됩니다.

`--crop`, `--start-seconds`, `--display-offset-seconds`는 영상마다 달라질 수 있습니다. 특히 JSON의 `playerMessageTime`과 실제 영상 프레임 사이 지연은 표본 crop에서 기준 메시지가 보이는지 확인한 뒤 고정해야 합니다.

현재 테스트 영상의 별도 검증 표본 11개에서는 PaddleOCR 1.5배가 문자 정확도 97.4%(CER 2.6%)였고, 같은 표본의 EasyOCR 2배는 75.6%(CER 24.4%)였습니다. PaddleOCR는 CPU에서 더 느리므로 전체 프레임 탐색보다는 확정된 crop의 최종 인식에 사용하는 편이 적합합니다.

`--gpu`와 `--cpu`를 생략하면 접근 가능한 CUDA 장치가 있을 때 GPU를 자동 선택합니다. 실행 결과 JSON의 `device` 필드에서 실제 선택된 장치를 확인할 수 있습니다.

전체 시간대를 층화 무작위 표본으로 검사하려면:

```bash
python evaluate_ocr.py \
  source_full_720p60.ts 't_*.json.gz' \
  --output runs/ocr_eval_random_300_gpu \
  --crop 0,0,400,240 \
  --selection stratified-random \
  --sample-count 300 \
  --stratum-minutes 30 \
  --random-seed 42 \
  --min-gap-seconds 6 \
  --display-offset-seconds 5 \
  --engine paddleocr \
  --preprocess none \
  --scales 1.5 \
  --gpu
```

이 표본 방식은 영상 전체 시간대를 고르게 덮지만, 화면 동기화를 위해 다음 메시지까지 6초 이상 여유가 있는 문자 메시지만 모집단에 포함합니다. 빠른 채팅 폭발 구간과 이모티콘 전용 메시지는 별도 평가가 필요합니다.

평가기는 각 crop을 다음 세 화면 유형으로도 분류합니다. `summaries`의 최상위 값은 항상 모든 선택 표본을 포함한 운영 기준(`scope: raw_all_selected_samples`)이고, 휴리스틱 제외 결과는 `diagnostic_slices`에 별도로 기록합니다.

- `loading_or_waiting`: Canny edge 비율이 0.01 미만이고 HSV 평균 채도가 150을 넘는 화면
- `debug_overlay`: OCR 행에 Minecraft F3 HUD의 `Facing`과 `Towards`가 함께 검출된 화면
- `normal`: 위 두 조건에 해당하지 않는 화면

현재 300개 표본에서 이 규칙은 수동 판독한 로딩/대기 7개와 F3 HUD 9개를 모두 같은 인덱스로 분류했습니다. 전체 문자 정확도는 89.58%, 로딩/대기 제외 시 91.24%, 로딩/대기와 F3 HUD를 모두 제외하면 94.84%였습니다. 다만 같은 영상에서 정한 휴리스틱이므로 다른 해상도, crop, 게임, 로딩 화면에 그대로 일반화된다고 가정하면 안 됩니다.

## 채팅 폭발 구간 평가

빠른 채팅 구간에서 한 프레임의 여러 메시지를 함께 평가하려면 `burst` selection을 사용합니다.

```bash
python evaluate_ocr.py \
  source_full_720p60.ts 't_*.json.gz' \
  --output runs/ocr_eval_burst_gpu \
  --crop 0,0,400,240 \
  --selection burst \
  --burst-window-seconds 5 \
  --burst-min-messages 4 \
  --burst-max-messages 5 \
  --stratum-minutes 30 \
  --display-offset-seconds 5 \
  --engine paddleocr \
  --preprocess none \
  --scales 1.5 \
  --gpu
```

기본 규칙은 `(anchor-5초, anchor]` 구간에 채팅 이벤트가 4개 이상인 시점 중 서로 겹치지 않는 최대 개수의 window를 시간순 greedy로 고릅니다. 이모트 전용 이벤트도 burst 밀도에는 포함하지만, OCR 정답에는 정규화 후 텍스트가 남는 최신 메시지만 최대 5개 포함합니다.

현재 JSON에서는 조건을 만족하는 anchor 802개에서 비중복 window 290개가 선택됩니다. 선택 window에는 원시 이벤트 1,188개, 정규화된 텍스트 이벤트 1,154개, 실제 점수 대상 1,144개가 있으며, 비텍스트 이벤트는 34개입니다. 최대 5개 제한으로 7개 window의 텍스트 10개가 점수 대상에서 제외되고, 비텍스트 이벤트 때문에 점수 대상이 4개보다 적은 window는 29개입니다. 이 모집단 정보는 결과의 `burst_selection`에도 저장됩니다.

여러 정답 메시지와 OCR 행은 화면 순서를 보존하면서 일대일로 맞추며, 긴 메시지는 인접한 OCR 두 행까지 사용할 수 있습니다. `character_error_rate`는 점수 대상 메시지의 인식 오류와 누락을 측정하고, unmatched OCR 행의 문자는 CER 분자에 넣지 않습니다. 메시지 단위 평가는 `target_message_recall`과 `reference_window_alignment_precision`으로 나눠 기록합니다.

`reference_window_alignment_precision`은 의미론적 채팅 precision이 아닙니다. 화면에는 5초 window보다 오래된 정상 채팅이 남아 있을 수 있고, 그런 행도 현재 reference 밖이므로 unmatched prediction으로 집계됩니다. 실제 CPU 스모크에서도 4개 target 메시지는 모두 정확히 맞았지만 이전 정상 채팅 1행이 이 이유로 unmatched 처리됐습니다. 따라서 이 값은 window 정렬 진단으로만 해석해야 합니다.

`exact_match_rate`와 `target_message_recall`의 분모는 frame이 아니라 점수 대상 메시지입니다. Recall은 순서를 보존하는 oracle alignment에서 개별 CER가 30% 이하인 메시지 비율이므로, 한 글자 메시지는 한 글자만 틀려도 실패합니다. `one_minus_character_error_rate`도 unmatched OCR 행을 포함한 end-to-end transcription accuracy가 아니므로 일반적인 “문자 정확도”로 바꿔 부르면 안 됩니다.

`runs/ocr_eval_burst_smoke_cpu/summary_12.json`은 12개 30분 구간에서 가장 이른 window 한 개씩만 실행한 CPU 통합 스모크입니다. 비무작위 12개로 전체 290개 window의 정확도를 추정하거나 신뢰구간을 만들 수 없습니다.

## 현재 burst GPU 전수 결과

290개 window를 모두 실행한 결과는 `runs/ocr_eval_burst_gpu/evaluation.json`에 있습니다. 독립 재계산과 세부 진단은 같은 디렉터리의 `analysis_summary.json`과 `validation_report.md`에 저장했습니다.

사전에 보정했던 `+5초`를 primary 기준으로 사용하면:

| 범위 | frame | target 메시지 | CER | 1-CER | exact | target recall |
|---|---:|---:|---:|---:|---:|---:|
| Raw primary | 290 | 1,144 | 22.43% | 77.57% | 59.79% | 72.47% |
| 로딩 휴리스틱 제외 | 286 | 1,127 | 20.66% | 79.34% | 60.69% | 73.56% |
| 로딩 + F3 휴리스틱 제외 | 283 | 1,114 | 19.99% | 80.01% | 61.40% | 74.33% |

정상 화면에서도 5초 안의 원시 이벤트가 4개인 window는 1-CER 81.36%, target recall 75.85%였지만, 5개인 window는 59.49%와 51.02%, 6개 이상은 59.74%와 60.00%였습니다. 표본 수가 각각 267/10/6개로 불균형하지만, 하이라이트에 중요한 고밀도 채팅 구간이 현재 파이프라인의 약점이라는 방향은 분명합니다.

고정 display offset 민감도는 다음과 같습니다.

| Offset | CER | 1-CER | exact | target recall |
|---:|---:|---:|---:|---:|
| +3초 | 45.59% | 54.41% | 43.44% | 51.22% |
| +4초 | 21.05% | 78.95% | 63.99% | 75.44% |
| +5초 | 22.43% | 77.57% | 59.79% | 72.47% |

`+4초`가 같은 데이터에서는 가장 좋지만, 290개 중 114개 frame만 개선되고 84개는 악화됐습니다. 아래 calibration 후속 검증에서 전역 offset과 시간층별 offset을 분리해 확인했습니다.

### Display offset calibration 결과

별도 300개 층화 무작위 고립 메시지를 calibration set으로 사용해 `+3/+4/+5초`를 paired 비교했습니다. 전체 CER는 각각 92.98%, 14.81%, 10.42%로 고립 메시지는 `+5초`를 선호했습니다. 그러나 calibration target과 겹치는 burst window 15개를 제외한 275개에서 이 시간대별 보정은 1-CER 77.95%, target recall 72.65%였고, 같은 window의 고정 `+4초` 78.48%, 75.05%보다 낮았습니다. 고립 메시지의 표시 완료 시점은 burst window 정렬을 대표하지 못합니다.

같은 290개 burst를 30분 시간층별 5-fold로 나누어 각 window를 자신이 포함되지 않은 fold에서만 평가한 결과도 시간대별 보정의 실질 이득을 뒷받침하지 않았습니다.

| Out-of-fold 방식 | 1-CER | exact | target recall |
|---|---:|---:|---:|
| 전역 offset 선택 | 78.95% | 63.99% | 75.44% |
| 시간층별 offset 선택 | 78.99% | 62.94% | 74.83% |

seed 42에서는 전역 선택 5개 fold 모두 `+4초`였고, 시간층별 방식은 12개 층 중 5개 층에서 fold에 따라 `+4/+5초`가 바뀌었습니다. 100개 split seed를 반복하면 시간층별 방식은 문자 거리에서 74회 개선되어 평균 1-CER가 0.44%p 높았지만, exact는 평균 0.56%p, recall은 0.32%p 낮았습니다. 지표 간 tradeoff와 split 민감도가 있으므로 시간층별 보정은 채택하지 않고, 이 녹화본의 burst 분석에는 전역 `+4초`를 더 단순한 운영값으로 사용합니다. 기존 `+5초` 전수 결과는 사전 보정값으로 계산한 역사적 primary이므로 덮어쓰지 않습니다. 이 결론도 같은 녹화본 안의 retrospective validation이며 다른 영상으로 일반화할 수 없습니다.

재현 스크립트와 결과는 `calibrate_display_offset.py`, `runs/ocr_eval_burst_gpu/calibrated_offset_analysis.json`에 있습니다.
