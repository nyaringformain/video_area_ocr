# 채팅 영역 분류 우선 OCR 파이프라인 계획

> 2026-07-24 preflight 실험과 후속 설계 검토를 반영한 개정본이다.
> 근거 수치와 원시 산출물은
> `runs/adaptive_ocr_preflight_20260724/REPORT.md`에 보존한다.

## 1. 목표와 현재 결정

목표는 406개 영상의 채팅 OCR에서 다음 세 가지를 함께 개선하는 것이다.

- 방송 채팅과 자막·게임 UI·인게임 채팅을 구분해 잘못된 크롭을 줄인다.
- OCR 가능한 실제 채팅의 메시지 recall과 문자 정확도를 높인다.
- 정확도를 해치지 않는 범위에서 OCR 프레임 수와 RunPod 비용을 줄인다.

이 목표를 위해 당장 구현할 주 경로는 다음과 같다.

```text
검증용 track 라벨 세트
  → 시간적 채팅 영역 분류기
  → OCR 오류 원인 분해 및 모델·배율 비교
  → 영상당 기본 크롭 + 고신뢰 변경 flag
  → 고정 4fps end-to-end 기준선
  → 텍스트 삽입 영역 기반 이벤트 샘플러 재실험
  → canary와 점진적 배포
```

현재 결정은 아래와 같다.

- production 기준선은 고정 4fps로 유지한다.
- `IDLE/CALM/ACTIVE/BURST` 4단계 상태 기계는 구현하지 않는다.
- 단순한 전체 크롭 픽셀 변화 기반 이벤트 샘플러도 production에 채택하지
  않는다. 채팅 영역 분류기가 만든 행 삽입 신호로 다시 실험한다.
- 자동 `CropTimeline`의 이진 탐색 정밀화와 복잡한 구간 병합은 구현하지
  않는다. 영상당 기본 크롭 하나와 고신뢰 변경 flag를 우선 사용한다.
- 2.0배 업스케일은 제외한다. 1.0배와 1.5배만 다중 영상에서 비교한다.
- 현재 `PP-OCRv5_server_det + korean_PP-OCRv5_mobile_rec` 조합과 설치 가능한
  한국어 server recognition 후보를 비교한다.
- 기존 원격 production 결과와 manifest는 덮어쓰지 않는다.

이벤트 샘플링은 폐기한 것이 아니라 보류한 것이다. 현재 환경에서 전체
시간의 97.8%가 OCR이므로, 신뢰할 수 있는 이벤트 신호가 생기면 프레임
절감은 여전히 직접적인 비용 절감이 된다.

## 2. 현재 근거와 해석 한계

### 2.1 샘플링 preflight

한 개의 1280×720, 5.6시간 녹화본에서 270초, 정답 메시지 67개를 평가했다.

| 전략 | OCR 프레임 | 메시지 recall | 12fps에서 읽힌 메시지 보존율 |
|---|---:|---:|---:|
| 고정 12fps | 3,240 | 92.54% | 100.00% |
| 고정 4fps | 1,080 | 91.04% | 98.39% |
| 이벤트, mean diff q0.50 | 561 | 88.06% | 95.16% |

집계값만 보면 이벤트 방식은 유망하지만 유형별로는 견고하지 않았다.

- 조용한 구간의 메시지 3개 모두 직접 trigger에 실패했다.
- 그중 2개는 10초 heartbeat가 우연히 근처에 도착해 복구했다.
- 반투명 배경 구간은 10개 이벤트에 trigger 248개가 발생했다.
- 이모트 구간은 19개 이벤트에 trigger 163개가 발생했다.
- Canny edge 차이는 반투명 배경 문제를 해결하지 못했다.

따라서 `변화 프레임 + 0.3초 확인 프레임`만으로 교체하면 안 된다. 반대로
이 한 영상의 67개 표본만으로 “4fps와 12fps가 항상 같다”고 결론 내릴 수도
없다.

### 2.2 OCR preflight

같은 녹화본에서 시간층화한 메시지 100개, 기준 문자 927자를 평가했다.

| 배율 | CER | exact match | target recall | 처리량 |
|---|---:|---:|---:|---:|
| 1.0× | 14.46% | 60% | 81% | 24.04fps |
| 1.5× | 13.70% | 60% | 83% | 13.36fps |
| 2.0× | 14.35% | 60% | 82% | 10.65fps |

1.5배의 +2%p recall은 95% bootstrap 구간이 −3~+7%p라 확정적이지 않고,
처리량은 1.0배의 55.6%다. 2.0배는 품질 이득이 입증되지 않았다.

12fps oracle의 92.54%는 recognizer만의 천장이 아니라 현재 전체 OCR
파이프라인의 관측 천장이다. 누락 5개는 먼저 다음 원인으로 분해해야 한다.

- 정답 채팅이 crop 밖에 있었음
- detector가 텍스트를 찾지 못함
- detector는 찾았지만 recognizer가 틀림
- 표시 시각 또는 정답 정렬 offset이 틀림
- 행 병합, tracker 또는 CER matching이 틀림

server recognition 모델은 세 번째 원인에만 직접 효과가 있다. 오류 분해 없이
모델 이름만 바꾸면 결과를 잘못 해석할 수 있다.

### 2.3 레이아웃 감사

기존 timeline 404개 중 자동 좌/중/우 변경 후보 53개를 수동 검토했다.

| 항목 | 개수 |
|---|---:|
| 실제 방송 채팅 레이아웃 변경 | 8 |
| UI·자막·문서·인게임 채팅 오검출 | 45 |

실제 변경 8개는 전체의 1.98%지만 이는 하한이다. 기존 2~3개 preview 사이의
짧은 `A→B→A`와 탐지기가 계속 같은 잘못된 영역을 고른 경우는 감사 대상에
들어오지 않는다. 이 결과가 확실히 보여주는 것은 정확한 변경 빈도보다
“현재 병목은 timeline 정밀화보다 채팅 영역 분류”라는 점이다.

### 2.4 처리시간

같은 90초 구간의 FFmpeg decode는 4fps 1.63초, 12fps 1.64초,
12fps 160×96 probe 1.66초였다. 출력 프레임 수를 줄여도 전체 프레임
decode 비용은 거의 그대로다. 다만 현재 GPU 실행에서는 270초 중
237.4/242.6초가 OCR이므로 우선 최적화 대상은 OCR 호출 수와 모델이다.

## 3. 검증 데이터가 먼저인 이유

현재 설계의 핵심 의존성은 “어떤 시간적 텍스트 영역이 방송 채팅인가”이다.
단일 프레임의 위치·색·텍스트 개수만으로는 자막과 UI를 안정적으로 구분할
수 없다. 다음 단계들의 입력이 모두 이 판정에 의존한다.

- 세로·가로 crop 계산
- 레이아웃 변경 flag
- 삽입 영역 기반 이벤트 trigger
- 비채팅 OCR 제거

따라서 첫 구현물은 분류기 코드가 아니라 아래 네 산출물이다.

1. `label_schema.json`
2. `candidate_tracks.jsonl`
3. 짧은 로컬 검수 UI
4. 영상 단위로 고정된 `video_splits.json`

분류 규칙이나 임계값을 만들기 전에 이 산출물을 먼저 고정한다.

## 4. 라벨 세트 설계

### 4.1 라벨 단위

기본 단위는 프레임 한 장이 아니라 동일 후보 영역을 추적한 2~4초
`CandidateTrack`이다. 시간적 거동을 판단하기에 부족한 track은
`uncertain`으로 남기고 억지로 확정하지 않는다.

초기 목표는 12~16개 영상, 약 300개 track이다.

- 정상 방송 채팅
- 조용한 단일 메시지
- 빠른 채팅 폭주
- 반투명 overlay와 움직이는 배경
- 애니메이션 이모트·배지
- 자막·게임 UI가 많은 장면
- 인게임 채팅과 방송 채팅이 공존하는 장면
- 문서·브라우저 텍스트
- 실제 레이아웃 전환
- 채팅이 없는 장면

기존 감사의 실제 변경 8건은 고정 regression 사례로, 오검출 45건은 hard
negative로 재사용한다. 이 사례에만 맞춘 규칙이 되지 않도록 무작위
비후보 구간과 기존 탐지기가 전혀 고르지 않은 구간도 포함한다.

### 4.2 주 분류

- `stream_chat`
- `subtitle`
- `game_ui`
- `in_game_chat`
- `document_or_web`
- `mixed`
- `none`
- `uncertain`

`mixed`는 채팅을 포함한다는 이유로 UI까지 합친 큰 crop을 정답으로 만들지
않기 위해 별도 class로 둔다. `mixed`와 복수 채팅 영역은 방송 채팅에
해당하는 bbox를 각각 라벨링한다.

### 4.3 영역과 시간적 속성

모든 bbox는 원본 해상도와 무관하게 `[0, 1]` 정규화 좌표로 저장한다.

- 새 행 삽입 edge: `top`, `bottom`, `left`, `right`, `none`, `unknown`
- 스크롤 방향: `up`, `down`, `left`, `right`, `none`, `mixed`, `unknown`
- 기존 행의 동시 이동 여부
- 행 geometry의 인접 프레임 지속 여부
- 제자리 텍스트 교체 여부
- 애니메이션만 발생했는지 여부
- 레이아웃 변경 여부와 대략적인 변경 시각

스트레스 속성은 복수 선택으로 저장한다.

- `transparent`
- `moving_background`
- `animated_emote`
- `occluded`
- `multiple_text_regions`
- `dense_chat`
- `small_font`

OCR 평가가 가능한 track에는 신뢰할 수 있는 source JSON 또는 수동 전사로
`reference_messages`를 별도 저장한다. 영상별 display offset은 development
split에서만 보정하고 holdout 평가 전에 고정한다.

### 4.4 manifest와 split

`candidate_tracks.jsonl`은 최소 다음 정보를 가진다.

```json
{
  "schema_version": 1,
  "track_id": "stable-id",
  "video_id": "stable-video-id",
  "video_path": "relative/path.mkv",
  "start_seconds": 120.0,
  "end_seconds": 123.0,
  "candidate_source": "layout_audit|detector|random|stress",
  "candidate_bbox_norm": [0.63, 0.10, 0.34, 0.78]
}
```

라벨은 후보 manifest를 덮어쓰지 않고 `labels.jsonl`에 분리한다. 수정 이력과
reviewer를 남기며 원본 clip과 자동 관측치는 불변으로 취급한다.

split은 프레임이나 track이 아니라 영상 단위다.

- 규칙과 임계값을 조정하는 `development`
- 마지막에 한 번만 확인하는 `holdout`

같은 영상의 track은 두 split에 동시에 들어갈 수 없다. 초기 표본이 작으므로
ML용 train/dev/test를 미리 만들지 않는다. 이후 학습 모델이 필요해질 때
영상 수를 늘린 새 dataset version에서 세 split을 만든다.

### 4.5 검수 UI와 라벨 QA

검수 UI는 범용 annotation 제품으로 만들지 않는다. 다음 작업만 지원하면
충분하다.

- 2~4초 clip 재생과 프레임 이동
- 후보 bbox overlay
- class, chat bbox, 시간적 속성, stressor 편집
- `uncertain`과 메모 기록
- 다음 미검수 track 이동
- schema validation 후 원자적 저장

전체의 최소 10%는 두 번 검수해 class와 bbox 불일치 원인을 기록한다.
합의가 안 되는 사례를 강제 다수결하지 않고 `uncertain` 또는 label 지침
수정의 근거로 사용한다.

## 5. Module과 interface

### 5.1 `ChatRegionClassifier`

첫 번째 실제 Module이다. 외부 interface는 하나로 제한한다.

```python
ChatRegionClassifier.classify(track: CandidateTrack) -> RegionDecision
```

`RegionDecision`은 class, confidence, 정규화된 chat bbox 목록, reason code를
반환한다. 행 연결, 삽입 edge 추정, 동시 스크롤 측정, 지속성 계산, animation
제거와 임계값은 Module 구현 안에 숨긴다.

테스트는 라벨링된 `CandidateTrack` fixture를 이 interface에 넣고 observable
결과만 검증한다. 내부 feature 함수마다 별도 공개 interface를 만들지 않는다.

초기 구현은 규칙 기반이다. 규칙 기반이 development와 holdout에서 실패한
오류 유형이 충분히 쌓이기 전에는 학습 모델을 추가하지 않는다.

### 5.2 `LayoutPolicy`

```python
LayoutPolicy.decide(
    decisions: Iterable[RegionDecision]
) -> LayoutDecision
```

`LayoutDecision`은 다음만 노출한다.

- 영상 전체의 기본 crop
- 고신뢰 변경 flag와 근거 시각
- `review_required`

후보 군집화, margin, 이상치 제거는 구현 안에 숨긴다. 변경 flag가 뜬 소수
영상은 사람이 확인해 1~2개의 crop segment를 저장한다. 자동 이진 탐색과
구간 병합은 현재 interface의 전제가 아니다.

### 5.3 프레임 선택 seam

현재 production에는 고정 4fps 구현 하나만 있으므로 추상 `FrameSelector`
계층을 미리 만들지 않는다. 텍스트 이벤트 방식이 검증 단계에 들어가 실제로
두 구현이 생길 때 다음 seam을 만든다.

```python
FrameSelector.select(
    frames: Iterable[ProbeFrame]
) -> Iterable[SelectedFrame]
```

- `Fixed4FrameSelector`
- `TextEventFrameSelector`

`SelectedFrame.reason`은 `fixed`, `trigger`, `confirm`, `heartbeat` 중 하나다.
변화 점수, debounce, cooldown, 확인 프레임과 heartbeat는 이벤트 adapter
구현 안에 숨긴다.

### 5.4 `EventQualityClassifier`

영역 분류기와 raw 채팅 이벤트 품질 분류기를 혼동하지 않는다.

```python
EventQualityClassifier.classify(event: ChatEvent) -> QualityDecision
```

현재 `observation_count >= 2` 중심 규칙은 샘플링 속도가 바뀌면 의미가
달라진다. 새 구현은 다음 증거를 사용한다.

- 첫 관측과 마지막 관측 사이 시간
- 시간 가중 평균 confidence
- 서로 다른 timestamp의 OCR 문자열 합의
- 한글 포함 여부와 유효 문자 길이
- 고신뢰 단발 문장 fallback

raw 결과는 불변으로 두고 clean 결과만 다시 생성할 수 있어야 한다.

## 6. 저장 형식

기존 production output은 보존하고 새 검증 root에 schema version과 설정
hash를 기록한다.

### 6.1 `layout_decision.json`

```json
{
  "schema_version": 1,
  "default_crop": {"x": 800, "y": 70, "w": 440, "h": 570},
  "change_flags": [
    {"seconds": 1842.0, "confidence": 0.96, "reason": "coherent_track_shift"}
  ],
  "review_required": true,
  "review_status": "pending",
  "reviewed_segments": []
}
```

사람이 확인한 영상만 `reviewed_segments`를 채운다. 자동 추정과 수동 결정을
같은 필드에 섞지 않는다.

### 6.2 `sampling_timeline.json`

상태별 fps 구간이 아니라 선택 timestamp와 이유를 저장한다.

```json
{
  "schema_version": 1,
  "probe_fps": 12,
  "selected_frames": [
    {"seconds": 12.0, "reason": "trigger", "score": 0.031},
    {"seconds": 12.3, "reason": "confirm", "score": null}
  ]
}
```

### 6.3 benchmark와 summary

benchmark 결과에는 최소 다음을 기록한다.

- 영상·track·정답 dataset version
- detector와 recognizer의 정확한 model id
- scale, sampling 전략, device와 batch 설정
- decode, probe, detection, recognition wall time
- 평균·최대 RAM과 VRAM
- raw prediction과 message-level alignment
- miss taxonomy
- git commit 또는 source hash와 전체 설정 hash

## 7. 구현 및 검증 단계

각 단계는 앞 단계의 gate를 통과해야 다음 단계로 진행한다. gate를 통과하지
못해 고정 4fps 기준선을 유지하는 것도 유효한 결론이다.

### 단계 0: preflight 보존 — 완료

- 샘플러, OCR 배율, decode, layout 감사 원시 결과 보존
- 실험 보고서와 재현 명령 보존
- 고정 4fps를 비교 기준선으로 명시

검증:

- `runs/adaptive_ocr_preflight_20260724/REPORT.md`의 수치가 원시 JSON과 일치
- 기존 실험 단위 테스트와 전체 회귀 테스트 통과

### 단계 1: validation corpus

1. 12~16개 영상을 유형별로 고른다.
2. 기존 8개 실제 변경과 45개 hard negative를 manifest로 가져온다.
3. 무작위 비후보와 stress 구간을 추가해 약 300개 track을 만든다.
4. schema, 검수 UI, 영상 단위 split을 구현한다.
5. OCR 평가 subset에는 reference text와 영상별 offset 근거를 저장한다.

검증:

- 모든 record가 schema와 bbox 범위를 통과
- 중복 `track_id` 없음
- development/holdout 영상 누수 0건
- 필수 class와 stress 유형 누락 없음
- 최소 10% 이중 검수와 disagreement 보고서 존재

### 단계 2: 시간적 채팅 영역 분류기

규칙 기반 prototype은 다음 순서로 만든다.

1. 인접 프레임의 텍스트 행을 연결한다.
2. 새 행의 삽입 edge를 추정한다.
3. 기존 행의 동시 이동과 방향을 계산한다.
4. 행 지속성과 제자리 교체를 구분한다.
5. animation-only 변화와 움직이는 배경 영향을 제외한다.
6. `mixed`에서는 방송 채팅 bbox만 반환한다.

평가:

- `stream_chat` track precision/recall
- 실제 chat bbox coverage
- 예측 crop의 불필요한 초과 면적
- 비채팅 영역 수락 시간과 오탐/분
- class·stressor·영상별 결과와 영상 macro 평균
- layout change flag recall과 영상별 flag 수

운영 threshold는 development에서 정하고 holdout을 보기 전에 고정한다.
holdout은 오류 수정 때마다 반복해서 열지 않고 dataset version을 올릴 때만
다시 평가한다.

gate:

- 기존 8개 실제 변경 regression을 모두 flag
- 기존 45개 hard negative의 비채팅 수락 시간을 현 탐지기보다 감소
- holdout에서 recall을 낮추지 않으면서 false accept를 줄이는 operating
  point가 존재
- 특정 stress 유형의 실패를 전체 평균으로 숨기지 않음

### 단계 3: OCR 파이프라인 천장과 모델 비교

먼저 현재 12fps 누락 5개를 수동 taxonomy로 분류한다. 그 다음 동일한
다중 영상 OCR reference set에서 아래 조건을 paired 비교한다.

- recognition: 현재 mobile rec / 설치 가능한 한국어 server rec
- scale: 1.0× / 1.5×
- sampling: 12fps / 4fps

2.0×는 다시 실험하지 않는다. 가능한 경우 12fps의 프레임과 raw OCR
관측을 한 번 저장한 뒤 정확히 매 3번째 timestamp를 사용해 4fps를 offline
subsample한다. 소규모 online 4fps smoke로 timestamp와 batch 효과가 같은지
확인한다.

평가:

- target message recall과 CER threshold별 민감도
- 전체 CER, exact match, empty OCR
- 고립·폭주·작은 글꼴·배경 유형별 결과
- detector miss와 recognizer miss의 분리
- 영상별 macro 평균과 paired bootstrap 구간
- OCR fps, wall time, RAM과 VRAM

gate:

- 한 영상의 aggregate가 아니라 다중 영상 macro 결과로 선택
- server rec은 recognizer 오류를 실제로 줄이고 worker 메모리 예산 안에
  들어올 때만 채택
- 1.5×는 paired 품질 이득이 처리량 감소를 정당화할 때만 유지하고,
  그렇지 않으면 1.0× 채택
- 선택한 구성과 고정 4fps/12fps 차이를 holdout에서 한 번 확인

### 단계 4: 최소 레이아웃 정책

1. 분류된 `stream_chat` track에서 영상당 기본 crop 하나를 계산한다.
2. 시간적으로 일관된 이동만 고신뢰 변경 flag로 만든다.
3. flag 영상만 사람이 검토해 필요하면 1~2개 segment를 저장한다.
4. 전체 corpus의 flag 수와 예상 검수 시간을 보고한다.

자동 이진 탐색, 5초 단위 전환 정밀화, 자동 구간 병합은 만들지 않는다.
실제 변경 빈도나 수동 비용이 예상보다 커질 때 별도 설계 대상으로 다시
검토한다.

추출 단계에서 reviewed segment가 있으면 각 crop을 따로 OCR한다.
A와 B의 화면 전체 합집합을 사용하지 않는다. segment가 바뀔 때 tracker를
reset하고 crop-local 정규화 좌표로 추적한 뒤, 직렬화할 때만 원본 좌표로
변환한다.

검증:

- known regression 8건의 변경 flag 누락 0건
- holdout의 새 변경 사례와 false flag를 별도 보고
- 검증 프레임의 채팅 글자 잘림 0건
- 한 OCR 이상치나 `mixed` UI가 crop을 크게 확장하지 않음
- reviewed segment가 실제 FFmpeg crop과 timestamp에 반영됨

### 단계 5: 고정 4fps end-to-end 기준선과 clean-v2

- 단계 3에서 선택한 OCR model과 scale 사용
- 단계 4의 확정 crop 사용
- 고정 4fps 유지
- raw observations와 raw chat 보존
- `EventQualityClassifier`로 `chat.clean.v2.*` 재생성
- 영상별 격리 worker와 `--resume` 유지

검증:

- 기존 production과 동일 영상에서 paired raw/clean 비교
- 빠른 채팅 false negative와 비채팅 false positive를 분리
- OCR 재실행 없이 clean-v2 임계값 변경 가능
- worker 종료 후 RAM과 CUDA 메모리 기준선 복귀
- 중단 후 완료 영상을 건너뛰고 정확히 resume

### 단계 6: 텍스트 이벤트 샘플러 재실험

분류기가 안정된 뒤에만 다음 2×2 probe 실험을 한다.

| probe 해상도 | 변화 영역 |
|---|---|
| 160×96 | 전체 crop |
| 160×96 | 분류된 텍스트 삽입 영역 |
| 320×192 | 전체 crop |
| 320×192 | 분류된 텍스트 삽입 영역 |

첫 prototype은 상태 기계 없이 다음만 사용한다.

- 삽입 영역 또는 텍스트 stack 변화 시 `trigger`
- 약 0.3초 뒤 `confirm`
- 같은 스크롤 animation을 합치는 짧은 debounce/cooldown
- detector miss를 관측하기 위한 5~10초 `heartbeat`

heartbeat가 메시지를 우연히 읽은 경우와 직접 trigger 성공을 분리한다.

평가:

- direct-trigger recall
- confirm과 heartbeat를 포함한 selected-event recall
- trigger precision과 false trigger/분
- 선택 프레임 수와 고정 4fps 대비 절감률
- 최종 message recall
- 조용한 단일 메시지, 폭주, 반투명, 이모트 유형별 결과
- decode/probe/OCR wall time 분리

초기 go/no-go 후보는 다음과 같고 holdout 실행 전에 확정한다.

- 고정 4fps 대비 영상 macro message recall 비열등 한계 1%p 이내
- OCR 프레임 최소 30% 절감
- 조용한 단일 메시지 유형에서 직접 trigger 0건인 영상 없음
- 반투명·이모트 유형에서 프레임 절감이 사라지는 퇴행 없음

실패 원인이 삽입 신호 누락이면 probe·영역 신호를 고친다. 반복 재발화면
debounce나 간단한 hysteresis를 검토한다. 이 분석 없이 4단계 상태 기계를
추가하지 않는다.

### 단계 7: canary와 점진적 배포

1. validation 영상 end-to-end 재현
2. 기존 production과 겹치는 10개 영상 canary
3. raw/clean 품질, flag 검수량, 처리시간, 메모리 비교
4. 새 output root에서 전체 406개 실행
5. 실패 목록과 알려진 손상 영상 별도 처리
6. 결과 inventory와 설정 hash 확인 후 승격 여부 결정

전체 실행 중에도 기존 결과는 삭제하거나 덮어쓰지 않는다.

## 8. 성공 기준

### 데이터와 분류

- 라벨 schema와 영상 단위 split이 재현 가능하다.
- class와 stress 유형별 성능이 모두 보고된다.
- 방송 채팅 bbox coverage와 불필요한 초과 면적을 함께 설명할 수 있다.
- hard negative를 줄이면서 실제 채팅 recall을 유지한다.

### OCR

- 12fps 누락을 detector, recognizer, crop, timing, grouping 원인으로 설명한다.
- mobile/server rec과 1.0×/1.5× 선택을 다중 영상 정확도와 비용으로
  설명한다.
- 4fps/12fps 차이를 한 영상의 67개 표본이 아닌 holdout에서도 확인한다.

### 레이아웃

- 알려진 실제 변경 8건을 모두 flag한다.
- flag가 없는 영상은 기본 crop 하나로 처리한다.
- flag 영상만 검수하는 반자동 흐름의 총 작업량을 산출한다.
- 자동 timeline 정밀화가 필요한지 여부를 실제 검수 비용으로 판단한다.

### 샘플링과 운영

- 이벤트 방식을 채택하려면 고정 4fps 대비 recall gate와 프레임 절감 gate를
  동시에 통과한다.
- decode, probe, detection, recognition 시간을 따로 기록한다.
- 영상별 worker 종료 후 RAM과 CUDA 메모리가 누적되지 않는다.
- 모든 raw 결과와 설정 hash로 clean과 summary를 재생성할 수 있다.

## 9. 주요 위험과 대응

| 위험 | 대응 |
|---|---|
| 같은 영상의 유사 clip이 양쪽 split에 들어감 | 영상 단위 고정 split과 자동 누수 검사 |
| `mixed`가 큰 합집합 crop을 정답으로 만듦 | 방송 채팅 bbox를 별도 라벨링 |
| 기존 8/45 사례에 규칙이 과적합됨 | 무작위 비후보와 unseen holdout 추가 |
| 단일 영상의 4fps 결과를 일반화함 | 다중 영상 paired 평가와 영상 macro 지표 |
| 12fps 실패를 recognizer 실패로 오인함 | 5종 miss taxonomy를 먼저 수동 판정 |
| 반투명 배경·이모트가 probe를 상시 발화 | 삽입 영역 신호와 probe 해상도 2×2 실험 |
| 160×96에서 작은 새 행 변화가 사라짐 | 320×192 조건과 직접 비교 |
| heartbeat 복구가 trigger 성공처럼 보임 | direct와 selected-event recall 분리 |
| server rec이 정확하지만 VRAM/처리량을 초과 | 품질과 worker 자원 gate를 동시에 적용 |
| 영상별 display offset이 결과를 왜곡 | development에서 보정 후 holdout 전에 고정 |
| 레이아웃 감사 1.98%를 실제 빈도로 오해 | 하한으로만 사용하고 random holdout 검사 |
| 전환 합집합이 tracker에 UI를 유입 | crop별 OCR, 전환 시 tracker reset |
| 새 결과가 production과 섞임 | 별도 output root, schema와 설정 hash |

## 10. 산출물 순서와 현재 비목표

산출물은 다음 순서로 만든다.

1. label schema, 후보 track manifest, 검수 UI, 영상 split
2. 시간적 채팅 영역 분류기와 holdout 보고서
3. OCR miss audit와 model/scale/fps 비교 보고서
4. 기본 crop + 변경 flag + 수동 segment 흐름
5. 고정 4fps end-to-end와 clean-v2
6. 텍스트 삽입 영역 기반 이벤트 샘플러 실험
7. canary와 전체 실행 판단

현재 비목표는 다음과 같다.

- 4단계 adaptive fps 상태 기계
- 자동 전환 이진 탐색과 범용 `CropTimeline`
- 2.0× OCR 업스케일
- 근거 없이 도입하는 학습 기반 분류 모델
- 전체 crop 픽셀·edge 차이만으로 동작하는 production 이벤트 trigger
- 기존 production 결과의 덮어쓰기 또는 삭제
