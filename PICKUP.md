# Pickup

## Goal

Rebuild the repository from `ADAPTIVE_OCR_PLAN.md` without reusing the old OCR
implementation. Follow the plan's gates in order and do not claim later stages
before the validation corpus passes stage 1.

## Done

- Preserved `ADAPTIVE_OCR_PLAN.md` and Git history; removed the old OCR,
  evaluation, service, milestone, and test implementation.
- Built the stage-1 `adaptive_ocr` package:
  - versioned label schema and strict semantic validation
  - immutable candidate manifest and append-only label revision history
  - deterministic video-level development/holdout split
  - atomic JSON/JSONL writes
  - real FFmpeg review-clip generation
  - local browser review UI with bbox overlays and frame stepping
  - structural/gate QA and reviewer disagreement reports
- Added packaging, CLI documentation, a candidate example, and regression tests.
- Resolved the mounted-data handoff:
  - selected 16 audit-unseen videos in `corpus_specs/chat-region-v1.json`
  - exported exactly 300 deterministic candidates with all four source types
  - generated and probed 300/300 review clips
  - froze a 13-development / 3-holdout video split before review
  - separated the 53 already-reviewed audit videos into
    `layout-regression-v1`
  - localized all 8 real layout changes to 0.25–0.5 second evidence windows
    and generated 53/53 regression clips

## Verification

- `PYTHONPATH=src python3 -m unittest discover -s tests -v`: 31 passed.
- `node --check src/adaptive_ocr/static/app.js`: passed.
- Editable install in a clean venv and `adaptive-ocr --help`: passed.
- Real FFmpeg `prepare-clips`: 1/1 created, 0 failed.
- Playwright browser smoke:
  reviewer load → MP4 range playback → candidate bbox copy → label edit →
  revision save returned HTTP 201; final console had no errors.

## Blocker / honest boundary

The mounted inputs, candidate manifests, clips, and frozen split are complete.
Stage 1 is now blocked only on semantic review that must not be fabricated:

- label all 300 blind-validation tracks
- add trustworthy reference text and display-offset evidence to an OCR subset
- double-review at least 30 tracks
- resolve or retain reviewer disagreements as `uncertain`

Until those reviews exist, `validate --strict` correctly remains incomplete.
The stage-2 classifier remains intentionally unimplemented.

## Next steps

1. Run `adaptive-ocr serve datasets/chat-region-v1` and complete the first
   semantic review.
2. Independently review at least 30 tracks under a second reviewer ID.
3. Run `adaptive-ocr validate datasets/chat-region-v1 --strict`.
4. Only after a `ready` report, implement and evaluate
   `ChatRegionClassifier.classify(CandidateTrack) -> RegionDecision`.

## Mistakes already paid for

- CSS grid rules overrode the HTML `hidden` attribute; keep the explicit
  `[hidden] { display: none !important; }` rule.
- Bbox width/height used a `min` that was not aligned with the input `step`,
  silently blocking browser form submission. Keep `min=0.001`, `step=0.001`.
- Exact candidate/chat bbox overlap hid one overlay label; candidate uses a
  dashed outline and right-aligned caption.
- In this sandbox, Playwright CLI needs task-local npm/XDG caches and a
  persistent shell because its daemon dies with the parent command sandbox.
- A brand-new Python 3.14 venv did not include setuptools; package installation
  must use normal PEP 517 build isolation rather than `--no-build-isolation`.
- FFmpeg can return success after an out-of-range seek produced no frames; keep
  `-abort_on empty_output` in review-clip generation.
- Previously reviewed legacy regressions cannot be a blind holdout. Keep the
  53-video regression corpus separate from the 16-video validation corpus.
