from __future__ import annotations

import unittest

from evaluate_sampler_observations import score_strategy
from paddle_chat_ocr import OcrRow


class SamplerObservationEvaluationTest(unittest.TestCase):
    def test_strategy_uses_only_selected_frames_and_best_visible_match(self) -> None:
        observations = [
            (1.0, [OcrRow("틀린말", 0.9, 0, 0, 10, 10)]),
            (1.5, [OcrRow("정답문장", 0.9, 0, 0, 10, 10)]),
            (2.0, [OcrRow("다른말", 0.9, 0, 0, 10, 10)]),
        ]
        references = [{"timestamp": 1.2, "ground_truth": "정답문장"}]

        missed = score_strategy([1.0], observations, references, 0.25, 0.5)
        matched = score_strategy([1.0, 1.5], observations, references, 0.25, 0.5)

        self.assertEqual(missed["accepted_references"], 0)
        self.assertEqual(matched["accepted_references"], 1)
        self.assertEqual(matched["selected_frames"], 2)

    def test_strategy_normalizes_ocr_spacing_before_matching(self) -> None:
        observations = [
            (1.0, [OcrRow("정답 문장", 0.9, 0, 0, 10, 10)]),
        ]
        references = [{"timestamp": 1.0, "ground_truth": "정답문장"}]

        result = score_strategy([1.0], observations, references, 0.0, 0.0)

        self.assertEqual(result["accepted_references"], 1)


if __name__ == "__main__":
    unittest.main()
