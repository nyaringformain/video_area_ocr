from __future__ import annotations

import unittest

from benchmark_ocr_scale import summarize


class OcrScaleBenchmarkTest(unittest.TestCase):
    def test_summary_uses_message_and_character_denominators(self) -> None:
        samples = [
            {
                "ground_truth": "가나다",
                "result": {"distance": 0, "cer": 0.0, "rows": ["가나다"]},
            },
            {
                "ground_truth": "라마",
                "result": {"distance": 2, "cer": 1.0, "rows": []},
            },
        ]

        summary = summarize(samples)

        self.assertEqual(summary["character_error_rate"], 0.4)
        self.assertEqual(summary["exact_match_rate"], 0.5)
        self.assertEqual(summary["target_message_recall"], 0.5)
        self.assertEqual(summary["empty_ocr_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
