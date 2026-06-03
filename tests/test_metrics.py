import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stt_bench.metrics import calculate_error_rate, normalize_text, score_transcript


class MetricsTest(unittest.TestCase):
    def test_calculates_zero_error_for_identical_tokens(self):
        self.assertEqual(calculate_error_rate(["i", "go"], ["i", "go"]), 0.0)

    def test_calculates_insertions_deletions_and_substitutions(self):
        self.assertAlmostEqual(
            calculate_error_rate(["i", "go", "school"], ["i", "am", "school"]),
            1 / 3,
        )

    def test_normalizes_case_punctuation_and_spacing(self):
        self.assertEqual(normalize_text("  I,   go SCHOOL!! "), "i go school")

    def test_score_keeps_raw_and_normalized_metrics_separate(self):
        score = score_transcript("I go school", "I go to school.")

        self.assertGreater(score["raw_wer"], 0)
        self.assertGreaterEqual(score["normalized_wer"], 0)
        self.assertIn("correction_gap", score)


if __name__ == "__main__":
    unittest.main()
