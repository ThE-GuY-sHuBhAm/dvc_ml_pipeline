"""WP-03 parity contract for the future per-review adapters.

Proposed public entry points in review_text.adapters:
    normalize_training_review(text: str) -> str
    normalize_serving_review(text: str) -> str

These must be the entry points used by the real training and serving paths.
Both receive raw strings under the same configuration and resource versions.
Compare before dataset row filtering, form validation or vectorization. Valid
strings may normalize to "". Non-string rejection is tested at the pure core.

This test should be red until WP-02 and WP-03 supply these interfaces.
Never import the pipeline, Flask application or model loaders here.
"""

import json
from pathlib import Path
import unittest


FIXTURE = Path(__file__).parent / "fixtures" / "preprocessing_cases.json"


class TestPreprocessingParity(unittest.TestCase):
    def test_adapters_match_core_and_expected_text(self):
        from review_text.adapters import (
            normalize_serving_review,
            normalize_training_review,
        )
        from review_text.normalization import normalize_text

        cases = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
        valid = [case for case in cases if "input" in case]
        self.assertTrue(valid)
        for case in valid:
            with self.subTest(case=case["id"]):
                raw = case["input"]
                core = normalize_text(raw)
                training = normalize_training_review(raw)
                serving = normalize_serving_review(raw)
                self.assertIsInstance(training, str)
                self.assertIsInstance(serving, str)
                self.assertEqual(training, serving)
                self.assertEqual(training, core)
                self.assertEqual(core, case["expected"], case["reason"])


if __name__ == "__main__":
    unittest.main()
