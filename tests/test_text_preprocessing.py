"""WP-01.1 specifications for review_text.normalization.normalize_text(text: str) -> str.

Fixture checks run independently. The three TestNormalizeText methods should be
red until WP-02 supplies the pure function. Import it inside the tests so its
absence is visible without preventing discovery or fixture validation.
"""

import json
from pathlib import Path
import unittest


FIXTURE = Path(__file__).parent / "fixtures" / "preprocessing_cases.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
VALID_CASES = [case for case in CASES if "input" in case]

# Argument tuples distinguish an omitted argument from an explicit None.
# JSON itself has no portable representation for NaN or bytes.
INVALID_ARGUMENTS = {
    "omitted": (),
    "none": (None,),
    "nan": (float("nan"),),
    "integer": (42,),
    "boolean": (False,),
    "bytes": (b"good movie",),
    "list": (["good", "movie"],),
    "mapping": ({"review": "good movie"},),
}


class TestFixtureContract(unittest.TestCase):
    def test_case_structure_and_consistency(self):
        ids = set()
        outputs = {}
        for case in CASES:
            with self.subTest(case=case.get("id")):
                for field in ("id", "category", "reason"):
                    self.assertIsInstance(case[field], str)
                    self.assertTrue(case[field].strip())
                self.assertNotIn(case["id"], ids)
                ids.add(case["id"])

                common = {"id", "category", "reason"}
                if "invalid_input" in case:
                    self.assertEqual(set(case), common | {"invalid_input", "raises"})
                    self.assertIn(case["invalid_input"], INVALID_ARGUMENTS)
                    self.assertEqual(case["raises"], "TypeError")
                    continue

                self.assertEqual(set(case), common | {"input", "expected"})
                raw, expected = case["input"], case["expected"]
                self.assertIsInstance(raw, str)
                self.assertIsInstance(expected, str)
                self.assertEqual(expected, " ".join(expected.lower().split()))
                self.assertFalse(any(char.isdigit() for char in expected))
                self.assertEqual(outputs.setdefault(raw, expected), expected)

    def test_category_and_invalid_input_coverage(self):
        self.assertEqual(
            {case["category"] for case in CASES},
            {
                "basic", "negation", "contractions", "ordinary_words", "html_urls",
                "numbers_punctuation", "lemmatization", "input_validation",
                "determinism", "parity",
            },
        )
        self.assertCountEqual(
            [case["invalid_input"] for case in CASES if "invalid_input" in case],
            list(INVALID_ARGUMENTS),
        )


class TestNormalizeText(unittest.TestCase):
    def test_normalized_strings(self):
        from review_text.normalization import normalize_text

        for case in VALID_CASES:
            with self.subTest(case=case["id"]):
                actual = normalize_text(case["input"])
                self.assertIsInstance(actual, str)
                self.assertEqual(actual, case["expected"], case["reason"])

    def test_invalid_inputs(self):
        from review_text.normalization import normalize_text

        for case in CASES:
            if "invalid_input" in case:
                with self.subTest(case=case["id"]):
                    args = INVALID_ARGUMENTS[case["invalid_input"]]
                    with self.assertRaises(TypeError, msg=case["reason"]):
                        normalize_text(*args)

    def test_repeatability_with_fixed_resources(self):
        from review_text.normalization import normalize_text

        for case, other in zip(VALID_CASES, reversed(VALID_CASES)):
            with self.subTest(case=case["id"]):
                text = case["input"]
                first = normalize_text(text)
                self.assertEqual(normalize_text(text), first)
                normalize_text(other["input"])
                self.assertEqual(normalize_text(text), first)


if __name__ == "__main__":
    unittest.main()
