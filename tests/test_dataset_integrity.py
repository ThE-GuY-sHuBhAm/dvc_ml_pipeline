"""Synthetic records only. No source dataset, remote or model access."""

import hashlib
import unittest

import pandas as pd

import dataset_integrity as integrity
import pipeline_contract as c
from review_text.normalization import normalize_text
from tests.pipeline_fixtures import LocalPipelineCase, put


def split(frame, fraction=0.2, seed=42):
    return integrity.split_reviews(frame, expected_rows=len(frame), test_size=fraction,
                                   random_state=seed)


def sample():
    rows = [(f"movie {i}", "positive" if i % 2 else "negative") for i in range(80)]
    rows.extend([("Café & tea", "positive")] * 10)
    rows.extend([("Café & tea", "negative"), ("CAFE\u0301 &amp; tea", "negative")])
    rows.extend([("bad<br>ending", "negative"), ("BAD  ending", "negative")])
    return pd.DataFrame(rows, columns=["review", "sentiment"])


class TestIntegrity(unittest.TestCase):
    def test_minimal_fingerprint_and_stable_encoding(self):
        expected = hashlib.sha256("café & director's cut".encode("utf-8")).hexdigest()
        for text in ("Café & director's cut", " CAFE\u0301 &amp;<BR />director’s\tcut ",
                     "caf&eacute;&nbsp;& director&#39;s cut"):
            self.assertEqual(integrity.duplicate_group(text), expected)
        for left, right in (("good!", "good"), ("good", "not good"), ("Part 1", "Part 2")):
            self.assertNotEqual(integrity.duplicate_group(left), integrity.duplicate_group(right))

    def test_model_token_collision_is_not_a_duplicate(self):
        first, second = "I liked Part 1", "I liked Part 2"
        self.assertEqual(normalize_text(first), normalize_text(second))
        self.assertNotEqual(integrity.duplicate_group(first), integrity.duplicate_group(second))

    def test_audit_conflicts_large_groups_and_every_record(self):
        source = sample()
        train, test, audit = split(source)
        self.assertEqual(audit["duplicate_records"], 9)
        self.assertEqual(audit["duplicate_reviews"], 10)
        self.assertEqual(audit["raw_conflicts"], 1)
        group = integrity.duplicate_group("Café & tea")
        self.assertEqual(audit["duplicate_groups"][group], {
            "distinct_reviews": 2, "negative": 2, "positive": 10, "rows": 12,
        })
        self.assertEqual(audit["conflicting_groups"], [group])
        self.assertEqual(audit["large_groups"], [group])
        self.assertEqual(audit["groups"], 82)
        self.assertTrue(set(train.group_id).isdisjoint(test.group_id))
        self.assertEqual(audit["raw_test_rows_in_train"], 0)
        self.assertEqual(audit["group_overlap"], 0)
        self.assertFalse(test.review.isin(train.review).any())
        actual = pd.concat([train, test]).sort_values("row_id")
        self.assertEqual(list(actual.row_id), list(range(len(source))))
        self.assertEqual(list(actual.review), list(source.review))
        self.assertEqual(list(actual.sentiment), list(source.sentiment.map(c.CLASS_MAP)))
        self.assertEqual(audit["class_counts"], {"0": 44, "1": 50})
        self.assertLessEqual(abs(len(test) - len(source) * 0.2), 1)
        for part in (train, test):
            self.assertLessEqual(abs(part.sentiment.sum() - len(part) * 50 / 94), 1)

    def test_seed_repeatability_and_input_reordering(self):
        source = sample()
        train, test, audit = split(source)
        again = split(source)
        pd.testing.assert_frame_equal(train, again[0])
        pd.testing.assert_frame_equal(test, again[1])
        self.assertEqual(audit, again[2])
        self.assertEqual(set(test.group_id), set(split(source.iloc[::-1])[1].group_id))
        self.assertNotEqual(set(test.group_id), set(split(source, seed=7)[1].group_id))

    def test_indivisible_groups_can_change_the_ratio(self):
        rows = [(f"group {i}", i % 2) for i in range(8) for _ in range(3)]
        frame = pd.DataFrame(rows, columns=["review", "sentiment"])
        train, test, audit = split(frame)
        self.assertEqual((len(train), len(test)), (18, 6))
        self.assertLessEqual(abs(len(test) - 4.8), audit["size_tolerance_rows"])
        self.assertEqual(test.sentiment.sum(), 3)
        self.assertTrue(set(train.group_id).isdisjoint(test.group_id))

    def test_rare_class_kept_or_explicit_failure(self):
        frame = sample().iloc[:40].copy()
        frame["sentiment"] = [1, 1] + [0] * 38
        train, test, _ = split(frame)
        self.assertEqual((train.sentiment.sum(), test.sentiment.sum()), (1, 1))
        frame.loc[1, "review"] = frame.loc[0, "review"]
        with self.assertRaisesRegex(c.ContractError, "independent groups"):
            split(frame)

    def test_infeasible_tolerances_fail_without_splitting_a_group(self):
        rows = [(f"group {i}", i % 2) for i in range(4) for _ in range(10)]
        with self.assertRaisesRegex(c.ContractError, "tolerances"):
            split(pd.DataFrame(rows, columns=["review", "sentiment"]))

    def test_schema_class_count_and_missing_values(self):
        source = sample()
        for bad in (source.drop(columns="review"), source.drop(columns="sentiment"),
                    source.assign(sentiment="positive"), source.assign(row_id=0),
                    source.rename(columns={"review": "sentiment"}), source.iloc[:0]):
            with self.subTest(columns=list(bad)), self.assertRaises(c.ContractError):
                split(bad)
        for column, value in (("review", None), ("review", " \t"), ("review", "<br>"),
                              ("review", 12), ("sentiment", None), ("sentiment", ""),
                              ("sentiment", "neutral"), ("sentiment", True), ("sentiment", 2)):
            bad = source.copy()
            bad.at[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(c.ContractError):
                split(bad)
        with self.assertRaisesRegex(c.ContractError, "Expected 50000"):
            integrity.validate_source(source, 50000)


class TestDatasetFiles(LocalPipelineCase):
    def test_split_receipts_and_normalized_collision_diagnostic(self):
        source = self.preprocess_sample()
        split_info = c.read_json(c.SPLIT)
        prep = c.read_json(c.PREPROCESSING)
        self.assertEqual(split_info["params"], {
            "test_size": 0.2, "expected_rows": len(source), "random_state": 42,
        })
        self.assertEqual(split_info["source_sha256"], c.sha256(c.SOURCE))
        self.assertEqual(prep["split_sha256"], c.sha256(c.SPLIT))
        self.assertEqual(prep["source_sha256"], split_info["source_sha256"])
        self.assertEqual(prep["preprocessing_version"], "text-v2")
        normalized = []
        for part, raw, clean in (("train", c.RAW_TRAIN, c.CLEAN_TRAIN),
                                 ("test", c.RAW_TEST, c.CLEAN_TEST)):
            before = c.read_reviews(raw, part, split_info)
            after = c.read_reviews(clean, part, prep)
            self.assertEqual(before.review.tolist(), source.review.iloc[before.row_id].tolist())
            self.assertEqual(c.order_digest(before), c.order_digest(after))
            normalized.append(after)
        train, test = normalized
        self.assertEqual(len(train) + len(test), len(source))
        self.assertEqual(train.review.eq("").sum() + test.review.eq("").sum(), 1)
        self.assertGreater(prep["normalized_test_rows_in_train"], 0)
        self.assertEqual(prep["normalized_test_rows_in_train"], test.review.isin(train.review).sum())

    def test_bad_input_does_not_pass_to_next_stage(self):
        put(c.SOURCE, b"review,review,sentiment\nsample,sample,1\n")
        with self.assertRaisesRegex(c.ContractError, "Duplicate source column"):
            self.ingest.main()
        self.assertFalse(c.SPLIT.exists())
        self.ingest_sample()
        put(c.RAW_TRAIN, c.RAW_TRAIN.read_bytes() + b"\n")
        with self.assertRaisesRegex(c.ContractError, "checksum"):
            self.prep.main()
        self.assertFalse(c.PREPROCESSING.exists())


if __name__ == "__main__":
    unittest.main()
