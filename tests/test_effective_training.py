"""Integration tests for the actual WP-08B training entry, using synthetic rows."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import connected_cv
import effective_training as training
import model_contract as bundle
import model_manifest as schema
import pipeline_contract as c
from training_workflow import fingerprint


class EffectiveTraining(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "review": [("bright joy" if i % 2 else "bleak dull") + f" marker{i}" for i in range(60)],
            "sentiment": [i % 2 for i in range(60)], "row_id": np.arange(60),
            "group_id": [fingerprint(["synthetic", i]) for i in range(60)],
        })
        self.frame.loc[2, "review"] = self.frame.loc[0, "review"]
        self.params = dict(n_estimators=2, learning_rate=0.1, cv_folds=5, random_state=42)
        self.features = dict(max_features=1000, ngram_range=[1, 2])
        self.train = self.frame.iloc[:50].copy()
        self.test = self.frame.iloc[50:].copy()
        parts, hashes = {}, {}
        for name, frame, path in (("train", self.train, c.CLEAN_TRAIN),
                                  ("test", self.test, c.CLEAN_TEST)):
            parts[name] = dict(order_sha256=c.order_digest(frame), groups_sha256=c.groups_digest(frame),
                               raw_sha256=fingerprint(name))
            hashes[path.name] = schema.digest(frame.to_csv(index=False, lineterminator="\r\n").encode())
        self.metadata = dict(dataset_kind="synthetic", preprocessing_version="text-v2",
                             source_name="fixture.csv", source_sha256=fingerprint("fixture"),
                             implementation_sha256=c.normalization_hashes(), grouping_version="review-group-v1",
                             nltk_version=schema.runtime_versions()["nltk"], resource_sha256={},
                             split_sha256=fingerprint(parts), partitions=parts, sha256=hashes)
        plan = connected_cv.plan_folds(self.train, train_order_sha256=c.order_digest(self.train))
        self.evidence = dict(grouping=plan.provenance, rows=plan.rows, effective_folds=plan.assignments,
                             source_to_component=plan.source_to_component,
                             historical_assignment_sha256=fingerprint("source-only"))

    def run_fit(self):
        return training.fit_training(self.train, self.metadata, self.params, self.features,
                                     evidence=self.evidence, notify=lambda event, record: None)

    def reject(self):
        with patch.object(training, "new_pipeline") as factory, self.assertRaises(c.ContractError):
            try:
                self.run_fit()
            finally:
                factory.assert_not_called()

    def test_entry_checks_exact_five_folds_and_six_independent_vectorizers(self):
        trained, validation = [], []
        fit = TfidfVectorizer.fit_transform
        transform = TfidfVectorizer.transform

        def capture_fit(vec, texts, *args, **kwargs):
            trained.append((vec, list(texts.index)))
            return fit(vec, texts, *args, **kwargs)

        def capture_transform(vec, texts, *args, **kwargs):
            validation.append((vec, list(texts.index)))
            return transform(vec, texts, *args, **kwargs)

        with patch.object(connected_cv, "checked_training_folds",
                          wraps=connected_cv.checked_training_folds) as validate, \
                patch.object(TfidfVectorizer, "fit_transform", capture_fit), \
                patch.object(TfidfVectorizer, "transform", capture_transform):
            pipeline, pair, receipt = self.run_fit()
        validate.assert_called_once()
        self.assertEqual(len(trained), 6)
        self.assertEqual(len({id(v) for v, _ in trained}), 6)
        self.assertEqual(len(validation), 5)
        for i, ((a, left), (b, right)) in enumerate(zip(trained, validation)):
            self.assertIs(a, b)
            saved = self.evidence["rows"]
            self.assertEqual(left, [r["row_id"] for r in saved if r["validation_fold"] != i])
            self.assertEqual(right, [r["row_id"] for r in saved if r["validation_fold"] == i])
            self.assertTrue(set(left + right).isdisjoint(self.test.index))
            self.assertTrue(set(self.train.loc[left].review).isdisjoint(self.train.loc[right].review))
        self.assertEqual(trained[-1][1], list(self.train.index))
        self.assertIs(pipeline["tfidf"], trained[-1][0])
        self.assertEqual(receipt["effective_grouping"], self.evidence["grouping"])
        self.assertEqual(receipt["cv"]["group_assignment_sha256"],
                         fingerprint(self.evidence["effective_folds"]))
        self.assertEqual(receipt["bundle_training"]["sha256"],
                         {name: schema.digest(blob) for name, blob in pair.items()})

    def test_source_only_assignment_rejected(self):
        self.evidence["effective_folds"] = {
            r["group_id"]: r["validation_fold"] for r in self.evidence["rows"]}
        self.evidence["grouping"]["group_assignment_sha256"] = fingerprint(self.evidence["effective_folds"])
        self.reject()

    def test_changed_mapping_rejected_even_if_upstream_digest_is_updated(self):
        mapping = self.evidence["source_to_component"]
        mapping[self.train.group_id.iloc[0]] = "f" * 64
        self.evidence["grouping"]["source_to_component_sha256"] = fingerprint(mapping)
        self.reject()

    def test_changed_assignment_fingerprint(self):
        self.evidence["grouping"]["group_assignment_sha256"] = "f" * 64
        self.reject()

    def test_changed_row_assignment(self):
        self.evidence["rows"][0]["validation_fold"] = 99
        self.reject()

    def test_outer_membership_rejected(self):
        self.train = self.frame
        self.reject()

    def test_wrong_returned_membership_rejected_before_fit(self):
        folds = [(np.arange(40), np.arange(40, 50))] * 5
        with patch.object(connected_cv, "checked_training_folds",
                          return_value=(folds, self.evidence["grouping"])):
            self.reject()

    def test_failed_fold_does_not_fit_final(self):
        with patch.object(training, "score_pair", side_effect=c.ContractError("fold failure")), \
                patch.object(training, "train_pair", wraps=training.train_pair) as fit:
            with self.assertRaisesRegex(c.ContractError, "fold failure"):
                self.run_fit()
        self.assertEqual(fit.call_count, 1)

    def test_synthetic_evaluation_and_trusted_bundle_roundtrip(self):
        final, _, receipt = self.run_fit()
        metrics, _ = training.score_pair(final, self.test)
        fit = receipt["bundle_training"]
        report = dict(metrics=metrics, positive_label=1, test_order_sha256=c.order_digest(self.test),
                      sha256=fit["sha256"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate"
            built = bundle.create_model_bundle(
                path, classifier=final["classifier"], vectorizer=final["tfidf"],
                training=fit, evaluation=report, created_utc="2026-01-01T00:00:00Z")
            loaded = bundle.load_verified_model_bundle(path, trusted_manifest_sha256=built.manifest_sha256)
            self.assertEqual(loaded.metadata.status, "candidate")
            np.testing.assert_array_equal(final.predict(self.train.review),
                                          loaded.classifier.predict(loaded.vectorizer.transform(self.train.review)))


if __name__ == "__main__":
    unittest.main()
