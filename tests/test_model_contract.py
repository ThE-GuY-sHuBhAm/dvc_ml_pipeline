"""Synthetic WP-06 fixtures. No dataset, registry, or historical pickle access."""

import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import stat
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from dataset_integrity import split_reviews
import model_contract as bundle
import model_manifest as schema
from model_manifest import BundleError, MANIFEST, MODEL, REPORT, VECTORIZER, canonical, digest
from pipeline_contract import order_digest
from review_text.adapters import normalize_for_model, normalize_training_review
from review_text.version import PREPROCESSING_VERSION
from sparse_features import vocabulary_digest
from tests.pipeline_fixtures import ROOT, module


def synthetic_reviews():
    rows = []
    for i in range(12):
        for label, text in enumerate(("dull boring plot", "wonderful lively story")):
            marker = "title" + chr(97 + i) + ("x" if label else "y")
            rows.append((f"{text} {marker}", label))
    rows.extend(rows[:6])  # exact duplicates deliberately kept
    source = pd.DataFrame(rows, columns=["review", "sentiment"])
    train, test, audit = split_reviews(source, expected_rows=len(source), test_size=0.2,
                                       random_state=42)
    dataset = {
        "kind": "synthetic", "source_sha256": digest(source.to_csv(index=False).encode()),
        "split_sha256": digest(canonical(audit)), "train_order_sha256": order_digest(train),
        "test_order_sha256": order_digest(test),
    }
    return train, test, dataset


def synthetic_fit():
    train, test, dataset = synthetic_reviews()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=100)
    matrix = vec.fit_transform(train.review.map(normalize_training_review))
    if not sparse.isspmatrix_csr(matrix):
        raise AssertionError("Expected CSR training input")
    model = GradientBoostingClassifier(n_estimators=3, max_depth=1, random_state=42)
    model.fit(matrix, train.sentiment.to_numpy())
    source = {"git_revision": subprocess.check_output(
        ["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip(), "dirty": bool(subprocess.check_output(
        ["git", "--no-optional-locks", "status", "--porcelain", "-uno"], cwd=ROOT
    ))}
    training = {
        "preprocessing_version": PREPROCESSING_VERSION, "environment": schema.runtime_versions(),
        "source": source, "dataset": dataset,
        "features": {"format": "csr", "dtype": "float64", "count": matrix.shape[1],
                     "vocabulary_sha256": vocabulary_digest(vec)},
        "sha256": {MODEL: digest(pickle.dumps(model, protocol=4)),
                   VECTORIZER: digest(pickle.dumps(vec, protocol=4))},
    }
    holdout = vec.transform(test.review.map(normalize_training_review))
    if not sparse.isspmatrix_csr(holdout):
        raise AssertionError("Expected CSR holdout")
    metrics, predictions = module("models/model_evaluation.py").evaluate_model(
        model, holdout, test.sentiment.to_numpy()
    )
    report = {"metrics": metrics, "test_order_sha256": order_digest(test),
              "positive_label": 1, "sha256": dict(training["sha256"])}
    return (dict(classifier=model, vectorizer=vec, training=training, evaluation=report,
                 created_utc="2026-01-02T03:04:05Z"), test, predictions)


class TestModelContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs, cls.test_frame, cls.predictions = synthetic_fit()

    def setUp(self):
        tmp = TemporaryDirectory(prefix="synthetic-wp06-")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.path = self.base / "synthetic-candidate"
        self.created = bundle.create_model_bundle(self.path, **self.inputs)
        self.pin = self.created.manifest_sha256
        self.info = copy.deepcopy(self.created.manifest)

    def rewrite(self, info):
        # Simulate an independently pinned but internally inconsistent candidate.
        info["release_id"] = schema.release_id(info)
        data = canonical(info)
        (self.path / MANIFEST).write_bytes(data)
        return digest(data)

    def rejected_before_pickle(self, pin, *, path=None, **kwargs):
        with patch.object(pickle, "loads") as loads, patch.object(pickle, "load") as load:
            with self.assertRaises(BundleError):
                bundle.load_verified_model_bundle(
                    path or self.path, trusted_manifest_sha256=pin, **kwargs
                )
            loads.assert_not_called()
            load.assert_not_called()

    def test_deterministic_identity_and_safe_metadata(self):
        raw = (self.path / MANIFEST).read_bytes()
        self.assertEqual(self.pin, sha256(raw).hexdigest())
        payload = json.loads(raw)
        release_id = payload.pop("release_id")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()
        self.assertEqual(release_id, "sha256:" + sha256(encoded).hexdigest())
        with patch.object(pickle, "loads") as loads:
            safe = bundle.get_model_release_metadata(self.path, trusted_manifest_sha256=self.pin)
            loads.assert_not_called()
        self.assertEqual(safe, self.created)
        self.assertEqual(safe.status, "candidate")
        self.assertEqual(safe.manifest["preprocessing_version"], "text-v2")
        self.assertEqual(safe.manifest["dataset"]["kind"], "synthetic")
        self.assertEqual(safe.manifest["environment"], schema.runtime_versions())
        for name in (MODEL, VECTORIZER, REPORT):
            self.assertEqual(safe.manifest["sha256"][name], digest((self.path / name).read_bytes()))
        second = bundle.create_model_bundle(self.base / "second", **self.inputs)
        self.assertEqual(second, self.created)

    def test_rebuilding_from_the_same_seeded_synthetic_inputs(self):
        second_inputs, _, predictions = synthetic_fit()
        second = bundle.create_model_bundle(self.base / "rebuild", **second_inputs)
        self.assertEqual(second.manifest_sha256, self.pin)
        self.assertEqual(second.manifest["release_id"], self.info["release_id"])
        np.testing.assert_array_equal(predictions, self.predictions)

    def test_sparse_smoke_and_verified_inference(self):
        verified = bundle.load_verified_model_bundle(self.path, trusted_manifest_sha256=self.pin)
        self.assertEqual(verified.metadata, self.created)
        self.assertEqual(bundle.validate_model_bundle(
            self.path, trusted_manifest_sha256=self.pin), self.created)
        reviews = [normalize_for_model(text, model_metadata=verified.metadata.manifest)
                   for text in self.test_frame.review]
        matrix = verified.vectorizer.transform(reviews)
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        self.assertEqual(matrix.shape[1], verified.classifier.n_features_in_)
        self.assertEqual(vocabulary_digest(verified.vectorizer),
                         self.info["features"]["vocabulary_sha256"])
        np.testing.assert_array_equal(verified.classifier.predict(matrix), self.predictions)
        self.assertEqual(verified.classifier.classes_.tolist(), [0, 1])
        np.testing.assert_array_equal(verified.classifier.predict_proba(matrix),
                                      self.inputs["classifier"].predict_proba(matrix))

    def test_missing_or_incorrect_trust_pin(self):
        for pin in (None, "", self.info["release_id"], "0" * 64, "z" * 64, 42):
            with self.subTest(pin=pin):
                self.rejected_before_pickle(pin)
        self.rejected_before_pickle(self.pin, approved_manifest_sha256="0" * 64)
        with self.assertRaises(BundleError):
            bundle.get_model_release_metadata(self.path)

    def test_tampering_every_file_prevents_both_loads(self):
        for name in (MODEL, VECTORIZER, MANIFEST, REPORT):
            path = self.path / name
            original = path.read_bytes()
            with self.subTest(name=name):
                path.write_bytes(original + b"!")
                self.rejected_before_pickle(self.pin)
                path.unlink()
                self.rejected_before_pickle(self.pin)
                path.write_bytes(original)

    def test_self_consistent_substitution_cannot_supply_its_own_pin(self):
        self.info["source"]["git_revision"] = "1" * 40
        changed = self.rewrite(self.info)
        self.assertNotEqual(changed, self.pin)
        self.assertNotEqual(self.info["release_id"], self.created.manifest["release_id"])
        self.rejected_before_pickle(self.pin)

    def test_closed_schema_and_bad_dependency_claims(self):
        for key in self.created.manifest:
            info = dict(self.created.manifest)
            del info[key]
            raw = canonical(info)
            (self.path / MANIFEST).write_bytes(raw)
            with self.subTest(missing=key):
                self.rejected_before_pickle(digest(raw))
        for path, value in (
            ("schema_version", True), ("schema_version", 2), ("approved", True),
            ("preprocessing_version", "legacy"), ("classes", [1, 0]),
            ("class_map", {"negative": 1, "positive": 0}), ("positive_label", 0),
            ("serialization.format", "joblib"), ("serialization.protocol", 5),
            ("features.count", 0), ("features.dtype", "float32"), ("features.format", "dense"),
            ("features.vocabulary_sha256", "bad"), ("metrics.accuracy", 1.5),
            ("source.git_revision", "HEAD"), ("created_utc", "yesterday"),
            ("dataset.test_order_sha256", self.info["dataset"]["train_order_sha256"]),
            *(("environment." + key, "unexpected") for key in self.info["environment"]),
        ):
            info = copy.deepcopy(self.created.manifest)
            target = info
            parts = path.split(".")
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = value
            with self.subTest(field=path):
                self.rejected_before_pickle(self.rewrite(info))

    def test_invalid_json_or_release_id(self):
        self.info["release_id"] = "sha256:" + "0" * 64
        for data in (b"{", b'{"a":1,"a":2}', canonical(self.info), b'{"a":NaN}'):
            (self.path / MANIFEST).write_bytes(data)
            self.rejected_before_pickle(digest(data))

    def test_manifest_path_traversal_and_extra_files(self):
        self.info["sha256"]["../model.pkl"] = self.info["sha256"].pop(MODEL)
        self.rejected_before_pickle(self.rewrite(self.info))
        (self.path / MANIFEST).write_bytes(canonical(self.created.manifest))
        self.rejected_before_pickle(self.pin, path=self.path / ".." / self.path.name)
        (self.path / "trusted.sha256").write_text(self.pin, encoding="ascii")
        self.rejected_before_pickle(self.pin)

    def test_unsafe_symlink_or_windows_reparse_point(self):
        path = self.path / VECTORIZER
        target = self.base / "outside.pkl"
        path.rename(target)
        try:
            path.symlink_to(target)
        except OSError:
            # Windows may deny real symlink creation. Exercise its reparse flag
            # against the actual path and actual file bytes in that case.
            target.rename(path)
            original = Path.lstat

            def reparse(candidate):
                entry = original(candidate)
                if candidate == path:
                    from types import SimpleNamespace
                    return SimpleNamespace(st_mode=entry.st_mode, st_nlink=1,
                                           st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
                return entry

            with patch.object(Path, "lstat", reparse):
                self.rejected_before_pickle(self.pin)
        else:
            self.rejected_before_pickle(self.pin)

    def test_real_hard_link_rejected(self):
        os.link(self.path / MODEL, self.base / "outside.pkl")
        self.rejected_before_pickle(self.pin)

    def test_wrong_report_or_serialization_before_deserialization(self):
        for name, content in ((REPORT, b"{}"), (VECTORIZER, b"unsupported")):
            old = (self.path / name).read_bytes()
            (self.path / name).write_bytes(content)
            info = copy.deepcopy(self.created.manifest)
            info["sha256"][name] = digest(content)
            if name == VECTORIZER:
                report = canonical(schema.expected_report(info))
                (self.path / REPORT).write_bytes(report)
                info["sha256"][REPORT] = digest(report)
            self.rejected_before_pickle(self.rewrite(info))
            (self.path / name).write_bytes(old)

    def test_second_stream_fails_before_either_pickle_load(self):
        data = (self.path / VECTORIZER).read_bytes() + pickle.dumps(None, protocol=4)
        (self.path / VECTORIZER).write_bytes(data)
        self.info["sha256"][VECTORIZER] = digest(data)
        report = canonical(schema.expected_report(self.info))
        (self.path / REPORT).write_bytes(report)
        self.info["sha256"][REPORT] = digest(report)
        self.rejected_before_pickle(self.rewrite(self.info))

    def test_loaded_classifier_class_mismatch(self):
        model = copy.deepcopy(self.inputs["classifier"])
        model.classes_ = np.array([0, 2])
        data = pickle.dumps(model, protocol=4)
        (self.path / MODEL).write_bytes(data)
        self.info["sha256"][MODEL] = digest(data)
        report = canonical(schema.expected_report(self.info))
        (self.path / REPORT).write_bytes(report)
        self.info["sha256"][REPORT] = digest(report)
        pin = self.rewrite(self.info)
        with self.assertRaisesRegex(BundleError, "classes"):
            bundle.validate_model_bundle(self.path, trusted_manifest_sha256=pin)

    def test_verified_bytes_used_if_file_replaced_during_loading(self):
        actual_loads = pickle.loads

        def swap(data):
            (self.path / VECTORIZER).write_bytes(b"replaced after verification")
            return actual_loads(data)

        with patch.object(pickle, "loads", side_effect=swap):
            loaded = bundle.load_verified_model_bundle(self.path, trusted_manifest_sha256=self.pin)
        self.assertEqual(loaded.metadata, self.created)
        self.rejected_before_pickle(self.pin)

    def test_unknown_history_and_wrong_dimensions_rejected_at_creation(self):
        for field in ("preprocessing_version", "dataset", "source", "sha256"):
            training = copy.deepcopy(self.inputs["training"])
            del training[field]
            with self.subTest(field=field), self.assertRaises(BundleError):
                bundle.create_model_bundle(self.base / "unknown", **{**self.inputs, "training": training})
        model = copy.deepcopy(self.inputs["classifier"])
        model.n_features_in_ += 1
        with self.assertRaisesRegex(BundleError, "dimension"):
            bundle.create_model_bundle(self.base / "wrong", **{**self.inputs, "classifier": model})
        self.assertFalse((self.base / "wrong").exists())

    def test_substituted_and_reordered_vocabulary_even_with_equal_dimensions(self):
        for reorder in (False, True):
            vec = copy.deepcopy(self.inputs["vectorizer"])
            vocab = vec.vocabulary_
            first, second = list(vocab)[:2]
            if reorder:
                vocab[first], vocab[second] = vocab[second], vocab[first]
            else:
                vocab["entirelynewterm"] = vocab.pop(first)
            self.assertEqual(len(vocab), self.info["features"]["count"])
            with self.subTest(reorder=reorder), self.assertRaisesRegex(BundleError, "vocabulary"):
                bundle.create_model_bundle(self.base / "substitute", **{**self.inputs, "vectorizer": vec})
            # Also check loaded objects when the publisher pinned bad metadata.
            data = pickle.dumps(vec, protocol=4)
            (self.path / VECTORIZER).write_bytes(data)
            self.info["sha256"][VECTORIZER] = digest(data)
            report = canonical(schema.expected_report(self.info))
            (self.path / REPORT).write_bytes(report)
            self.info["sha256"][REPORT] = digest(report)
            pin = self.rewrite(self.info)
            with self.assertRaisesRegex(BundleError, "vocabulary"):
                bundle.load_verified_model_bundle(self.path, trusted_manifest_sha256=pin)

    def test_dimension_and_parameter_claims_checked_after_loading(self):
        self.info["features"]["count"] += 1
        with self.assertRaisesRegex(BundleError, "dimension"):
            bundle.validate_model_bundle(self.path, trusted_manifest_sha256=self.rewrite(self.info))
        self.info["features"]["count"] -= 1
        self.info["parameters"]["classifier"]["n_estimators"] += 1
        with self.assertRaisesRegex(BundleError, "configuration"):
            bundle.validate_model_bundle(self.path, trusted_manifest_sha256=self.rewrite(self.info))

    def test_training_and_evaluation_bindings_and_no_overwrite(self):
        model = copy.deepcopy(self.inputs["classifier"])
        model.random_state += 1
        with self.assertRaisesRegex(BundleError, "Training receipt"):
            bundle.create_model_bundle(self.base / "changed", **{**self.inputs, "classifier": model})
        evaluation = dict(self.inputs["evaluation"], test_order_sha256="0" * 64)
        with self.assertRaisesRegex(BundleError, "Evaluation receipt"):
            bundle.create_model_bundle(self.base / "changed", **{**self.inputs, "evaluation": evaluation})
        with self.assertRaises(BundleError):
            bundle.create_model_bundle(self.path, **self.inputs)
        self.assertEqual(digest((self.path / MANIFEST).read_bytes()), self.pin)


if __name__ == "__main__":
    unittest.main()
