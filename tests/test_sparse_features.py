"""Checks of local CSR artifacts using an isolated synthetic fit."""

from contextlib import ExitStack
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils import get_tags

import pipeline_contract as c
import sparse_features as storage
import training_workflow as workflow
from tests.pipeline_fixtures import LocalPipelineCase, put


def load(part):
    paths = (*storage.FILES[part], c.VECTORIZER, c.FEATURES)
    return storage.load_partition(part, c.hashes(*paths))


class TestSparseFeatures(LocalPipelineCase):
    def test_vocabulary_is_training_only(self):
        training = pd.DataFrame({"review": ["great acting", "great script", ""]})
        testing = pd.DataFrame({"review": ["great unseen", "unseen"]})
        vec = workflow.TfidfVectorizer(max_features=100, ngram_range=(1, 2)).fit(training.review)
        with patch.object(vec, "fit", side_effect=AssertionError("refit")), \
             patch.object(vec, "fit_transform", side_effect=AssertionError("refit")):
            train, test = self.feature.apply_tfidf(training, testing, vec)
        self.assertTrue(sparse.isspmatrix_csr(train))
        self.assertTrue(sparse.isspmatrix_csr(test))
        self.assertEqual(set(vec.vocabulary_),
                         {"great", "acting", "script", "great acting", "great script"})
        self.assertEqual((test != vec.transform(testing.review)).nnz, 0)
        self.assertEqual(test[0, vec.vocabulary_["great"]], 1.0)
        self.assertEqual(test[1].nnz, 0)
        self.assertEqual(train[2].nnz, 0)

    def test_round_trip_alignment_without_dense_conversion(self):
        source = self.fitted_sample()
        with ExitStack() as guard:
            for cls in (sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array):
                for method in ("toarray", "todense"):
                    guard.enter_context(patch.object(cls, method, side_effect=AssertionError("dense")))
            self.feature.main()
            info = c.read_json(c.FEATURES)
            self.assertEqual(info["format"], "scipy-csr-npz")
            self.assertEqual(info["class_map"], {"negative": 0, "positive": 1})
            self.assertEqual(info["source_sha256"], c.sha256(c.SOURCE))
            self.assertEqual(info["preprocessing_sha256"], c.sha256(c.PREPROCESSING))
            self.assertEqual(info["split_sha256"], c.sha256(c.SPLIT))
            self.assertEqual(info["sha256"], c.hashes(
                c.VECTORIZER, c.TRAIN, c.TRAIN_LABELS, c.TEST, c.TEST_LABELS
            ))
            vec = pickle.loads(c.VECTORIZER.read_bytes())
            self.assertEqual(info["vocabulary_sha256"], storage.vocabulary_digest(vec))
            ids = []
            for part, path in (("train", c.CLEAN_TRAIN), ("test", c.CLEAN_TEST)):
                matrix, labels, groups = load(part)
                frame = c.read_reviews(path, part, c.read_json(c.PREPROCESSING))
                detail = info["partitions"][part]
                ids.extend(frame.row_id)
                self.assertEqual(detail["normalized_sha256"], c.sha256(path))
                self.assertEqual(detail["order_sha256"], c.order_digest(frame))
                self.assertEqual(detail["shape"], list(matrix.shape))
                self.assertEqual(matrix.shape, (len(labels), len(vec.vocabulary_)))
                self.assertTrue(sparse.isspmatrix_csr(matrix))
                self.assertEqual(matrix.dtype, np.float64)
                self.assertEqual((matrix != vec.transform(frame.review)).nnz, 0)
                np.testing.assert_array_equal(labels, source.sentiment.iloc[frame.row_id])
                np.testing.assert_array_equal(groups, frame.group_id)
                for i in np.flatnonzero(frame.review.eq("")):
                    self.assertEqual(matrix[i].nnz, 0)
            self.assertEqual(sorted(ids), list(range(len(source))))

    def test_partition_and_vectorizer_bytes_checked_before_loading(self):
        self.sparse_sample()
        with patch.object(storage.pickle, "load") as deserialize:
            for path in (c.TRAIN, c.TRAIN_LABELS, c.VECTORIZER):
                original = path.read_bytes()
                with self.subTest(path=path):
                    put(path, original + b"changed")
                    with self.assertRaisesRegex(c.ContractError, "checksum"):
                        load("train")
                    put(path, original)
            deserialize.assert_not_called()

    def test_reordered_labels_and_invalid_classes_fail_even_with_updated_file_hash(self):
        self.sparse_sample()
        original = pd.read_csv(c.TRAIN_LABELS)
        for change in ("reverse", "missing", "nonbinary", "flipped", "foreign"):
            with self.subTest(change=change):
                rows = original.copy()
                if change == "reverse":
                    rows = rows.iloc[::-1]
                elif change == "missing":
                    rows = rows.iloc[1:]
                elif change == "nonbinary":
                    rows.loc[0, "label"] = 2
                elif change == "flipped":
                    rows.loc[0, "label"] = 1 - rows.loc[0, "label"]
                else:
                    rows.loc[0, "group_id"] = "a" * 64
                rows.to_csv(c.TRAIN_LABELS, index=False)
                info = c.read_json(c.FEATURES)
                info["sha256"].update(c.hashes(c.TRAIN_LABELS))
                c.write_json(c.FEATURES, info)
                with self.assertRaises(c.ContractError):
                    load("train")

    def test_reject_wrong_shape_format_and_nonfinite_weights(self):
        self.sparse_sample()
        original = sparse.load_npz(c.TEST)
        invalid = original.copy()
        invalid.data[0] = np.nan
        for bad in (original.tocsc(), original[1:], original[:, :-1], invalid, original.astype("f")):
            with self.subTest(shape=bad.shape, fmt=bad.format, dtype=bad.dtype):
                sparse.save_npz(c.TEST, bad)
                info = c.read_json(c.FEATURES)
                info["sha256"].update(c.hashes(c.TEST))
                c.write_json(c.FEATURES, info)
                with self.assertRaises(c.ContractError):
                    load("test")

    def test_vocabulary_column_swap_with_matching_vectorizer_file_hash(self):
        self.sparse_sample()
        vec = pickle.loads(c.VECTORIZER.read_bytes())
        vocab = vec.vocabulary_
        a, b = list(vocab)[:2]
        vocab[a], vocab[b] = vocab[b], vocab[a]
        put(c.VECTORIZER, pickle.dumps(vec))
        info = c.read_json(c.FEATURES)
        info["sha256"].update(c.hashes(c.VECTORIZER))
        c.write_json(c.FEATURES, info)
        with self.assertRaisesRegex(c.ContractError, "Vocabulary checksum"):
            load("test")

    def test_inconsistent_feature_metadata(self):
        self.sparse_sample()
        original = c.FEATURES.read_bytes()
        for field, value in (
            ("format", "dense-csv"), ("class_map", {"positive": 0, "negative": 1}),
            ("preprocessing_version", "old"), ("source_sha256", None), ("params", {}),
            ("shape", [1, 1]), ("nnz", -1), ("class_counts", {}), ("order_sha256", "1" * 64),
            ("raw_sha256", c.read_json(c.FEATURES)["partitions"]["test"]["raw_sha256"]),
        ):
            with self.subTest(field=field):
                put(c.FEATURES, original)
                info = c.read_json(c.FEATURES)
                target = info if field in info else info["partitions"]["train"]
                target[field] = value
                c.write_json(c.FEATURES, info)
                with self.assertRaises(c.ContractError):
                    load("train")

    def test_modified_normalized_records_fail_before_vectorization(self):
        self.preprocess_sample()
        put(c.CLEAN_TEST, c.CLEAN_TRAIN.read_bytes())
        with patch.object(self.feature, "apply_tfidf") as transform:
            with self.assertRaisesRegex(c.ContractError, "checksum"):
                self.feature.main()
            transform.assert_not_called()

    def test_classifier_support_and_isolated_folds_without_fitting(self):
        self.assertTrue(get_tags(workflow.GradientBoostingClassifier()).input_tags.sparse)
        self.preprocess_sample()
        c.CLEAN_TEST.unlink()
        rows = c.read_reviews(c.CLEAN_TRAIN, "train", c.read_json(c.PREPROCESSING))
        folds = workflow.checked_folds(rows, 5, 42)
        self.assertEqual(len(folds), 5)
        self.assertTrue(rows.group_id.duplicated().any())
        for fit, check in folds:
            self.assertTrue(set(rows.group_id.iloc[fit]).isdisjoint(rows.group_id.iloc[check]))
        with patch.object(workflow, "GradientBoostingClassifier") as estimator:
            estimator.return_value.fit.side_effect = RuntimeError("stop")
            with self.assertRaisesRegex(RuntimeError, "stop"):
                self.build.main()
            estimator.assert_called_once_with(n_estimators=100, learning_rate=0.1, random_state=42)
            estimator.return_value.fit.assert_called_once()
            matrix, labels = estimator.return_value.fit.call_args.args
            self.assertTrue(sparse.isspmatrix_csr(matrix))
            np.testing.assert_array_equal(labels, rows.sentiment.iloc[folds[0][0]])
        self.assertFalse(c.MODEL.exists())

    def test_evaluation_consumes_only_bound_test_partition(self):
        self.sparse_sample()
        c.TRAIN.unlink()
        c.TRAIN_LABELS.unlink()
        with patch.object(self.evaluate, "load_model") as model, \
             patch.object(self.evaluate, "evaluate_model", side_effect=RuntimeError("stop")) as score:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                self.evaluate.main()
            classifier, matrix, labels = score.call_args.args
            self.assertIs(classifier, model.return_value)
            self.assertTrue(sparse.isspmatrix_csr(matrix))
            np.testing.assert_array_equal(labels, pd.read_csv(c.TEST_LABELS).label)
            self.assertEqual((matrix != sparse.load_npz(c.TEST)).nnz, 0)
            self.assertFalse(c.CANDIDATE.exists())
            put(c.FEATURES, c.FEATURES.read_bytes() + b"\n")
            with self.assertRaisesRegex(c.ContractError, "checksum"):
                self.evaluate.main()
            model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
