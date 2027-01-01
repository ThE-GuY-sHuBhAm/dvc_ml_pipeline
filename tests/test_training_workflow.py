"""Bounded synthetic training and release evidence. No real reviews or registries."""

from hashlib import sha256
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
import yaml

import model_contract as bundle
import model_manifest as schema
import pipeline_contract as c
from review_text.adapters import normalize_for_model, normalize_serving_review
import sparse_features as storage
import training_workflow as workflow
from tests.pipeline_fixtures import LocalPipelineCase, module, put


def synthetic_source():
    rows = []
    for i in range(60):
        marker = "unique" + chr(97 + i // 26) + chr(97 + i % 26) + "tag"
        phrase = "can't recommend dull plot" if i % 2 == 0 else "really enjoyed bright story"
        rows.append((f"{phrase} {marker}", i % 2))
    return pd.DataFrame(rows + rows[:10], columns=["review", "sentiment"])


class TestTrainingWorkflow(LocalPipelineCase):
    def prepare(self, source=None, estimators=3):
        if source is None:
            source = synthetic_source()
        path = Path("params.yaml")
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
        settings["data_ingestion"].update(dataset_kind="synthetic", expected_rows=len(source))
        settings["model_building"]["n_estimators"] = estimators
        path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        put(c.SOURCE, source.to_csv(index=False).encode())
        self.ingest.main()
        self.prep.main()
        info = c.read_json(c.PREPROCESSING)
        return (c.read_reviews(c.CLEAN_TRAIN, "train", info),
                c.read_reviews(c.CLEAN_TEST, "test", info))

    def test_fold_local_idf_groups_and_sparse_classifier_inputs(self):
        train, test = self.prepare()
        self.assertTrue(train.group_id.duplicated().any())
        self.assertTrue(set(train.group_id).isdisjoint(test.group_id))
        outer = {s.split()[-1] for s in test.review}
        self.assertGreater(len(outer), 1)
        self.assertTrue(outer.isdisjoint({s.split()[-1] for s in train.review}))
        c.CLEAN_TEST.unlink()  # Model selection and final fitting must still work.
        pipelines, transforms, fit_shapes, predict_shapes = [], [], [], []
        factory = workflow.new_pipeline
        transform = TfidfVectorizer.transform
        fit_model, predict = GradientBoostingClassifier.fit, GradientBoostingClassifier.predict

        def capture(params, features):
            pipeline = factory(params, features)
            pipelines.append(pipeline)
            return pipeline

        def record_transform(vec, docs):
            transforms.append((vec, list(docs)))
            return transform(vec, docs)

        def sparse_fit(estimator, matrix, y, **kwargs):
            self.assertTrue(sparse.isspmatrix_csr(matrix))
            fit_shapes.append(matrix.shape)
            return fit_model(estimator, matrix, y, **kwargs)

        def sparse_predict(estimator, matrix):
            self.assertTrue(sparse.isspmatrix_csr(matrix))
            predict_shapes.append(matrix.shape)
            return predict(estimator, matrix)

        with patch.object(workflow, "new_pipeline", capture), \
             patch.object(TfidfVectorizer, "transform", record_transform), \
             patch.object(GradientBoostingClassifier, "fit", sparse_fit), \
             patch.object(GradientBoostingClassifier, "predict", sparse_predict):
            final, receipt = self.build.main()
        self.assertEqual(len(pipelines), 6)
        self.assertIs(final, pipelines[-1])
        for step in ("tfidf", "classifier"):
            self.assertEqual(len({id(p[step]) for p in pipelines}), 6)
        self.assertEqual((len(fit_shapes), len(predict_shapes), len(transforms)), (6, 5, 5))
        cv = receipt["cv"]
        self.assertTrue(cv["fold_local_tfidf"])
        self.assertEqual(cv["strategy"], "StratifiedGroupKFold")
        self.assertEqual(len(cv["folds"]), 5)
        seen, assignments = [], {}
        splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        for i, (fit, valid) in enumerate(splits.split(train.review, train.sentiment, train.group_id)):
            a, b = train.iloc[fit], train.iloc[valid]
            seen.extend(valid)
            assignments.update({g: i for g in b.group_id})
            self.assertTrue(set(a.group_id).isdisjoint(b.group_id))
            self.assertEqual(set(a.sentiment), {0, 1})
            self.assertEqual(set(b.sentiment), {0, 1})
            vec = pipelines[i]["tfidf"]
            self.assertIs(transforms[i][0], vec)
            self.assertEqual(transforms[i][1], b.review.tolist())
            markers = {s.split()[-1] for s in b.review}
            self.assertTrue(markers)
            self.assertTrue((markers | outer).isdisjoint(vec.vocabulary_))
            analyzer = vec.build_analyzer()
            docs = [set(analyzer(s)) for s in a.review]
            self.assertEqual(set.union(*docs), set(vec.vocabulary_))
            for term, column in vec.vocabulary_.items():
                df = sum(term in document for document in docs)
                self.assertAlmostEqual(vec.idf_[column], 1 + np.log((1 + len(a)) / (1 + df)))
            record = cv["folds"][i]
            self.assertEqual(record["train_order_sha256"], c.order_digest(a))
            self.assertEqual(record["validation_order_sha256"], c.order_digest(b))
            self.assertEqual(record["vocabulary_sha256"], storage.vocabulary_digest(vec))
            self.assertEqual(record["idf_sha256"], workflow.fingerprint(vec.idf_.tolist()))
            self.assertEqual(fit_shapes[i], (len(fit), len(vec.vocabulary_)))
            self.assertEqual(predict_shapes[i], (len(valid), len(vec.vocabulary_)))
        self.assertEqual(sorted(seen), list(range(len(train))))
        self.assertEqual(cv["group_assignment_sha256"], workflow.fingerprint(assignments))
        for name in ("accuracy", "f1"):
            values = [f["metrics"][name] for f in cv["folds"]]
            self.assertEqual(cv["aggregate"][name], {"mean": np.mean(values), "std": np.std(values)})
        vec = final["tfidf"]
        self.assertEqual(fit_shapes[-1], (len(train), len(vec.vocabulary_)))
        self.assertTrue(outer.isdisjoint(vec.vocabulary_))
        self.assertEqual(set(vec.vocabulary_), set.union(*(set(vec.build_analyzer()(s))
                                                          for s in train.review)))
        self.assertFalse(c.TRAIN.exists())
        self.assertFalse(c.TEST.exists())

    def test_invalid_fold_counts_and_class_support_fail_before_fit(self):
        train, _ = self.prepare()
        scarce = train.copy()
        scarce["sentiment"] = 0
        scarce.loc[scarce.group_id == scarce.group_id.iloc[0], "sentiment"] = 1
        for frame, count in ((train, 1), (train, 100), (scarce, 5)):
            with self.subTest(count=count), patch.object(workflow, "new_pipeline") as make:
                with self.assertRaisesRegex(c.ContractError, "independent groups"):
                    workflow.cross_validate_text(frame, {"cv_folds": count, "random_state": 42}, {})
                make.assert_not_called()

    def test_invalid_group_class_or_coverage_from_splitter_is_rejected(self):
        train, _ = self.prepare()
        folds = workflow.checked_folds(train, 5, 42)
        repeated = train.group_id.duplicated(keep=False).to_numpy().nonzero()[0][0]
        other = np.flatnonzero(train.sentiment.to_numpy() != train.sentiment.iloc[repeated])[0]
        for bad, reason in ((np.array([repeated, other]), "Duplicate groups"),
                            (np.flatnonzero(train.sentiment.to_numpy() == 0), "Both classes"),
                            (folds[1][1], "exactly once")):
            fit = np.setdiff1d(np.arange(len(train)), bad)
            with self.subTest(reason=reason), \
                 patch.object(StratifiedGroupKFold, "split", return_value=[(fit, bad), *folds[1:]]), \
                 patch.object(workflow, "new_pipeline") as make:
                with self.assertRaisesRegex(c.ContractError, reason):
                    self.build.main()
                make.assert_not_called()
        self.assertFalse(c.FIT.exists())

    def test_fit_receipt_and_wp06_round_trip(self):
        train, test = self.prepare()
        final, _ = self.build.main()
        receipt = c.read_json(c.FIT)
        training = receipt["bundle_training"]
        self.assertEqual(training["dataset"]["kind"], "synthetic")
        self.assertEqual(training["dataset"]["source_sha256"], c.sha256(c.SOURCE))
        self.assertEqual(training["dataset"]["split_sha256"], c.sha256(c.SPLIT))
        self.assertEqual(training["dataset"]["train_order_sha256"], c.order_digest(train))
        self.assertEqual(training["dataset"]["test_order_sha256"], c.order_digest(test))
        self.assertNotEqual(c.order_digest(train), c.order_digest(test))
        self.assertEqual(training["environment"], schema.runtime_versions())
        self.assertEqual(training["source"], workflow.source_identity())
        self.assertEqual(receipt["implementation_sha256"], c.normalization_hashes())
        self.assertEqual(set(receipt["resource_sha256"]), {"english_stopwords", "wordnet"})
        for name, frame, path in (("train", train, c.CLEAN_TRAIN), ("test", test, c.CLEAN_TEST)):
            self.assertEqual(receipt["partitions"][name]["groups_sha256"], c.groups_digest(frame))
            self.assertEqual(receipt["partitions"][name]["normalized_sha256"], c.sha256(path))
        self.assertEqual(receipt["configuration_sha256"], workflow.fingerprint(receipt["configuration"]))
        self.assertEqual(receipt["configuration"]["classifier"], final["classifier"].get_params())
        self.assertEqual(set(receipt["configuration"]["vectorizer"]), set(final["tfidf"].get_params()))
        self.assertEqual(training["features"]["vocabulary_sha256"],
                         storage.vocabulary_digest(final["tfidf"]))
        self.assertEqual(training["sha256"], c.hashes(c.MODEL, c.VECTORIZER))
        for key, path in (("classifier", c.MODEL), ("tfidf", c.VECTORIZER)):
            self.assertEqual(pickle.dumps(final[key], protocol=4), path.read_bytes())
        self.assertNotIn("uniquet", c.FIT.read_text(encoding="utf-8"))
        self.assertNotIn("recommend", c.FIT.read_text(encoding="utf-8"))
        with patch.object(TfidfVectorizer, "fit", side_effect=AssertionError("refit")), \
             patch.object(TfidfVectorizer, "fit_transform", side_effect=AssertionError("refit")):
            self.feature.main()
            report = self.evaluate.main()
        self.assertEqual(c.read_json(c.TRAINING)["fit"], receipt)
        candidate = c.read_json(c.CANDIDATE)
        self.assertEqual(candidate["bundle_evaluation"], report)
        self.assertEqual(candidate["evaluation_sha256"], sha256(schema.canonical(report)).hexdigest())
        self.assertEqual(report["metrics"], c.read_json(c.METRICS))
        self.assertEqual(report["test_order_sha256"], c.order_digest(test))
        self.assertEqual(report["sha256"], training["sha256"])
        matrix = sparse.load_npz(c.TEST)
        self.assertEqual((matrix != final["tfidf"].transform(test.review)).nnz, 0)
        predictions = final["classifier"].predict(matrix)
        self.assertEqual(report["metrics"]["accuracy"], float(np.mean(predictions == test.sentiment)))
        path = Path("synthetic-wp07-bundle")
        # Receive the pin from the trusted creator, never from the bundle directory.
        created = bundle.create_model_bundle(
            path, classifier=final["classifier"], vectorizer=final["tfidf"],
            training=training, evaluation=report, created_utc="2026-01-02T03:04:05Z"
        )
        with self.assertRaises(bundle.BundleError):
            bundle.load_verified_model_bundle(path, trusted_manifest_sha256="0" * 64)
        verified = bundle.load_verified_model_bundle(path, trusted_manifest_sha256=created.manifest_sha256)
        self.assertEqual(verified.metadata.status, "candidate")
        self.assertEqual(verified.metadata.manifest["features"], training["features"])
        raw = c.read_reviews(c.RAW_TEST, "test", c.read_json(c.SPLIT))
        serving = [normalize_for_model(t, model_metadata=verified.metadata.manifest) for t in raw.review]
        self.assertEqual(serving, test.review.tolist())
        self.assertEqual(serving, [normalize_serving_review(t) for t in raw.review])
        np.testing.assert_array_equal(verified.classifier.predict(verified.vectorizer.transform(serving)),
                                      predictions)

    def test_reproducible_receipt_and_fingerprint_sensitivity(self):
        self.prepare()
        self.build.main()
        original = c.FIT.read_bytes()
        old = c.read_json(c.FIT)
        self.build.main()
        self.assertEqual(c.FIT.read_bytes(), original)
        self.prepare(estimators=2)
        self.build.main()
        changed = c.read_json(c.FIT)
        self.assertNotEqual(changed["configuration_sha256"], old["configuration_sha256"])
        self.assertNotEqual(changed["bundle_training"]["sha256"][schema.MODEL],
                            old["bundle_training"]["sha256"][schema.MODEL])
        self.prepare(synthetic_source().iloc[::-1])
        self.build.main()
        reordered = c.read_json(c.FIT)
        self.assertNotEqual(reordered["partitions"]["train"]["order_sha256"],
                            old["partitions"]["train"]["order_sha256"])
        source = synthetic_source()
        source["review"] = source.review.str.replace("unique", "different")
        self.prepare(source)
        self.build.main()
        changed = c.read_json(c.FIT)
        self.assertNotEqual(changed["bundle_training"]["features"]["vocabulary_sha256"],
                            old["bundle_training"]["features"]["vocabulary_sha256"])

    def test_post_fit_drift_is_rejected(self):
        self.prepare()
        self.build.main()
        put(c.VECTORIZER, c.VECTORIZER.read_bytes() + b"changed")
        with patch.object(pickle, "loads") as loads, self.assertRaisesRegex(c.ContractError, "changed"):
            self.feature.main()
        loads.assert_not_called()
        self.assertFalse(c.TRAINING.exists())

    def test_runner_follows_dvc_training_before_export(self):
        runner = module("run_pipeline.py")
        self.assertEqual(runner.STAGES, (
            "data/data_ingestion.py", "data/data_preprocessing.py", "models/model_building.py",
            "features/feature_engineering.py", "models/model_evaluation.py",
        ))


if __name__ == "__main__":
    unittest.main()
