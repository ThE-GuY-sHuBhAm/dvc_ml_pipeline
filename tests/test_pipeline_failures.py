"""Failure tests use private synthetic data and an isolated one-tree fixture."""

from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import yaml

import pipeline_contract as c
from tests.pipeline_fixtures import LocalPipelineCase, SRC, module, put


class TestPipelineFailures(LocalPipelineCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.release = module("models/register_model.py")
        cls.runner = module("run_pipeline.py")

    def setUp(self):
        super().setUp()
        # Any attempt to import a registry service during a test is an error.
        self.enterContext(patch.dict(sys.modules, {"mlflow": None, "dagshub": None}))
        # Restoring all of os.environ can drop empty Git configuration values
        # on Windows. Remove only the test credential and restore it on exit.
        if "DAGSHUB_PAT" in os.environ:
            saved = os.environ.pop("DAGSHUB_PAT")
            self.addCleanup(os.environ.__setitem__, "DAGSHUB_PAT", saved)

    def assert_cli_failure(self, entry, reason):
        captured = StringIO()
        with redirect_stderr(captured), self.assertRaises(SystemExit) as failure:
            c.cli(entry)
        self.assertNotEqual(failure.exception.code, 0)
        self.assertIn("Traceback", captured.getvalue())
        self.assertIn(reason, captured.getvalue())
        self.assertNotIn("private-test-value", captured.getvalue())

    def test_actual_process_fails_on_invalid_yaml_without_echoing_it(self):
        put(Path("params.yaml"), b"feature_engineering: [private-test-value")
        result = subprocess.run(
            [sys.executable, "-B", str(SRC / "features/feature_engineering.py")],
            text=True, capture_output=True, timeout=90,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid YAML", result.stderr)
        self.assertNotIn("private-test-value", result.stdout + result.stderr)

    def test_missing_source_cannot_start_split(self):
        with patch.object(self.ingest, "split_reviews") as split:
            self.assert_cli_failure(self.ingest.main, "imdb_dataset.csv")
            split.assert_not_called()

    def test_invalid_parameters_stop_the_correct_stage(self):
        path = Path("params.yaml")
        original = path.read_bytes()
        for stage, key, wrong, entry in (
            ("data_ingestion", "test_size", 1.1, self.ingest.main),
            ("data_preprocessing", "preprocessing_version", "unknown", self.prep.main),
            ("feature_engineering", "ngram_range", [3, 1], self.feature.main),
            ("model_building", "n_estimators", True, self.build.main),
            ("model_building", "learning_rate", float("nan"), self.build.main),
            ("model_evaluation", "positive_label", 2, self.evaluate.main),
        ):
            with self.subTest(stage=stage, key=key):
                config = yaml.safe_load(original)
                config[stage][key] = wrong
                path.write_text(yaml.safe_dump(config), encoding="utf-8")
                self.assert_cli_failure(entry, stage)

    def test_resource_version_mismatch_stops_preprocessing(self):
        with patch.object(self.prep, "version", return_value="unexpected"), \
             patch.object(self.prep, "get_resources") as resources:
            self.assert_cli_failure(self.prep.main, "nltk_version")
            resources.assert_not_called()

    def test_preprocessing_failure(self):
        self.ingest_sample()
        first = pd.read_csv(c.RAW_TRAIN, keep_default_na=False)["review"].iloc[0]
        with patch.object(self.prep, "version", return_value="3.10.4"), \
             patch.object(self.prep, "get_resources"), \
             patch.object(self.prep, "normalize_training_review", new_callable=Mock,
                          side_effect=TypeError("private-test-value")) as adapter:
            self.assert_cli_failure(self.prep.main, "TypeError")
            adapter.assert_called_once_with(first)
        self.assertFalse(c.CLEAN_TRAIN.exists())

    def test_feature_generation_failure(self):
        self.fitted_sample()
        vectorizer = c.sha256(c.VECTORIZER)
        with patch.object(self.feature, "apply_tfidf", side_effect=RuntimeError("private-test-value")):
            self.assert_cli_failure(self.feature.main, "RuntimeError")
        self.assertEqual(c.sha256(c.VECTORIZER), vectorizer)
        self.assertFalse(c.TRAIN.exists())
        self.assertFalse(c.FEATURES.exists())
        self.assertFalse(c.TRAINING.exists())

    def test_training_failure_does_not_fit_or_save(self):
        self.preprocess_sample()
        with patch("training_workflow.new_pipeline") as make:
            make.return_value.fit.side_effect = RuntimeError("private-test-value")
            self.assert_cli_failure(self.build.main, "RuntimeError")
            make.assert_called_once()
            make.return_value.predict.assert_not_called()
        self.assertFalse(c.FIT.exists())
        self.assertFalse(c.VECTORIZER.exists())
        self.assertFalse(c.MODEL.exists())
        self.assertFalse(c.TRAINING.exists())

    def test_missing_and_empty_writes_cannot_reuse_old_output(self):
        put(c.MODEL, b"previous")
        for empty in (False, True):
            with self.subTest(empty=empty), self.assertRaises(c.ContractError):
                with c.output(c.MODEL) as temp:
                    if empty:
                        temp.touch()
            self.assertEqual(c.MODEL.read_bytes(), b"previous")

    def evaluation_fixtures(self):
        self.sparse_sample()

    def test_missing_or_replaced_inputs_stop_before_deserialization(self):
        with patch.object(self.evaluate, "load_model") as load:
            self.evaluation_fixtures()
            for path in c.EVALUATION_INPUTS:
                original = path.read_bytes()
                for changed in (False, True):
                    if changed:
                        put(path, b"unrelated")
                    else:
                        path.unlink()
                    with self.subTest(path=path, replaced=changed):
                        self.assert_cli_failure(self.evaluate.main, "ContractError")
                    put(path, original)
            load.assert_not_called()

    def test_unrelated_training_and_feature_receipts_rejected(self):
        self.evaluation_fixtures()
        record = c.read_json(c.TRAINING)
        record["sha256"][c.TRAIN.name] = "0" * 64
        c.write_json(c.TRAINING, record)
        with self.assertRaisesRegex(c.ContractError, "Training matrix"):
            self.evaluate.verify_inputs()

    def test_failed_evaluation_invalidates_previous_selection(self):
        self.evaluation_fixtures()
        put(c.CANDIDATE, b"previous")
        old = c.sha256(c.CANDIDATE)
        with patch.object(self.evaluate, "load_model", return_value=Mock()), \
             patch.object(self.evaluate, "evaluate_model", side_effect=RuntimeError("private-test-value")):
            self.assert_cli_failure(self.evaluate.main, "RuntimeError")
        self.assertFalse(c.CANDIDATE.exists())
        with self.assertRaisesRegex(c.ContractError, "candidate.json"):
            self.release.register_model(old)

    def test_missing_report_prevents_completion(self):
        self.evaluation_fixtures()
        with patch.object(self.evaluate, "load_model"), \
             patch.object(self.evaluate, "evaluate_model", return_value=({}, [])), \
             patch.object(self.evaluate, "save_matrix"):
            self.assert_cli_failure(self.evaluate.main, c.MATRIX.name)
        self.assertFalse(c.CANDIDATE.exists())

    def test_registration_preparation_requires_exact_evaluated_files(self):
        self.evaluation_fixtures()
        predicted = pd.read_csv(c.TEST_LABELS)["label"].to_numpy()
        metrics = dict.fromkeys(("accuracy", "precision", "recall", "roc_auc", "f1_score"), 0.5)
        with patch.object(self.evaluate, "load_model"), \
             patch.object(self.evaluate, "evaluate_model", return_value=(metrics, predicted)):
            self.evaluate.main()
        selected = c.sha256(c.CANDIDATE)
        self.assertEqual(self.release.prepare_registration(selected), metrics)
        with self.assertRaisesRegex(c.ContractError, "exact SHA-256"):
            self.release.register_model("wrong selection")
        put(c.MODEL, b"changed since evaluation")
        with self.assertRaisesRegex(c.ContractError, "changed"):
            self.release.register_model(selected)

    def test_registration_rejects_legacy_or_unsuccessful_metadata(self):
        for record in ({"run_id": "legacy"}, {"status": "failed"}):
            c.write_json(c.CANDIDATE, record)
            with self.assertRaisesRegex(c.ContractError, "successful evaluation"):
                self.release.register_model(c.sha256(c.CANDIDATE))

    def test_registration_cli_requires_explicit_selection(self):
        with patch.object(sys, "argv", ["register_model.py"]), \
             patch.object(self.release, "register_model") as register:
            self.assert_cli_failure(self.release.main, "--candidate-sha256")
            register.assert_not_called()

    def test_alternate_runner_stops_on_first_failed_child(self):
        failure = subprocess.CalledProcessError(1, "fixture")
        with patch.object(self.runner.subprocess, "run", side_effect=failure) as child:
            with self.assertRaises(subprocess.CalledProcessError):
                self.runner.main()
            child.assert_called_once()
            self.assertTrue(child.call_args.kwargs["check"])


if __name__ == "__main__":
    unittest.main()
