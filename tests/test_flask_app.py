"""WP-09. Only temporary synthetic releases receive test approval."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scipy import sparse

import model_contract as bundles
import model_manifest as schema
from review_text.adapters import normalize_training_review
from review_text.resources import ResourceError, get_resources
from tests.pipeline_fixtures import ROOT
from tests.test_model_contract import synthetic_fit

# Importing the WSGI entry point must never use an operator's real configuration.
with patch.object(os, "environ", {**os.environ, "IMDB_BUNDLE_DIR": ""}):
    from flask_app import serving
    from flask_app.app import MAX_BODY_BYTES, MAX_REVIEW_CHARS, create_app


TRUST = "IMDB_TRUSTED_MANIFEST_SHA256"
APPROVAL = "IMDB_APPROVED_MANIFEST_SHA256"
DIRECTORY = "IMDB_BUNDLE_DIR"
POSITIVE = "wonderful lively story"
NEGATIVE = "dull boring plot"


class FlaskAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs, _, _ = synthetic_fit()

    def setUp(self):
        temp = TemporaryDirectory(prefix="synthetic-wp09-")
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "release"
        meta = bundles.create_model_bundle(self.directory, **self.inputs)
        self.assertEqual(meta.manifest["dataset"]["kind"], "synthetic")
        self.assertEqual(meta.status, "candidate")
        self.info = meta.manifest
        self.settings = {DIRECTORY: str(self.directory), TRUST: meta.manifest_sha256,
                         APPROVAL: meta.manifest_sha256}

    def _republish_synthetic(self, *, update_release=True):
        """Exercise validation beyond the digest check using only test data."""
        if update_release:
            self.info["release_id"] = schema.release_id(self.info)
        data = schema.canonical(self.info)
        (self.directory / schema.MANIFEST).write_bytes(data)
        self.settings[TRUST] = self.settings[APPROVAL] = schema.digest(data)

    def _assert_rejected(self, category, settings=None, *, before_load=True):
        settings = self.settings if settings is None else settings
        with self.assertLogs("flask_app.app", level="ERROR") as logs:
            if before_load:
                with (patch.object(bundles, "load_verified_model_bundle") as load,
                      patch.object(bundles.pickle, "loads") as unpickle):
                    client = create_app(settings).test_client()
                    load.assert_not_called()
                    unpickle.assert_not_called()
            else:
                client = create_app(settings).test_client()
            self.assertIn("category=" + category, logs.output[0])
            self.assertEqual(client.get("/health/live").get_json(), {"status": "alive"})
            ready = client.get("/health/ready")
            self.assertEqual(ready.status_code, 503)
            self.assertTrue(ready.cache_control.no_store)
            self.assertEqual(ready.get_json(), {"status": "not_ready"})
            response = client.post("/predict", json={"review": POSITIVE})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.get_json(), {"error": {"code": "model_not_ready"}})
        for value in settings.values():
            if value and len(value) > 20:
                self.assertNotIn(value, "\n".join(logs.output))

    def test_approved_environment_initializes_once(self):
        with (patch.object(os, "environ", {**os.environ, **self.settings,
                                           "IMDB_SCHEMA_VERSION": "1",
                                           "IMDB_PREPROCESSING_VERSION": "text-v2"}),
              patch.object(bundles, "load_verified_model_bundle",
                           wraps=bundles.load_verified_model_bundle) as load,
              patch("nltk.download", side_effect=AssertionError) as download):
            client = create_app().test_client()
            self.assertEqual(client.get("/health/live").status_code, 200)
            ready = client.get("/health/ready")
            self.assertEqual(ready.status_code, 200)
            self.assertTrue(ready.cache_control.no_store)
            self.assertEqual(ready.get_json(), {"status": "ready"})
            for text in (POSITIVE, NEGATIVE):
                self.assertEqual(client.post("/predict", json={"review": text}).status_code, 200)
            load.assert_called_once_with(str(self.directory),
                                         trusted_manifest_sha256=self.settings[TRUST],
                                         approved_manifest_sha256=self.settings[APPROVAL])
            download.assert_not_called()

    def test_missing_or_incomplete_bundle_has_no_fallback(self):
        self._assert_rejected("missing_bundle", {})
        self._assert_rejected("missing_or_unsafe_bundle",
                              {**self.settings, DIRECTORY: str(self.directory / "absent")})
        (self.directory / schema.VECTORIZER).unlink()
        self._assert_rejected("missing_or_unsafe_bundle")

    def test_missing_or_invalid_trust_anchor(self):
        for trust, category in ((None, "missing_trust_anchor"), ("bad", "invalid_trust_anchor")):
            self._assert_rejected(category, {**self.settings, TRUST: trust})

    def test_unapproved_or_wrong_approval_never_deserializes(self):
        with patch.object(os, "environ", {**os.environ, **self.settings}):
            self._assert_rejected("unapproved_candidate",
                                  {DIRECTORY: str(self.directory), TRUST: self.settings[TRUST]})
        for approval in ("", "0" * 64):
            self._assert_rejected("invalid_approval", {**self.settings, APPROVAL: approval})

    def test_real_wp08b_candidate_rejected_before_deserialization(self):
        run = ROOT / "ml-pipeline-imdb-movies-review" / "data" / "wp08b-run" / "run_3947e756"
        if not run.exists():
            self.skipTest("The ignored WP-08B experiment is absent from this checkout")
        record = json.loads((run / "run_report.json").read_bytes())["release"]
        pin = json.loads((run / "local_verification_pin.json").read_bytes())["manifest_sha256"]
        self.assertEqual(record["status"], "candidate")
        self.assertEqual(record["manifest_sha256"], pin)
        # Verification only. No approval value, synthetic settings or ambient pins.
        settings = {DIRECTORY: str(run / "candidate_bundle"), TRUST: pin}
        self._assert_rejected("unapproved_candidate", settings)

    def test_modified_manifest_digest(self):
        path = self.directory / schema.MANIFEST
        path.write_bytes(path.read_bytes() + b" ")
        self._assert_rejected("untrusted_manifest")

    def test_invalid_release_identity(self):
        self.info["release_id"] = "sha256:" + "0" * 64
        self._republish_synthetic(update_release=False)
        self._assert_rejected("invalid_manifest")

    def test_changed_artifact_checksums(self):
        for name in (schema.MODEL, schema.VECTORIZER, schema.REPORT):
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(original + b"x")
                self._assert_rejected("invalid_artifact_checksum")
                path.write_bytes(original)

    def test_artifact_changed_between_verification_and_load_is_never_deserialized(self):
        def change_after_metadata_check():
            (self.directory / schema.VECTORIZER).write_bytes(b"changed synthetic vectorizer")
            return get_resources()

        with (patch.object(serving, "get_resources", side_effect=change_after_metadata_check) as init,
              patch.object(bundles.pickle, "loads") as unpickle):
            self._assert_rejected("invalid_artifact_checksum", before_load=False)
            init.assert_called_once_with()
            unpickle.assert_not_called()

    def test_corrupt_serialized_bytes_with_matching_checksums(self):
        for data, before_load in ((b"bad protocol", True), (b"\x80\x04.", False)):
            with self.subTest(before_load=before_load):
                (self.directory / schema.MODEL).write_bytes(data)
                self.info["sha256"][schema.MODEL] = schema.digest(data)
                report = schema.canonical(schema.expected_report(self.info))
                (self.directory / schema.REPORT).write_bytes(report)
                self.info["sha256"][schema.REPORT] = schema.digest(report)
                self._republish_synthetic()
                self._assert_rejected("corrupt_artifact", before_load=before_load)

    def test_incompatible_configured_versions(self):
        self._assert_rejected("incompatible_schema", {**self.settings, "IMDB_SCHEMA_VERSION": "2"})
        self._assert_rejected("incompatible_preprocessing",
                              {**self.settings, "IMDB_PREPROCESSING_VERSION": "text-v1"})

    def test_unsupported_manifest_versions_and_class_mapping(self):
        for key, value, category in (
            ("preprocessing_version", "text-v1", "incompatible_preprocessing"),
            ("schema_version", 2, "incompatible_schema"),
            ("environment", {**schema.runtime_versions(), "numpy": "0.0.0"}, "incompatible_runtime"),
            ("classes", [1, 0], "incompatible_classes"),
            ("positive_label", 0, "incompatible_classes"),
        ):
            with self.subTest(field=key), patch.dict(self.info, {key: value}):
                self._republish_synthetic()
                self._assert_rejected(category)

    def test_wrong_ordered_vocabulary_fails_fitted_pair_check(self):
        self.info["features"]["vocabulary_sha256"] = "0" * 64
        self._republish_synthetic()
        self._assert_rejected("incompatible_pair", before_load=False)

    def test_missing_and_corrupt_local_resources_disable_serving(self):
        local = self.directory.parent / "nltk_data"
        corpora = local / "corpora"
        corpora.mkdir(parents=True)
        with (patch.object(os, "environ", {**os.environ, "NLTK_DATA": str(local)}),
              patch("nltk.download", side_effect=AssertionError) as download):
            get_resources.cache_clear()
            self._assert_rejected("unavailable_nltk_resources")
            (corpora / "stopwords.zip").write_bytes(b"broken")
            self._assert_rejected("unavailable_nltk_resources")
            download.assert_not_called()

    def test_home_page(self):
        response = create_app(self.settings).test_client().get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Movie Sentiment Analysis", response.data)
        self.assertIn(b'name="text"', response.data)

    def test_predict_route(self):
        client = create_app(self.settings).test_client()
        for text, expected in ((POSITIVE, b"Positive"), (NEGATIVE, b"Negative")):
            response = client.post("/predict", data={"text": text})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "text/html")
            self.assertIn(expected, response.data)

    def test_json_matches_both_native_predictions_and_probabilities(self):
        client = create_app(self.settings).test_client()
        model, vec = self.inputs["classifier"], self.inputs["vectorizer"]
        for text, expected in ((POSITIVE, "positive"), (NEGATIVE, "negative")):
            features = vec.transform([normalize_training_review(text)])
            label = int(model.predict(features)[0])
            values = dict(zip(model.classes_, model.predict_proba(features)[0]))
            response = client.post("/predict", json={"review": text})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json(), {
                "label": label, "sentiment": expected, "confidence": values[label],
                "positive_probability": values[self.info["positive_label"]],
            })
            repeat = client.post("/predict", json={"review": text})
            self.assertEqual(response.get_json(), repeat.get_json())
            self.assertNotEqual(response.headers["X-Request-ID"], repeat.headers["X-Request-ID"])

    def test_probability_mapping_uses_class_order(self):
        self.assertEqual(serving._probabilities([1, 0], [0.75, 0.25]), {1: 0.75, 0: 0.25})
        for invalid in ([1], [0.1, 0.1], [float("nan"), 0.5], [-0.1, 1.1]):
            with self.assertRaises(ValueError):
                serving._probabilities([0, 1], invalid)

    def test_training_parity_at_vectorizer_and_sparse_prediction(self):
        client = create_app(self.settings).test_client()
        vec = type(self.inputs["vectorizer"])
        transform = vec.transform
        with (patch.object(vec, "transform", autospec=True, side_effect=transform) as spy,
              patch.object(vec, "fit", side_effect=AssertionError),
              patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError),
              patch.object(serving, "check_matrix", wraps=serving.check_matrix) as check):
            for text in ("<b>wonderful</b> stories", "dull https://example.invalid/q",
                         "not only lively but wonderful", "I can't wait", "wasn't boring",
                         "Film2go wouldn't recommend"):
                with self.subTest(text=text):
                    response = client.post("/predict", json={"review": text})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(spy.call_args.args[1], [normalize_training_review(text)])
                    self.assertTrue(sparse.isspmatrix_csr(check.call_args.args[0]))

    def test_invalid_http_requests_skip_inference(self):
        client = create_app(self.settings).test_client()
        cases = [
            ({"json": {}}, 400, "missing_review"),
            ({"json": ["review"]}, 400, "invalid_body"),
            ({"data": {"review": POSITIVE}}, 400, "missing_review"),
            ({"data": {"text": ["a", "b"]}}, 400, "invalid_body"),
            ({"data": "xxx", "content_type": "application/json"}, 400, "invalid_json"),
            ({"data": b"\xff", "content_type": "application/json"}, 400, "invalid_json"),
            ({"data": POSITIVE, "content_type": "text/plain"}, 415, "unsupported_media_type"),
            ({"data": b"x" * (MAX_BODY_BYTES + 1), "content_type": "application/json"},
             413, "request_too_large"),
            ({"json": {"review": "x" * (MAX_REVIEW_CHARS + 1)}}, 413, "request_too_large"),
            ({"json": {"review": ""}}, 400, "empty_review"),
            ({"json": {"review": "\t \n"}}, 400, "empty_review"),
            ({"json": {"review": "\ud800"}}, 400, "invalid_review"),
        ]
        for invalid in (None, True, 1, 1.2, [POSITIVE], {"value": POSITIVE}):
            cases.append(({"json": {"review": invalid}}, 400, "invalid_review_type"))
        with patch("flask_app.app.predict_review") as predict:
            for index, (kwargs, status, category) in enumerate(cases):
                with self.subTest(case=index):
                    response = client.post("/predict", **kwargs)
                    self.assertEqual(response.status_code, status)
                    self.assertEqual(response.get_json(), {"error": {"code": category}})
            predict.assert_not_called()
        self.assertEqual(client.get("/health/ready").status_code, 200)

    def test_malformed_input_does_not_disable_a_healthy_model(self):
        client = create_app(self.settings).test_client()
        malformed = client.post("/predict", json={"review": "<![garbage]>"})
        self.assertEqual(malformed.status_code, 400)
        self.assertEqual(malformed.get_json(), {"error": {"code": "invalid_review"}})
        with patch("flask_app.app._review_input", side_effect=OSError("private input error")):
            interrupted = client.post("/predict", json={"review": POSITIVE})
        self.assertEqual(interrupted.status_code, 400)
        self.assertEqual(interrupted.get_json(), {"error": {"code": "invalid_body"}})
        self.assertEqual(client.get("/health/ready").status_code, 200)
        self.assertEqual(client.post("/predict", json={"review": POSITIVE}).status_code, 200)

    def test_no_tokens_after_normalization(self):
        client = create_app(self.settings).test_client()
        with patch.object(type(self.inputs["vectorizer"]), "transform") as transform:
            for text in ("https://example.invalid/", "<br>123!!!", "the a"):
                response = client.post("/predict", json={"review": text})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.get_json(), {"error": {"code": "empty_review"}})
            transform.assert_not_called()
        self.assertEqual(client.get("/health/ready").status_code, 200)

    def test_privacy_on_success_invalid_json_and_model_exception(self):
        text = "<b>ConfidentialZebras</b> can't wait"
        with self.assertLogs("flask_app.app", level="INFO") as logs:
            client = create_app(self.settings).test_client()
            success = client.post("/predict?tag=privatequery", json={"review": text},
                                  headers={"X-Request-ID": "privateheader"})
            bad = client.post("/predict", data=text, content_type="application/json")
            with patch.object(type(self.inputs["classifier"]), "predict",
                              side_effect=RuntimeError(text + self.settings[TRUST])):
                failed = client.post("/predict", json={"review": text})
            self.assertEqual(client.get("/health/ready").status_code, 503)
            self.assertEqual(client.get("/health/live").status_code, 200)
            self.assertEqual(client.post("/predict", json={"review": text}).status_code, 503)
        self.assertEqual([r.status_code for r in (success, bad, failed)], [200, 400, 500])
        self.assertEqual(failed.get_json(), {"error": {"code": "inference_failed"}})
        output = "\n".join(logs.output)
        for response in (success, bad, failed):
            self.assertIn(response.headers["X-Request-ID"], output)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            output += str(response.headers) + response.get_data(as_text=True)
        self.assertIn("duration_ms=", output)
        self.assertIn(self.info["release_id"], output)
        for private in ("confidentialzebra", "privatequery", "privateheader", "traceback",
                        self.settings[TRUST], str(self.directory), normalize_training_review(text)):
            self.assertNotIn(private.lower(), output.lower())

    def test_resource_failure_at_request_time_revokes_readiness(self):
        client = create_app(self.settings).test_client()
        with (patch.object(serving, "normalize_serving_review", side_effect=ResourceError("private")),
              self.assertLogs("flask_app.app", level="ERROR") as logs):
            response = client.post("/predict", json={"review": POSITIVE})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json(), {"error": {"code": "resources_unavailable"}})
        self.assertNotIn("private", "\n".join(logs.output))
        self.assertEqual(client.get("/health/ready").status_code, 503)


if __name__ == "__main__":
    unittest.main()
