"""Synthetic WP-10.1 integration tests. No external server or real release."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from werkzeug.serving import make_server, WSGIRequestHandler

from model_contract import create_model_bundle
from tests.test_flask_app import create_app
from tests.test_model_contract import synthetic_fit


class QuietHandler(WSGIRequestHandler):
    def log_request(self, code="-", size="-"):
        pass


class FrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(prefix="synthetic-frontend-")
        cls.addClassCleanup(temp.cleanup)
        cls.temp = Path(temp.name)
        directory = cls.temp / "bundle"
        inputs, _, _ = synthetic_fit()
        release = create_model_bundle(directory, **inputs)
        if release.manifest["dataset"]["kind"] != "synthetic":
            raise RuntimeError("Expected a synthetic fixture")
        cls.app = create_app({
            "IMDB_BUNDLE_DIR": str(directory),
            "IMDB_TRUSTED_MANIFEST_SHA256": release.manifest_sha256,
            "IMDB_APPROVED_MANIFEST_SHA256": release.manifest_sha256,
        })
        cls.client = cls.app.test_client()

    def test_browser(self):
        chrome = os.environ.get("FRONTEND_CHROME") or shutil.which("chromium") or shutil.which("google-chrome")
        if not chrome or not shutil.which("node"):
            self.skipTest("Set FRONTEND_CHROME and provide Node 22+ for the browser checks")
        server = make_server("127.0.0.1", 0, self.app, request_handler=QuietHandler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            subprocess.run(["node", str(Path(__file__).with_name("frontend_browser.mjs")),
                            chrome, str(self.temp / "profile"), f"http://127.0.0.1:{server.server_port}"],
                           check=True, timeout=120)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_homepage_and_keyboard_semantics(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        text = page.get_data(as_text=True)
        for token in ('name="viewport"', '<label for="review">', 'name="text"',
                      'aria-live="polite"', 'role="status"', 'role="alert"',
                      'aria-describedby="limit feedback"', 'aria-keyshortcuts="Control+Enter Meta+Enter"',
                      '<button type="submit"', 'type="reset"', 'id="probabilities" hidden',
                      'id="prediction" data-label="" hidden', 'action="/predict"'):
            self.assertIn(token, text)
        self.assertNotIn("maxlength=", text)
        self.assertNotIn("https://", text)

    def test_assets_are_served_locally(self):
        html = self.client.get("/").get_data(as_text=True)
        for name, marker in (("cinema.svg", "<svg"), ("film.svg", "<svg"),
                             ("analyzer.js", "TextEncoder"), ("analyzer.css", "prefers-reduced-motion")):
            with self.subTest(name=name):
                path = "/static/" + name
                self.assertIn(path, html)
                with self.client.get(path) as response:
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(marker, response.get_data(as_text=True))

    def test_unchanged_health_contract(self):
        for name, status in (("live", "alive"), ("ready", "ready")):
            response = self.client.get("/health/" + name)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json(), {"status": status})

    def test_native_form_renders_only_real_class(self):
        for label, review, name in ((0, "dull boring plot", "Negative"),
                                    (1, "wonderful lively story", "Positive")):
            response = self.client.post("/predict", data={"text": review})
            self.assertEqual(response.status_code, 200)
            html = response.get_data(as_text=True)
            self.assertIn(f'id="sentiment">{name}</h3>', html)
            self.assertIn(f'id="label">Class {label}</span>', html)
            self.assertIn('id="probabilities" hidden', html)
            self.assertNotIn(review, html)

    def test_json_fields_and_prediction_scores(self):
        for review, label in (("dull boring plot", 0), ("wonderful lively story", 1)):
            result = self.client.post("/predict", json={"review": review}).get_json()
            self.assertEqual(set(result), {"sentiment", "label", "confidence", "positive_probability"})
            self.assertEqual(result["label"], label)
            self.assertEqual(result["sentiment"], ("negative", "positive")[label])
            positive = result["positive_probability"]
            self.assertAlmostEqual(result["confidence"], positive if label else 1 - positive)

    def test_limits_and_missing_input(self):
        for body, expected in (({}, 400), ({"review": " "}, 400), ({"review": ""}, 400),
                               ({"review": "x" * 10001}, 413), ({"review": "a", "pad": "x"*65536}, 413)):
            self.assertEqual(self.client.post("/predict", json=body).status_code, expected)
        self.assertEqual(self.client.get("/health/ready").status_code, 200)

    def test_unready_model_returns_no_prediction(self):
        with self.assertLogs("flask_app.app", level="ERROR"):
            offline = create_app({}).test_client()
            self.assertEqual(offline.get("/").status_code, 200)
            self.assertEqual(offline.get("/health/ready").status_code, 503)
            response = offline.post("/predict", json={"review": "synthetic example"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json(), {"error": {"code": "model_not_ready"}})

    def test_content_never_echoed_or_logged(self):
        text = '<img id="secretcanary" src=x> SecretCanary wonderful story'
        with self.assertLogs("flask_app.app", level="INFO") as logs:
            for request in ({"data": {"text": text}}, {"json": {"review": text}}):
                response = self.client.post("/predict", **request)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("secretcanary", response.get_data(as_text=True).lower())
        self.assertNotIn("secretcanary", " ".join(logs.output).lower())
