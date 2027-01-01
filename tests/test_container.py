"""Opt-in local Docker checks. No ports, external network, registry or real inference."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("WP10_IMAGE")
CONTEXT = os.environ.get("WP10_CONTEXT", "default")
TRUST = "IMDB_TRUSTED_MANIFEST_SHA256"
APPROVAL = "IMDB_APPROVED_MANIFEST_SHA256"
PROBE = Path(__file__).with_name("container_probe.py").read_text(encoding="utf-8")
RESTRICT = ("--network=none", "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--pids-limit=128", "--memory=1536m",
            "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777")


def docker(*args, env=None, data=None):
    result = subprocess.run(["docker", "--context", CONTEXT, *args], input=data, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=env, timeout=130, check=False)
    if result.returncode:
        # Keep inspect output, paths and credentials out of the test report.
        raise RuntimeError(f"Docker {args[0]} failed with exit {result.returncode}")
    return result.stdout.strip()


def pins(name):
    return {line.split()[0].lower() for line in (ROOT / name).read_text().splitlines()
            if line.strip() and not line.startswith("#")}


class PackagingTests(unittest.TestCase):
    def test_complete_pinned_runtime(self):
        lock = "flask_app/requirements-linux.lock"
        expected = pins("flask_app/requirements.txt") | {"defusedxml==0.7.1", "waitress==3.0.2"}
        self.assertEqual(pins(lock), expected)
        self.assertTrue(expected <= pins("requirements.txt") | pins("requirements.lock.txt"))
        for line in (ROOT / lock).read_text().splitlines():
            if not line.startswith("#"):
                self.assertRegex(line, r"^\S+==\S+ --hash=sha256:[a-f0-9]{64}$")

    def test_context_is_allowlisted(self):
        rules = (ROOT / ".dockerignore").read_text().splitlines()
        self.assertEqual(next(r for r in rules if r and not r.startswith("#")), "**")
        for rule in rules:
            if rule.startswith("!"):
                self.assertNotRegex(rule, r"[*?]|\.git|\.env|\.pkl|/data|/models|venv|mlruns")


# Stop the process immediately if a rejected candidate reaches either loader.
# Every other part of this run uses the image's normal serving code.
GUARD = """
import os, pickle, model_contract
def forbidden(*args, **kwargs):
    os._exit(91)
pickle.loads = forbidden
model_contract.load_verified_model_bundle = forbidden
from flask_app.wsgi import serve
serve()
"""


@unittest.skipUnless(IMAGE, "Set WP10_IMAGE to test a reviewed local build")
class LocalDockerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        host = docker("context", "inspect", CONTEXT, "--format", "{{.Endpoints.docker.Host}}")
        if not host.startswith(("unix:///", "npipe:////./pipe/")):
            raise RuntimeError("Only local Docker engines are supported")
        cls.image = docker("image", "inspect", IMAGE, "--format", "{{.Id}}")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", cls.image):
            raise RuntimeError("Expected an existing local image")
        config = json.loads(docker("image", "inspect", cls.image, "--format", "{{json .Config}}"))
        if config["User"] != "10001:10001" or any(
                item.startswith(("IMDB_", "AWS_", "DAGSHUB_", "NLTK_DATA=", "PORT="))
                for item in config["Env"]):
            raise RuntimeError("Image identity or external configuration check failed")
        from model_contract import create_model_bundle
        from tests.test_model_contract import synthetic_fit
        temp = TemporaryDirectory(prefix="wp10-synthetic-")
        cls.addClassCleanup(temp.cleanup)
        cls.bundle = Path(temp.name).resolve() / "bundle"
        inputs, _, _ = synthetic_fit()
        meta = create_model_bundle(cls.bundle, **inputs)
        if meta.manifest["dataset"]["kind"] != "synthetic":
            raise RuntimeError("Only synthetic test approval is permitted")
        cls.pin = meta.manifest_sha256

    @contextmanager
    def container(self, directory, trusted, *, approved=False, resources="/opt/nltk_data"):
        settings = {"IMDB_BUNDLE_DIR": "/bundle", TRUST: trusted, "IMDB_SCHEMA_VERSION": "1",
                    "IMDB_PREPROCESSING_VERSION": "text-v2", "NLTK_DATA": resources,
                    "PORT": "8123"}
        if approved:
            if directory.parent != self.bundle.parent or trusted != self.pin:
                raise ValueError("Approval is confined to this temporary fixture")
            settings[APPROVAL] = self.pin
        args = [item for name in settings for item in ("--env", name)]
        command = [self.image] if approved else ["--entrypoint", "python", self.image, "-B", "-c", GUARD]
        cid = docker("create", "--pull=never", *RESTRICT, "--mount",
                     f"type=bind,source={directory},target=/bundle,readonly",
                     *args, *command, env={**os.environ, **settings})
        if not re.fullmatch("[a-f0-9]{64}", cid):
            raise RuntimeError("Unexpected Docker create response")
        try:
            yield cid
        finally:
            docker("rm", "--force", cid)

    def exercise(self, cid, category=None, *, check_health=True):
        start = time.monotonic()
        docker("start", cid)
        start_ms = round((time.monotonic() - start) * 1000)
        mode = "unready" if category else "ready"
        result = json.loads(docker("exec", "-i", cid, "python", "-B", "-", mode, data=PROBE))
        expected = "unhealthy" if category else "healthy"
        if check_health:
            deadline = time.monotonic() + 45
            while docker("inspect", cid, "--format", "{{.State.Health.Status}}") != expected:
                if time.monotonic() > deadline:
                    self.fail("Docker health did not converge")
                time.sleep(1)
        stop = time.monotonic()
        docker("stop", "--time", "15", cid)
        stop_ms = round((time.monotonic() - stop) * 1000)
        self.assertEqual(docker("inspect", cid, "--format", "{{.State.ExitCode}}"), "0")
        logs = docker("logs", cid)
        self.assertTrue("listener_stopped" in logs and "drain_timeout" not in logs)
        self.assertFalse(any(s in logs for s in ("dull boring", "wonderful lively",
                                                 "privateprobe", self.pin, "Traceback")))
        if category:
            self.assertTrue("category=" + category in logs)
        else:
            self.assertTrue("serving_ready" in logs)
        print(mode, category or "approved synthetic", dict(result, start_ms=start_ms, stop_ms=stop_ms))

    def test_runtime_inventory(self):
        paths = ["flask_app/app.py", "flask_app/serving.py", "flask_app/wsgi.py",
                 "flask_app/templates/index.html", "flask_app/static/analyzer.css",
                 "flask_app/static/analyzer.js", "flask_app/static/film.svg",
                 "flask_app/static/cinema.svg", "model_contract.py", "model_manifest.py",
                 "pipeline_contract.py", "sparse_features.py", "review_text/__init__.py",
                 "review_text/adapters.py", "review_text/normalization.py",
                 "review_text/resources.py", "review_text/version.py"]
        expected = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
        script = """
from pathlib import Path
import hashlib, importlib.metadata as metadata, json, sys
assert sys.version_info[:3] == (3, 11, 9)
assert Path.cwd() == Path('/app')
files = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in Path('.').rglob('*') if p.is_file()}
versions = [dist.metadata["Name"].lower() + '==' + dist.version for dist in metadata.distributions()]
print(json.dumps([files, versions]))
"""
        files, versions = json.loads(docker("run", "--rm", "--pull=never", *RESTRICT,
                                          "--entrypoint", "python", self.image, "-B", "-c", script))
        self.assertEqual(files, expected)
        self.assertTrue(pins("flask_app/requirements-linux.lock") <= set(versions))

    def test_missing_version_exits_before_listening(self):
        cid = docker("create", "--pull=never", *RESTRICT, "--env", "PORT=8123",
                     "--env", "NLTK_DATA=/opt/nltk_data", self.image)
        self.assertRegex(cid, r"^[a-f0-9]{64}$")
        try:
            docker("start", cid)
            self.assertNotEqual(docker("wait", cid), "0")
            self.assertIn("Missing required setting IMDB_SCHEMA_VERSION", docker("logs", cid))
        finally:
            docker("rm", "--force", cid)

    def test_approved_and_restart(self):
        with self.container(self.bundle, self.pin, approved=True) as cid:
            self.exercise(cid)
            self.exercise(cid)
            self.assertEqual(docker("logs", cid).count("serving_ready"), 2)

    def test_corrupt(self):
        copy = self.bundle.parent / "corrupt"
        shutil.copytree(self.bundle, copy)
        (copy / "vectorizer.pkl").write_bytes(b"corrupt")
        with self.container(copy, self.pin, approved=True) as cid:
            self.exercise(cid, "invalid_artifact_checksum", check_health=False)

    def test_missing_resources(self):
        with self.container(self.bundle, self.pin, approved=True, resources="/absent") as cid:
            self.exercise(cid, "unavailable_nltk_resources", check_health=False)

    def test_unapproved(self):
        with self.container(self.bundle, self.pin) as cid:
            self.exercise(cid, "unapproved_candidate")

    def test_wp08b_rejection(self):
        run = ROOT / "ml-pipeline-imdb-movies-review/data/wp08b-run/run_3947e756"
        if not run.exists():
            self.skipTest("Ignored WP-08B run unavailable")
        record = json.loads((run / "run_report.json").read_bytes())["release"]
        self.assertEqual(record["status"], "candidate")
        directory = run / "candidate_bundle"
        digest = hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
        self.assertTrue(record["manifest_sha256"] == digest)
        with self.container(directory, record["manifest_sha256"]) as cid:
            self.exercise(cid, "unapproved_candidate", check_health=False)
            self.assertFalse(digest in docker("logs", cid))


if __name__ == "__main__":
    unittest.main()
