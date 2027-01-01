"""Closed CI policy for the engineering tree. Inspect data only, never run a step."""

from copy import deepcopy
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml
from yaml.tokens import AliasToken, AnchorToken, DirectiveToken, TagToken


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
BRANCHES = ["master", "engineering/preprocessing-v2"]
EVENTS = {
    "push": {"branches": BRANCHES},
    "pull_request": {"branches": BRANCHES},
    "workflow_dispatch": {},
}
CONCURRENCY = {
    "group": "verify-${{ github.event_name }}-${{ github.ref }}",
    "cancel-in-progress": True,
}
ACTIONS = [
    {"name": "Check out source without retaining credentials",
     "uses": "actions/checkout@a37ce9120846195fa4ece8f58b268e6043cb2f26",
     "with": {"persist-credentials": False, "fetch-depth": 1}},
    {"name": "Select Python 3.11.9",
     "uses": "actions/setup-python@7f4fc3e22c37d6ff65e88745f38bd3157c663f7c",
     "with": {"python-version": "3.11.9"}},
]
# Shell is not a list of words. Require exact reviewed multiline blocks, including
# substitutions and redirections. Pin the parsed scalar so CRLF checkouts work.
BLOCKS = {
    "Verify build inputs and install locked wheels":
        "d97719c78c0f4935865c458228f20a2676d1f042fdf6369cf110e27d8337c45e",
    "Verify English corpus inputs":
        "eaf49aa7632ccc43300bb96cea1426d69e3271d6fc96559b800b8ea165017659",
    "Check the frontend in local Chromium":
        "2893c454a346c7dca6c370ae11cba376cd531160ad5517e8273d5bb91ce0fbe6",
    "Build the local verification image":
        "dc9e2d523e7b8f0f5d9781ecc99ffe6ac6ece43f0c730661a643175bd8bfa4af",
}
COMMANDS = {
    "Enforce workflow policy": "python -B -m tests.ci_verification policy",
    "Run synthetic regressions and Flask serving checks": "python -B -m tests.ci_verification regression",
    "Verify image contents, health and candidate rejection": "python -B -m tests.ci_verification container",
}
ORDER = [
    "Verify build inputs and install locked wheels",
    "Enforce workflow policy",
    "Verify English corpus inputs",
    "Run synthetic regressions and Flask serving checks",
    "Check the frontend in local Chromium",
    "Build the local verification image",
    "Verify image contents, health and candidate rejection",
]


def require(value, message):
    if not value:
        raise ValueError(message)


class WorkflowLoader(yaml.SafeLoader):
    # PyYAML's default YAML 1.1 resolver reads the Actions key "on" as True.
    yaml_implicit_resolvers = {
        key: [(tag, pattern) for tag, pattern in items if tag != "tag:yaml.org,2002:bool"]
        for key, items in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }

    def construct_mapping(self, node, deep=False):
        require(all(key.tag == "tag:yaml.org,2002:str" and key.value != "<<" for key, _ in node.value),
                "Invalid key or YAML merge")
        keys = [key.value for key, _ in node.value]
        require(len(keys) == len(set(k.casefold() for k in keys)), "Duplicate YAML key")
        return super().construct_mapping(node, deep)


WorkflowLoader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(true|false)$"), list("tf"))


def parse(text):
    for token in yaml.scan(text, Loader=WorkflowLoader):
        require(not isinstance(token, (AliasToken, AnchorToken, DirectiveToken, TagToken)),
                "Unsupported YAML indirection")
    return yaml.load(text, Loader=WorkflowLoader)


def validate(workflow):
    require(set(workflow) == {"name", "on", "permissions", "concurrency", "jobs"},
            "Unexpected workflow keys")
    require(workflow["name"] == "Verification", "Unexpected workflow name")
    require(workflow["on"] == EVENTS, "Unexpected trigger, branch or input")
    require(workflow["permissions"] == {"contents": "read"}, "Only contents read is allowed")
    require(workflow["concurrency"] == CONCURRENCY and
            workflow["concurrency"]["cancel-in-progress"] is True, "Concurrency policy changed")
    require(set(workflow["jobs"]) == {"verify"}, "Unexpected job or downstream path")
    job = workflow["jobs"]["verify"]
    require(set(job) == {"runs-on", "timeout-minutes", "defaults", "steps"},
            "No job overrides, environments, services or reusable workflows")
    require(job["runs-on"] == "ubuntu-24.04" and job["timeout-minutes"] == 30,
            "Runner or timeout changed")
    require(job["defaults"] == {"run": {"shell": "bash"}}, "Unexpected shell")
    steps = job["steps"]
    require(isinstance(steps, list) and len(steps) == len(ORDER) + 2, "Unexpected step count")
    require(steps[:2] == ACTIONS and steps[0]["with"]["persist-credentials"] is False,
            "Unreviewed action, checkout or Python configuration")
    for step, name in zip(steps[2:], ORDER, strict=True):
        require(step.get("name") == name, "Verification step missing or out of order")
        container = name == ORDER[-1]
        keys = {"name", "run", "env"} if container else {"name", "run"}
        require(set(step) == keys, f"Unexpected directives on {name}")
        if container:
            require(step["env"] == {"WP10_CONTEXT": "default", "WP10_IMAGE": "imdb-serving:ci"},
                    "Only the local verification image is allowed")
        body = step["run"]
        require(type(body) is str and "${{" not in body, "No expression interpolation in shell")
        if name in COMMANDS:
            require(body == COMMANDS[name], f"Unreviewed command for {name}")
        else:
            require(hashlib.sha256(body.encode()).hexdigest() == BLOCKS[name],
                    f"Review changed shell block for {name}")


def inventory(directory):
    paths = list(directory.iterdir())
    require(not directory.is_symlink() and len(paths) == 1 and paths[0].name == "ci.yaml"
            and paths[0].is_file() and not paths[0].is_symlink(), "Unexpected workflow files")
    return parse(paths[0].read_text(encoding="utf-8"))


class WorkflowSecurityTests(unittest.TestCase):
    def setUp(self):
        self.workflow = inventory(WORKFLOWS)
        self.job = self.workflow["jobs"]["verify"]
        self.steps = self.job["steps"]

    def rejects(self, change):
        candidate = deepcopy(self.workflow)
        change(candidate)
        with self.assertRaises(ValueError):
            validate(candidate)

    def test_workflow_policy(self):
        validate(self.workflow)

    def test_duplicate_keys_aliases_and_ambiguous_triggers(self):
        self.assertEqual(parse("on: push"), {"on": "push"})
        for text in ("on: push\non: release", "permissions: {}\nPermissions: write-all",
                     "jobs: &jobs {}\ncopy: *jobs", "jobs: {<<: {}}", "on: !!str release"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse(text)

    def test_new_workflows_require_review(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "ci.yaml").write_text("on: push")
            (folder / "release.yml").write_text("on: release")
            with self.assertRaises(ValueError):
                inventory(folder)

    def test_only_selected_branches_and_input_free_dispatch(self):
        for event in ("pull_request_target", "workflow_run", "workflow_call", "release",
                      "schedule", "repository_dispatch", "issue_comment", "merge_group"):
            with self.subTest(event=event):
                self.rejects(lambda w: w["on"].update({event: {}}))
        self.rejects(lambda w: w["on"]["push"].update(tags=["*"]))
        self.rejects(lambda w: w["on"]["pull_request"].update(branches=["**"]))
        self.rejects(lambda w: w["on"]["workflow_dispatch"].update(inputs={"release": {}}))

    def test_no_permission_escalation_or_release_environment(self):
        self.rejects(lambda w: w.pop("permissions"))
        for key in ("contents", "packages", "deployments", "id-token", "actions"):
            self.rejects(lambda w: w["permissions"].update({key: "write"}))
        for key, value in (("permissions", "write-all"), ("secrets", "inherit"),
                           ("environment", "production"), ("runs-on", "self-hosted")):
            self.rejects(lambda w: w["jobs"]["verify"].update({key: value}))

    def test_no_untrusted_metadata_or_credentials(self):
        self.rejects(lambda w: w.update(env={"KEY": "${{ secrets.RELEASE }}"}))
        for expression in ("github.event.pull_request.title", "github.head_ref",
                           "github.event.head_commit.message", "secrets.PUBLISH"):
            self.rejects(lambda w: w["jobs"]["verify"]["steps"][3].update(
                run="echo ${{ " + expression + " }}"))
        self.rejects(lambda w: w["jobs"]["verify"]["steps"][-1]["env"].update(
            TOKEN="${{ github.token }}"))

    def test_actions_pinned_and_checkout_credentials_removed(self):
        for step in self.steps[:2]:
            self.assertRegex(step["uses"], r"^actions/[a-z-]+@[0-9a-f]{40}$")
        self.rejects(lambda w: w["jobs"]["verify"]["steps"][0]["with"].update(
            {"persist-credentials": True}))
        self.rejects(lambda w: w["jobs"]["verify"]["steps"][1].update(uses="actions/setup-python@v4"))

    def test_training_registry_publication_and_deployment_commands_rejected(self):
        # Mutation strings are data. No command is evaluated by this test.
        for command in ("dvc pull", "dvc repro", "python -m unittest discover",
                        "python -m unittest tests.test_model", "python run_effective_experiment.py",
                        "python register_model.py", "python promote_model.py", "mlflow run .",
                        "aws s3 sync", "docker login", "docker push example", "kubectl apply",
                        "bash helper.sh", "docker buildx build --push ."):
            with self.subTest(command=command):
                self.rejects(lambda w: w["jobs"]["verify"]["steps"][5].update(
                    run=self.steps[5]["run"] + "\n" + command))

    def test_no_artifact_handoff_or_new_jobs(self):
        for action in ("actions/upload-artifact@v4", "actions/download-artifact@v4",
                       "docker/login-action@v2", "./.github/actions/release"):
            self.rejects(lambda w: w["jobs"]["verify"]["steps"].append({"uses": action}))
        self.rejects(lambda w: w["jobs"].update(publish={"needs": "verify"}))
        self.rejects(lambda w: w["concurrency"].update({"cancel-in-progress": False}))

    def test_required_checks_cannot_be_skipped_or_replaced(self):
        for index in range(2, len(self.steps)):
            self.rejects(lambda w: w["jobs"]["verify"]["steps"][index].update(
                {"continue-on-error": True}))
            self.rejects(lambda w: w["jobs"]["verify"]["steps"][index].update({"if": "false"}))
        self.rejects(lambda w: w["jobs"]["verify"]["steps"].pop())
        self.rejects(lambda w: w["jobs"]["verify"]["steps"][-2].update(
            run=self.steps[-2]["run"].replace("type=docker", "type=registry")))

    def test_build_context_and_lock_integrity(self):
        setup = self.steps[2]["run"]
        for name in ("Dockerfile", ".dockerignore", "flask_app/requirements-linux.lock"):
            path = ROOT / name
            self.assertFalse(path.is_symlink())
            digest = hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
            self.assertIn(f"{digest}  {name}\n", setup)
        override = ROOT / "Dockerfile.dockerignore"
        self.assertFalse(override.exists() or override.is_symlink())
        recipe = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(recipe, r"(?m)^FROM python:3\.11\.9-slim-bookworm@sha256:[a-f0-9]{64}$")
        self.assertIn("USER 10001:10001", recipe)
        build = self.steps[-2]["run"]
        self.assertIn("docker buildx build", build)
        self.assertIn("--network none", build)
        self.assertIn("--output type=docker,rewrite-timestamp=true", build)

    def test_indirect_verification_entrypoint(self):
        runner = ROOT / "tests/ci_verification.py"
        self.assertFalse(runner.is_symlink())
        self.assertEqual(hashlib.sha256(runner.read_text(encoding="utf-8").encode()).hexdigest(),
                         "f71da9ae5ef29ad724e58d6ce4988fd5497b6ebb675142a2969f854425dcb5b4")
        from tests.ci_verification import LOCAL_ONLY, REQUIRED, SUITES
        self.assertNotIn("test_model", sum(SUITES.values(), ()))
        self.assertIn("test_flask_app", SUITES["regression"])
        self.assertEqual(SUITES["container"], ("test_container",))
        self.assertTrue({"test_unapproved", "test_approved_and_restart", "test_runtime_inventory"}
                        <= REQUIRED["container"])
        self.assertIn("test_unapproved_or_wrong_approval_never_deserializes", REQUIRED["regression"])
        self.assertEqual(len(LOCAL_ONLY), 2)
        self.assertTrue(all("wp08b" in name for name in LOCAL_ONLY))

    def test_ci_selection_excludes_local_artifacts_and_requires_synthetic_checks(self):
        from tests import ci_verification as ci

        def case(name):
            test = unittest.FunctionTestCase(lambda: None)
            test.id = lambda: name
            return test

        # Stand-ins let the policy run before provisioning corpora or Docker.
        for group in ("regression", "container"):
            items = [case(name) for name in ci.LOCAL_ONLY]
            items.extend(case("tests.example." + name) for name in ci.REQUIRED[group])
            with patch.object(unittest.defaultTestLoader, "loadTestsFromName", return_value=items):
                ids = {test.id() for test in ci.collect(group)}
                self.assertEqual(ids, {"tests.example." + name for name in ci.REQUIRED[group]})
                items.pop()
                with self.assertRaisesRegex(RuntimeError, "Mandatory"):
                    ci.collect(group)

    def test_ci_reports_failures_and_skips_without_fixture_details(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from tests import ci_verification as ci

        def fail():
            print("private-fixture-detail")
            raise AssertionError("private-fixture-detail")

        def skip():
            raise unittest.SkipTest("private-fixture-detail")

        with TemporaryDirectory() as temp:
            summary = Path(temp) / "report"
            for operation, reason in ((fail, "1 failed"), (skip, "1 skipped")):
                suite = unittest.TestSuite([unittest.FunctionTestCase(operation)])
                output = StringIO()
                with patch.object(ci, "collect", return_value=suite), redirect_stdout(output), \
                        patch.object(ci.os, "environ", {"GITHUB_STEP_SUMMARY": str(summary)}):
                    self.assertEqual(ci.run("regression"), 1)
                for report in (output.getvalue(), summary.read_text(encoding="utf-8")):
                    self.assertIn(reason, report)
                    self.assertNotIn("private-fixture-detail", report)


if __name__ == "__main__":
    unittest.main()
