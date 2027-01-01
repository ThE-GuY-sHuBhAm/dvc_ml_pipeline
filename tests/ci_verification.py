"""Run only the credential-free verification suites. Never discover the registry tests."""

from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import re
import sys
import unittest


SUITES = {
    "policy": ("test_workflow_security",),
    "regression": (
        "test_model_contract", "test_dataset_integrity", "test_sparse_features",
        "test_dvc_graph", "test_pipeline_failures", "test_text_preprocessing",
        "test_preprocessing_parity", "test_nltk_resources", "test_training_workflow",
        "test_connected_cv", "test_effective_training", "test_flask_app",
    ),
    "frontend": ("test_frontend",),
    "container": ("test_container",),
}
# These tests deliberately open a specific ignored experiment. They remain
# part of the local acceptance suite, even when CI runs on the same machine.
LOCAL_ONLY = {
    "tests.test_flask_app.FlaskAppTests.test_real_wp08b_candidate_rejected_before_deserialization",
    "tests.test_container.LocalDockerTests.test_wp08b_rejection",
}
REQUIRED = {
    "policy": {"test_workflow_policy"},
    "regression": {"test_unapproved_or_wrong_approval_never_deserializes",
                   "test_approved_environment_initializes_once"},
    "frontend": {"test_browser"},
    "container": {"test_runtime_inventory", "test_approved_and_restart", "test_unapproved",
                  "test_corrupt", "test_missing_resources"},
}


def cases(suite):
    for member in suite:
        if isinstance(member, unittest.TestSuite):
            yield from cases(member)
        else:
            yield member


def collect(group):
    tests = []
    for module in SUITES[group]:
        loaded = unittest.defaultTestLoader.loadTestsFromName("tests." + module)
        selected = [test for test in cases(loaded) if test.id() not in LOCAL_ONLY]
        if not selected:
            raise RuntimeError("Empty verification module: " + module)
        tests.extend(selected)
    names = {test.id().rsplit(".", 1)[-1] for test in tests}
    if not REQUIRED[group] <= names:
        raise RuntimeError("Mandatory verification test missing")
    return unittest.TestSuite(tests)


def run(group):
    if sys.version_info[:3] != (3, 11, 9):
        raise SystemExit("Verification requires Python 3.11.9")
    if group == "container" and not os.environ.get("WP10_IMAGE"):
        raise SystemExit("Container verification requires a locally built WP10_IMAGE")
    # Assertion details can contain input, paths or environment information.
    # Keep only totals and test identifiers. Reproduce failures locally for detail.
    result = unittest.TestResult()
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        collect(group).run(result)
    passed = result.testsRun > 0 and result.wasSuccessful() and not result.skipped
    report = (f"{group} - {'PASS' if passed else 'FAIL'} | {result.testsRun} run, "
              f"{len(result.failures)} failed, {len(result.errors)} errors, "
              f"{len(result.skipped)} skipped")
    print(report)
    for test, _ in result.failures + result.errors + result.skipped:
        print("Check:", re.sub(r"[^a-zA-Z0-9_.]", "_", test.id().split(" ", 1)[0])[:160])
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
            summary.write(report + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SUITES:
        raise SystemExit("Choose policy, regression, frontend or container")
    sys.exit(run(sys.argv[1]))
