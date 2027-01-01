"""Closed, canonical JSON schema for local IMDb release bundles, version 1."""

from datetime import datetime
from hashlib import sha256
import json
import math
import platform
import re

import nltk
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import GradientBoostingClassifier

from pipeline_contract import CLASS_MAP, ContractError
from review_text.version import PREPROCESSING_VERSION


MODEL = "model.pkl"
VECTORIZER = "vectorizer.pkl"
REPORT = "evaluation.json"
MANIFEST = "manifest.json"
PROTOCOL = 4
SERIALIZATION = {
    "format": "pickle", "protocol": PROTOCOL,
    "classifier": "sklearn.ensemble.GradientBoostingClassifier",
    "vectorizer": "sklearn.feature_extraction.text.TfidfVectorizer",
}
METRICS = {"accuracy", "precision", "recall", "f1_score", "roc_auc"}
TRAINING_FIELDS = {"preprocessing_version", "environment", "source", "dataset", "features", "sha256"}
MANIFEST_FIELDS = TRAINING_FIELDS | {
    "schema_version", "release_id", "created_utc", "serialization", "parameters",
    "classes", "class_map", "positive_label", "metrics",
}


class BundleError(ContractError):
    """The candidate or the independent trust policy failed verification."""


def runtime_versions() -> dict:
    return {
        "python": platform.python_version(), "scikit-learn": sklearn.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "nltk": nltk.__version__,
    }


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise BundleError(message)


def require_hash(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "Expected SHA-256 digest")


def keys(obj, expected, name):
    require(type(obj) is dict and set(obj) == set(expected), f"Invalid {name} fields")


def canonical(obj) -> bytes:
    try:
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise BundleError("Invalid JSON value") from exc


def parse_json(data: bytes) -> dict:
    try:
        obj = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise BundleError("Invalid JSON document") from exc
    # Re-encoding also rejects duplicate keys, BOMs, alternative encodings and NaNs.
    require(type(obj) is dict and canonical(obj) == data, "Noncanonical JSON document")
    return obj


def release_id(manifest: dict) -> str:
    payload = {k: v for k, v in manifest.items() if k != "release_id"}
    return "sha256:" + digest(canonical(payload))


def _check_parameters(params, count):
    keys(params, {"classifier", "vectorizer"}, "training parameters")
    model = params["classifier"]
    keys(model, GradientBoostingClassifier().get_params(deep=False), "classifier parameters")
    require(all(type(v) in (str, int, float, bool, type(None)) for v in model.values()),
            "Expected scalar classifier parameters")
    require(type(model["random_state"]) is int and 0 <= model["random_state"] < 2**32
            and type(model["n_estimators"]) is int and model["n_estimators"] > 0
            and type(model["learning_rate"]) in (float, int) and model["learning_rate"] > 0,
            "Invalid classifier configuration")
    vec = params["vectorizer"]
    keys(vec, {"max_features", "ngram_range"}, "TF-IDF parameters")
    limit, bounds = vec["max_features"], vec["ngram_range"]
    require((limit is None or (type(limit) is int and limit >= count))
            and type(bounds) is list and len(bounds) == 2 and all(type(i) is int for i in bounds)
            and 1 <= bounds[0] <= bounds[1], "Invalid TF-IDF configuration")


def check_manifest(info: dict) -> None:
    keys(info, MANIFEST_FIELDS, "manifest")
    require(type(info["schema_version"]) is int and info["schema_version"] == 1,
            "Unsupported schema version")
    require(canonical(info["serialization"]) == canonical(SERIALIZATION),
            "Unsupported serialization")
    require(info["preprocessing_version"] == PREPROCESSING_VERSION == "text-v2",
            "Unsupported preprocessing version")
    require(info["environment"] == runtime_versions(), "Dependency environment mismatch")
    try:
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        created = datetime.strptime(info["created_utc"], fmt)
        require(created.strftime(fmt) == info["created_utc"], "Invalid creation time")
    except (TypeError, ValueError) as exc:
        raise BundleError("Invalid UTC creation time") from exc

    source = info["source"]
    keys(source, {"git_revision", "dirty"}, "source")
    revision = source["git_revision"]
    require(type(revision) is str and re.fullmatch(r"[0-9a-f]{40}([0-9a-f]{24})?", revision)
            and int(revision, 16) and type(source["dirty"]) is bool, "Invalid Git provenance")
    dataset = info["dataset"]
    hashes = ("source_sha256", "split_sha256", "train_order_sha256", "test_order_sha256")
    keys(dataset, {"kind", *hashes}, "dataset")
    require(dataset["kind"] in ("synthetic", "imdb"), "Invalid dataset kind")
    for name in hashes:
        require_hash(dataset[name])
    require(dataset["train_order_sha256"] != dataset["test_order_sha256"],
            "Training and evaluation identities must differ")

    features = info["features"]
    keys(features, {"format", "dtype", "count", "vocabulary_sha256"}, "features")
    require(features["format"] == "csr" and features["dtype"] == "float64"
            and type(features["count"]) is int and features["count"] > 0, "Invalid feature schema")
    require_hash(features["vocabulary_sha256"])
    _check_parameters(info["parameters"], features["count"])
    require(canonical(info["classes"]) == b"[0,1]"
            and canonical(info["class_map"]) == canonical(CLASS_MAP)
            and type(info["positive_label"]) is int and info["positive_label"] == CLASS_MAP["positive"],
            "Incompatible sentiment classes")
    keys(info["metrics"], METRICS, "evaluation metrics")
    for value in info["metrics"].values():
        require(type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value),
                "Invalid evaluation metric")
    keys(info["sha256"], {MODEL, VECTORIZER, REPORT}, "artifact names")
    for value in info["sha256"].values():
        require_hash(value)
    require(info["release_id"] == release_id(info), "Invalid release identity")


def expected_report(info: dict) -> dict:
    """Bind metrics to this exact pair and the independent evaluation partition."""
    return {
        "metrics": info["metrics"], "positive_label": info["positive_label"],
        "test_order_sha256": info["dataset"]["test_order_sha256"],
        "sha256": {key: info["sha256"][key] for key in (MODEL, VECTORIZER)},
    }
