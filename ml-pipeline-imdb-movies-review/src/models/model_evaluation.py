"""Evaluate one locally verified classifier. No registry or tracking calls."""

from pathlib import Path
import pickle
import sys

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

# DVC invokes this file by path, so include the repository root for shared code.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import model_manifest as schema
import pipeline_contract as contract
import sparse_features as storage


def verify_inputs() -> tuple[dict, dict]:
    """Check provenance before deserializing anything from the local workspace."""
    actual = contract.hashes(*contract.EVALUATION_INPUTS)
    features = contract.read_json(contract.FEATURES).get("sha256")
    record = contract.read_json(contract.TRAINING)
    training = record.get("sha256")
    if not isinstance(features, dict) or not isinstance(training, dict):
        raise contract.ContractError("Missing feature or training checksums")
    for path in (contract.TRAIN, contract.TRAIN_LABELS):
        digest = features.get(path.name)
        contract.require_digest(digest, path.name)
        if training.get(path.name) != digest:
            raise contract.ContractError("Training matrix or labels do not match the fitted feature set")
    for receipt, path in (
        (features, contract.TEST), (features, contract.TEST_LABELS),
        (features, contract.VECTORIZER), (training, contract.VECTORIZER),
        (training, contract.MODEL), (training, contract.FEATURES),
    ):
        if receipt.get(path.name) != actual[path.name]:
            raise contract.ContractError(f"Artifact checksum mismatch: {path}")
    fit = contract.read_json(contract.FIT)
    if (record.get("fit_sha256") != actual[contract.FIT.name] or record.get("fit") != fit
            or fit.get("schema_version") != 1):
        raise contract.ContractError("Fit receipt mismatch")
    pair = fit["bundle_training"]
    info = contract.read_json(contract.FEATURES)
    if (pair["sha256"] != {p.name: actual[p.name] for p in (contract.MODEL, contract.VECTORIZER)}
            or pair["environment"] != schema.runtime_versions()
            or pair["features"]["vocabulary_sha256"] != info["vocabulary_sha256"]
            or pair["dataset"]["test_order_sha256"] != info["partitions"]["test"]["order_sha256"]
            or pair["dataset"]["train_order_sha256"] != info["partitions"]["train"]["order_sha256"]
            or fit["inputs"][contract.PREPROCESSING.name] != info["preprocessing_sha256"]):
        raise contract.ContractError("Feature set or evaluation partition does not match fit")
    return actual, fit


def load_model(file_path: Path):
    with file_path.open("rb") as stream:
        return pickle.load(stream)


def evaluate_model(model, X_test, y_test, positive_label=1):
    if set(model.classes_) != {0, 1} or set(y_test) != {0, 1}:
        raise contract.ContractError("Binary classifier and both test classes are required")
    if model.n_features_in_ != X_test.shape[1]:
        raise contract.ContractError("Classifier and test feature dimensions do not match")
    column = list(model.classes_).index(positive_label)
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, column]
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, pos_label=positive_label),
        "recall": recall_score(y_test, predicted, pos_label=positive_label),
        "roc_auc": roc_auc_score(y_test == positive_label, probability),
        "f1_score": f1_score(y_test, predicted, pos_label=positive_label),
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise contract.ContractError("Non-finite evaluation metric")
    return metrics, predicted


def save_matrix(labels, predicted) -> None:
    # Keep the reproducible counts local. Rendering belongs to publication.
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    contract.write_json(contract.MATRIX, {"labels": [0, 1], "counts": matrix.tolist()})


def main() -> dict:
    # A failed retry must never leave an earlier success marker eligible.
    contract.CANDIDATE.unlink(missing_ok=True)
    params = contract.settings("model_evaluation", positive_label=int)
    if params["positive_label"] != contract.CLASS_MAP["positive"]:
        raise contract.ContractError("model_evaluation.positive_label must match the positive class")
    inputs, fit = verify_inputs()
    matrix, labels, _ = storage.load_partition("test", inputs)
    model = load_model(contract.MODEL)
    metrics, predicted = evaluate_model(model, matrix, labels, **params)
    contract.write_json(contract.METRICS, metrics)
    save_matrix(labels, predicted)
    outputs = contract.hashes(contract.METRICS, contract.MATRIX)
    report = {
        "metrics": metrics, "positive_label": params["positive_label"],
        "test_order_sha256": fit["partitions"]["test"]["order_sha256"],
        "sha256": {p.name: inputs[p.name] for p in (contract.MODEL, contract.VECTORIZER)},
    }
    contract.write_json(contract.CANDIDATE, {
        "bundle_evaluation": report,
        "evaluation_sha256": schema.digest(schema.canonical(report)),
        "evaluation_partition_sha256": fit["partitions"]["test"]["normalized_sha256"],
        "status": "evaluated",
        "params": params,
        "sha256": {**inputs, **outputs},
    })
    return report


if __name__ == "__main__":
    contract.cli(main)
