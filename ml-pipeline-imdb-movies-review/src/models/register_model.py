"""Explicit release command. Never imported or invoked by a local DVC stage."""

import math
import os
from pathlib import Path
import sys

# DVC invokes this file by path, so include the repository root for shared code.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pipeline_contract as contract


MODEL_NAME = "model"


def prepare_registration(expected_sha256: str) -> dict:
    """Validate the operator-selected evaluation before any registry setup."""
    if not expected_sha256 or contract.sha256(contract.CANDIDATE) != expected_sha256:
        raise contract.ContractError("Select the exact SHA-256 of an evaluated candidate.json")
    candidate = contract.read_json(contract.CANDIDATE)
    if candidate.get("status") != "evaluated":
        raise contract.ContractError("Candidate has no successful evaluation")
    if candidate.get("sha256") != contract.hashes(*contract.CANDIDATE_FILES):
        raise contract.ContractError("Candidate files changed after evaluation")
    metrics = contract.read_json(contract.METRICS)
    if set(metrics) != {"accuracy", "precision", "recall", "roc_auc", "f1_score"} or any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
        for v in metrics.values()
    ):
        raise contract.ContractError("Incomplete or invalid evaluation metrics")
    return metrics


def register_model(expected_sha256: str):
    """Publish and register only this evaluated candidate, without promotion."""
    metrics = prepare_registration(expected_sha256)
    token = os.getenv("DAGSHUB_PAT")
    if not token:
        raise contract.ContractError("DAGSHUB_PAT must be configured for an explicit release")

    # Defer even SDK imports until local preparation succeeds.
    import mlflow
    import mlflow.sklearn
    import pickle
    import numpy as np
    from matplotlib.figure import Figure
    from sklearn.metrics import ConfusionMatrixDisplay
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    with contract.MODEL.open("rb") as stream:
        classifier = pickle.load(stream)
    matrix = contract.read_json(contract.MATRIX)
    figure = Figure(figsize=(6, 6))
    ConfusionMatrixDisplay(
        np.asarray(matrix["counts"]), display_labels=matrix["labels"]
    ).plot(ax=figure.subplots())
    os.environ["MLFLOW_TRACKING_USERNAME"] = "ThE-GuY-sHuBhAm"
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    mlflow.set_tracking_uri("https://dagshub.com/ThE-GuY-sHuBhAm/dvc_ml_pipeline.mlflow")
    mlflow.set_experiment("dvc-pipeline-imdb-movies-review")
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.set_tag("candidate_sha256", expected_sha256)
        mlflow.log_params(classifier.get_params())
        mlflow.log_metrics(metrics)
        mlflow.log_figure(figure, "confusion_matrix.png")
        for path in (contract.METRICS, contract.MATRIX, contract.CANDIDATE,
                     contract.FEATURES, contract.TRAINING):
            mlflow.log_artifact(str(path))
        mlflow.sklearn.log_model(
            sk_model=classifier, artifact_path="model", serialization_format="cloudpickle",
            pip_requirements=[], metadata={"model_type": "GradientBoostingClassifier"},
        )
        for path in (contract.MODEL, contract.VECTORIZER):
            mlflow.log_artifact(str(path), artifact_path="model_backup")

    client = MlflowClient()
    paths = {item.path for item in client.list_artifacts(run_id, path="model_backup")}
    if not {"model_backup/model.pkl", "model_backup/vectorizer.pkl"} <= paths:
        raise contract.ContractError("Incomplete release upload. Registration stopped")
    sources = {item.path for item in client.list_artifacts(run_id)}
    if "model" in sources:
        folder = "model"
    elif "model_backup" in sources:
        folder = "model_backup"
    else:
        raise contract.ContractError("No model artifacts in the selected release run")

    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(MODEL_NAME)
    return client.create_model_version(
        name=MODEL_NAME, source=f"runs:/{run_id}/{folder}", run_id=run_id
    )


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "--candidate-sha256":
        raise contract.ContractError("Explicit release requires --candidate-sha256 DIGEST")
    register_model(sys.argv[2])


if __name__ == "__main__":
    contract.cli(main)
