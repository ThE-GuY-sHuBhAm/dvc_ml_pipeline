"""Group-aware text model selection and final fit. No holdout rows enter this module."""

from pathlib import Path
import pickle
import subprocess

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

import model_manifest as schema
import pipeline_contract as c
from review_text.version import PREPROCESSING_VERSION
from sparse_features import vocabulary_digest


def fingerprint(value):
    return schema.digest(schema.canonical(value))


def source_identity():
    root = Path(__file__).resolve().parent

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=root, stderr=subprocess.PIPE
        ).strip()

    try:
        return {"git_revision": git("rev-parse", "--verify", "HEAD").decode("ascii"),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=normal"))}
    except (OSError, subprocess.CalledProcessError, UnicodeError) as exc:
        raise c.ContractError("Git revision or worktree state unavailable") from exc


def checked_folds(frame, count, seed):
    """Validate every proposed index set before fitting even the first fold."""
    c.order_digest(frame)
    labels = frame.sentiment.to_numpy()
    groups = frame.group_id.to_numpy()
    if count < 2 or any(len(set(groups[labels == label])) < count for label in (0, 1)):
        raise c.ContractError("Each class needs at least cv_folds independent groups")
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    folds = list(splitter.split(frame.review, labels, groups))
    coverage = np.zeros(len(frame), dtype=int)
    for fit, valid in folds:
        if not np.array_equal(np.sort(np.concatenate([fit, valid])), np.arange(len(frame))):
            raise c.ContractError("Fold does not partition all training records")
        if set(groups[fit]) & set(groups[valid]):
            raise c.ContractError("Duplicate groups cross a fold boundary")
        if any(set(labels[side]) != {0, 1} for side in (fit, valid)):
            raise c.ContractError("Both classes required on both sides of every fold")
        coverage[valid] += 1
    if len(folds) != count or not np.all(coverage == 1):
        raise c.ContractError("Validation must cover each training record exactly once")
    return folds


def new_pipeline(params, features):
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=features["max_features"],
                                  ngram_range=tuple(features["ngram_range"]))),
        ("classifier", GradientBoostingClassifier(
            n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
            random_state=params["random_state"],
        )),
    ])


def cross_validate_text(frame, params, features):
    count, seed = params["cv_folds"], params["random_state"]
    folds = checked_folds(frame, count, seed)
    assignments, records = {}, []
    for number, (fit, valid) in enumerate(folds):
        training, validation = frame.iloc[fit], frame.iloc[valid]
        pipeline = new_pipeline(params, features)
        pipeline.fit(training.review, training.sentiment)
        predicted = pipeline.predict(validation.review)
        vec = pipeline.named_steps["tfidf"]
        assignments.update({group: number for group in validation.group_id})
        records.append({
            "fold": number, "train_rows": len(fit), "validation_rows": len(valid),
            "train_order_sha256": c.order_digest(training),
            "validation_order_sha256": c.order_digest(validation),
            "train_groups_sha256": c.groups_digest(training),
            "validation_groups_sha256": c.groups_digest(validation),
            "feature_count": len(vec.vocabulary_), "vocabulary_sha256": vocabulary_digest(vec),
            "idf_sha256": fingerprint(vec.idf_.tolist()),
            "metrics": {
                "f1": float(f1_score(validation.sentiment, predicted, pos_label=1)),
                "accuracy": float(accuracy_score(validation.sentiment, predicted)),
            },
        })
    summary = {}
    for name in ("f1", "accuracy"):
        scores = [fold["metrics"][name] for fold in records]
        if not np.isfinite(scores).all():
            raise c.ContractError("Non-finite cross-validation metric")
        summary[name] = {"mean": float(np.mean(scores)), "std": float(np.std(scores))}
    return {
        "strategy": "StratifiedGroupKFold", "n_splits": count, "shuffle": True,
        "random_state": seed, "fold_local_tfidf": True, "selection": "fixed_reference",
        "group_assignment_sha256": fingerprint(assignments),
        "folds": records, "aggregate": summary,
    }


def fit_training(frame, metadata, params, features):
    """Fit only after all fold predictions succeed. Return the original objects and evidence."""
    environment = schema.runtime_versions()
    if (metadata["preprocessing_version"] != PREPROCESSING_VERSION
            or metadata["nltk_version"] != environment["nltk"]
            or metadata["implementation_sha256"] != c.normalization_hashes()):
        raise c.ContractError("Preprocessing identity mismatch")
    if metadata["dataset_kind"] not in ("imdb", "synthetic"):
        raise c.ContractError("Unknown dataset kind")
    parts = metadata["partitions"]
    dataset = {
        "kind": metadata["dataset_kind"], "source_sha256": metadata["source_sha256"],
        "split_sha256": metadata["split_sha256"],
        "train_order_sha256": parts["train"]["order_sha256"],
        "test_order_sha256": parts["test"]["order_sha256"],
    }
    for key, value in dataset.items():
        if key != "kind":
            c.require_digest(value, key)
    if (dataset["train_order_sha256"] != c.order_digest(frame)
            or dataset["train_order_sha256"] == dataset["test_order_sha256"]):
        raise c.ContractError("Invalid partition identities")
    partitions = {}
    for name, path in (("train", c.CLEAN_TRAIN), ("test", c.CLEAN_TEST)):
        partitions[name] = {
            "raw_sha256": parts[name]["raw_sha256"],
            "normalized_sha256": metadata["sha256"][path.name],
            "order_sha256": parts[name]["order_sha256"],
            "groups_sha256": parts[name]["groups_sha256"],
        }
        for key, value in partitions[name].items():
            c.require_digest(value, key)
    if c.groups_digest(frame) != partitions["train"]["groups_sha256"]:
        raise c.ContractError("Training groups mismatch")
    source = source_identity()
    cv = cross_validate_text(frame, params, features)
    final = new_pipeline(params, features)
    final.fit(frame.review, frame.sentiment)
    vec, model = final.named_steps["tfidf"], final.named_steps["classifier"]
    if (model.classes_.tolist() != [0, 1] or model.n_features_in_ != len(vec.vocabulary_)
            or vec.dtype != np.float64):
        raise c.ContractError("Incompatible final classifier and vectorizer")
    pair = {schema.MODEL: pickle.dumps(model, protocol=schema.PROTOCOL),
            schema.VECTORIZER: pickle.dumps(vec, protocol=schema.PROTOCOL)}
    bundle_training = {
        "preprocessing_version": PREPROCESSING_VERSION, "environment": environment,
        "source": source, "dataset": dataset,
        "features": {"count": int(model.n_features_in_), "dtype": "float64", "format": "csr",
                     "vocabulary_sha256": vocabulary_digest(vec)},
        "sha256": {name: schema.digest(data) for name, data in pair.items()},
    }
    configuration = {
        "classifier": model.get_params(deep=False),
        "vectorizer": {**vec.get_params(deep=False), "dtype": np.dtype(vec.dtype).name},
    }
    receipt = {
        "schema_version": 1, "bundle_training": bundle_training, "cv": cv,
        "source_name": metadata["source_name"], "partitions": partitions,
        "grouping_version": metadata["grouping_version"],
        "implementation_sha256": metadata["implementation_sha256"],
        "resource_sha256": metadata["resource_sha256"],
        "serialization": schema.SERIALIZATION, "configuration": configuration,
        "configuration_sha256": fingerprint(configuration),
        "classes": model.classes_.tolist(), "class_map": c.CLASS_MAP,
        "positive_label": c.CLASS_MAP["positive"], "idf_sha256": fingerprint(vec.idf_.tolist()),
    }
    return final, pair, receipt
