"""WP-08B effective-group extension of the frozen WP-07 fit and receipt path.

This entry point requires independently pinned, normalized training membership.
Keep the original workflow (itself a frozen audit input) source-only.
"""

import gc
import hashlib
import pickle
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

import connected_cv
import model_manifest as schema
import pipeline_contract as c
from review_text.version import PREPROCESSING_VERSION
from sparse_features import check_matrix, vocabulary_digest
from training_workflow import fingerprint, new_pipeline, source_identity


def require(ok, reason):
    if not ok:
        raise c.ContractError(reason)


def validate_assignments(frame, params, evidence, train_order_sha256):
    """Validate the graph, then compare both sides of each split to persisted IDs."""
    pins = evidence["grouping"]
    mapping, assignments = evidence["source_to_component"], evidence["effective_folds"]
    rows = evidence["rows"]
    require(fingerprint(mapping) == pins["source_to_component_sha256"]
            and fingerprint(assignments) == pins["group_assignment_sha256"]
            and fingerprint(rows) == pins["row_assignment_sha256"], "Changed assignment evidence")
    require(len(rows) == len(frame) and params["cv_folds"] == 5
            and params["random_state"] == 42, "Unexpected row count or splitter settings")
    require(pins["source_grouping_version"] == "review-group-v1"
            and pins["effective_grouping_version"] == connected_cv.VERSION
            and pins["group_assignment_sha256"] != evidence["historical_assignment_sha256"],
            "Source-only CV is forbidden")

    folds, provenance = connected_cv.checked_training_folds(
        frame, train_order_sha256=train_order_sha256, effective_groups=mapping,
        expected_provenance=pins, count=params["cv_folds"], seed=params["random_state"],
    )
    require(provenance == pins and len(folds) == 5, "Invalid checked fold evidence")
    for saved, (idx, source, review, label) in zip(
            rows, frame[["row_id", "group_id", "review", "sentiment"]].itertuples(index=False, name=None)):
        component = mapping[source]
        require(saved == {"row_id": idx, "group_id": source, "effective_group_id": component,
                          "normalized_sha256": hashlib.sha256(review.encode("utf-8")).hexdigest(),
                          "sentiment": label, "validation_fold": assignments[component]},
                "Training row disagrees with frozen membership")
    labels = np.array([r["validation_fold"] for r in rows])
    require(set(labels) == set(range(5)), "Invalid validation index")
    membership = []
    for i, (left, right) in enumerate(folds):
        require(np.array_equal(left, np.flatnonzero(labels != i))
                and np.array_equal(right, np.flatnonzero(labels == i)),
                "Fold sides differ from frozen rows")
        a, b = frame.iloc[left], frame.iloc[right]
        require(all(set(a[col]).isdisjoint(b[col]) for col in ("row_id", "review", "group_id"))
                and set(a.group_id.map(mapping)).isdisjoint(b.group_id.map(mapping))
                and set(a.sentiment) == set(b.sentiment) == {0, 1}, "Fold isolation failed")
        membership.append({
            "fold": i, "train_rows": len(left), "validation_rows": len(right),
            "train_order_sha256": c.order_digest(a), "validation_order_sha256": c.order_digest(b),
            "train_groups_sha256": c.groups_digest(a), "validation_groups_sha256": c.groups_digest(b),
            "train_assignment_sha256": fingerprint([rows[k] for k in left]),
            "validation_assignment_sha256": fingerprint([rows[k] for k in right]),
        })
    return folds, membership


def train_pair(frame, params, features):
    start = perf_counter()
    pipeline = new_pipeline(params, features)
    vec, model = pipeline["tfidf"], pipeline["classifier"]
    matrix = vec.fit_transform(frame.review)
    matrix.sort_indices()
    size = len(vec.vocabulary_)
    check_matrix(matrix, len(frame), size)
    vectorized = perf_counter()
    model.fit(matrix, frame.sentiment)
    require(model.n_features_in_ == size and model.classes_.tolist() == [0, 1]
            and model.n_estimators_ == params["n_estimators"], "Invalid trained classifier")
    return pipeline, {
        "feature_count": size, "vocabulary_sha256": vocabulary_digest(vec),
        "idf_sha256": fingerprint(vec.idf_.tolist()), "nnz": int(matrix.nnz),
        "shape": list(matrix.shape), "format": matrix.format, "dtype": str(matrix.dtype),
        "vectorizer_seconds": vectorized - start, "classifier_seconds": perf_counter() - vectorized,
    }


def score_pair(pipeline, frame):
    """A single transform, class prediction and probability calculation."""
    vec, model = pipeline["tfidf"], pipeline["classifier"]
    require(model.classes_.tolist() == [0, 1] and c.CLASS_MAP["positive"] == 1,
            "Invalid positive class mapping")
    column = model.classes_.tolist().index(1)
    matrix = vec.transform(frame.review)
    matrix.sort_indices()
    check_matrix(matrix, len(frame), int(model.n_features_in_))
    predicted = model.predict(matrix)
    proba = model.predict_proba(matrix)
    require(proba.shape == (len(frame), 2) and np.isfinite(proba).all()
            and np.allclose(proba.sum(axis=1), 1) and np.all((proba >= 0) & (proba <= 1)),
            "Invalid class probabilities")
    y = frame.sentiment
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, predicted, pos_label=1)),
        "f1_score": float(f1_score(y, predicted, pos_label=1)),
        "roc_auc": float(roc_auc_score(y == 1, proba[:, column])),
    }
    require(all(np.isfinite(v) for v in metrics.values()), "Invalid evaluation metric")
    return metrics, predicted


def cross_validate_effective(frame, params, features, evidence, order_sha256, notify):
    folds, assignments = validate_assignments(frame, params, evidence, order_sha256)
    notify("validated", {"grouping": evidence["grouping"], "fold_memberships": assignments,
                         "training_rows_validated_once": len(frame), "holdout_rows_in_cv": 0})
    records = []
    for number, (left, right) in enumerate(folds):
        notify("starting", {"fold": number})
        start = perf_counter()
        pipeline, details = train_pair(frame.iloc[left], params, features)
        metrics, _ = score_pair(pipeline, frame.iloc[right])
        record = {**assignments[number], **details, "metrics": metrics,
                  "duration_seconds": perf_counter() - start}
        records.append(record)
        notify("completed", record)
        del pipeline
        gc.collect()
    require(len(records) == 5, "Incomplete CV")
    aggregate = {}
    for key in records[0]["metrics"]:
        values = [r["metrics"][key] for r in records]
        aggregate[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=0))}
    cv = {**evidence["grouping"], "fold_local_tfidf": True, "selection": "fixed_reference",
          "historical_assignment_sha256": evidence["historical_assignment_sha256"],
          "folds": records, "aggregate": aggregate}
    notify("cv", cv)
    return cv


def fit_training(frame, metadata, params, features, *, evidence, notify):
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
    require(metadata["grouping_version"] == "review-group-v1", "Wrong source-group contract")
    normalized = frame.to_csv(index=False, lineterminator="\r\n").encode("utf-8")
    require(schema.digest(normalized) == partitions["train"]["normalized_sha256"],
            "Changed normalized training input")
    del normalized
    cv = cross_validate_effective(frame, params, features, evidence, dataset["train_order_sha256"], notify)
    notify("starting", {"fold": "final"})
    start = perf_counter()
    final, details = train_pair(frame, params, features)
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
    receipt.update({
        "effective_grouping": evidence["grouping"], "pandas_version": pd.__version__,
        "final_fit": {**details, "duration_seconds": perf_counter() - start},
        "historical_assignment_sha256": evidence["historical_assignment_sha256"],
    })
    return final, pair, receipt
