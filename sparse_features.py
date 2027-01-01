"""Storage and verification of local CSR features and their ordered labels."""

import hashlib
import json
import pickle
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

import pipeline_contract as c
from review_text.version import PREPROCESSING_VERSION


FILES = {"train": (c.TRAIN, c.TRAIN_LABELS), "test": (c.TEST, c.TEST_LABELS)}
LABEL_COLUMNS = ["row_id", "group_id", "label"]


def vocabulary_digest(vectorizer: TfidfVectorizer) -> str:
    """Hash the term at each column, independent of vocabulary insertion order."""
    if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(vectorizer, "vocabulary_"):
        raise c.ContractError("Expected a fitted TF-IDF vectorizer")
    size = len(vectorizer.vocabulary_)
    if (size == 0 or set(vectorizer.vocabulary_.values()) != set(range(size))
            or len(vectorizer.idf_) != size or not np.isfinite(vectorizer.idf_).all()):
        raise c.ContractError("Invalid vocabulary column indices or IDF weights")
    terms = vectorizer.get_feature_names_out().tolist()
    encoded = json.dumps(terms, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_matrix(matrix, rows: int, columns: int) -> None:
    if not sparse.isspmatrix_csr(matrix):
        raise c.ContractError("Expected a CSR matrix")
    matrix.check_format(full_check=True)
    if (matrix.shape != (rows, columns) or rows == 0 or columns == 0
            or not matrix.has_canonical_format or matrix.dtype != np.float64
            or not np.isfinite(matrix.data).all() or (matrix.data < 0).any()):
        raise c.ContractError("Invalid CSR shape, indices or TF-IDF weights")


def save_partition(part: str, matrix, frame: pd.DataFrame, columns: int) -> dict:
    features, labels_path = FILES[part]
    labels = frame[["row_id", "group_id", "sentiment"]].rename(columns={"sentiment": "label"})
    order = c.order_digest(labels, "label")
    check_matrix(matrix, len(labels), columns)
    with c.output(features) as temp:
        sparse.save_npz(temp, matrix, compressed=True)
    with c.output(labels_path) as temp:
        labels.to_csv(temp, index=False)
    return {
        "shape": list(matrix.shape), "nnz": matrix.nnz, "order_sha256": order,
        "zero_rows": int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
        "class_counts": {str(i): int((labels.label == i).sum()) for i in (0, 1)},
    }


def _validate_metadata(info, inputs):
    if (info.get("format") != "scipy-csr-npz" or info.get("dtype") != "float64"
            or info.get("class_map") != c.CLASS_MAP
            or info.get("preprocessing_version") != PREPROCESSING_VERSION):
        raise c.ContractError("Unexpected sparse feature or preprocessing contract")
    for key in ("source_sha256", "split_sha256", "preprocessing_sha256", "vocabulary_sha256"):
        c.require_digest(info.get(key), key)
    for name, (matrix, labels) in FILES.items():
        detail = info["partitions"][name]
        for key in ("raw_sha256", "normalized_sha256", "order_sha256"):
            c.require_digest(detail.get(key), key)
        for path in (matrix, labels, c.VECTORIZER):
            expected = info["sha256"][path.name]
            c.require_digest(expected, path.name)
            if path.name in inputs and inputs[path.name] != expected:
                raise c.ContractError(f"Artifact checksum mismatch: {path}")
    train, test = (info["partitions"][part] for part in FILES)
    if any(train[key] == test[key] for key in ("raw_sha256", "normalized_sha256", "order_sha256")):
        raise c.ContractError("Training and test identities must be distinct")


def load_partition(part: str, inputs: dict):
    """Check one partition without reading the opposite partition's data files."""
    features, labels_path = FILES[part]
    info = c.read_json(c.FEATURES)
    try:
        _validate_metadata(info, inputs)
        if not all(p.name in inputs for p in (features, labels_path, c.VECTORIZER, c.FEATURES)):
            raise c.ContractError("Incomplete feature input checksums")
        # Only deserialize trusted local outputs after checking the recorded bytes.
        with c.VECTORIZER.open("rb") as stream:
            vectorizer = pickle.load(stream)
        if vocabulary_digest(vectorizer) != info["vocabulary_sha256"]:
            raise c.ContractError("Vocabulary checksum mismatch")
        if info["params"] != {"max_features": vectorizer.max_features,
                             "ngram_range": list(vectorizer.ngram_range)}:
            raise c.ContractError("Vectorizer parameters do not match feature metadata")
        columns = len(vectorizer.vocabulary_)
        if any(record["shape"][1] != columns for record in info["partitions"].values()):
            raise c.ContractError("Feature dimensions do not match the vocabulary")
        labels = pd.read_csv(labels_path, dtype={"group_id": str}, keep_default_na=False,
                             skip_blank_lines=False)
        record = info["partitions"][part]
        if list(labels) != LABEL_COLUMNS or c.order_digest(labels, "label") != record["order_sha256"]:
            raise c.ContractError("Feature-label order mismatch")
        matrix = sparse.load_npz(features)
        check_matrix(matrix, len(labels), columns)
        if (list(matrix.shape) != record["shape"] or matrix.nnz != record["nnz"]
                or int(np.count_nonzero(np.diff(matrix.indptr) == 0)) != record["zero_rows"]
                or record["class_counts"] != {str(i): int((labels.label == i).sum()) for i in (0, 1)}):
            raise c.ContractError("Feature shape, row or class counts do not match")
    except c.ContractError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OSError,
            EOFError, BadZipFile, pickle.UnpicklingError) as exc:
        raise c.ContractError(f"Invalid {part} sparse artifacts or metadata") from exc
    return matrix, labels["label"].to_numpy(), labels["group_id"].to_numpy()
