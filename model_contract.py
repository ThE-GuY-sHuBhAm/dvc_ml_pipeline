"""Create and verify isolated IMDb model bundles. No registry or default model path."""

from dataclasses import dataclass
import hmac
import os
from pathlib import Path
import pickle
import pickletools
import stat
import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

import model_manifest as schema
from model_manifest import (
    BundleError, MANIFEST, MODEL, PROTOCOL, REPORT, VECTORIZER, canonical, digest, require,
)
from pipeline_contract import CLASS_MAP
from sparse_features import check_matrix, vocabulary_digest


_LIMITS = {MANIFEST: 2**20, REPORT: 2**20, MODEL: 512 * 2**20, VECTORIZER: 512 * 2**20}
_HEADER = bytes((0x80, PROTOCOL))


@dataclass(frozen=True)
class ReleaseMetadata:
    manifest: dict
    manifest_sha256: str
    status: str


@dataclass(frozen=True)
class VerifiedBundle:
    metadata: ReleaseMetadata
    classifier: GradientBoostingClassifier
    vectorizer: TfidfVectorizer


def _ordinary(path: Path, *, directory: bool):
    entry = path.lstat()
    reparse = getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    valid = stat.S_ISDIR(entry.st_mode) if directory else (
        stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1
    )
    require(valid and not reparse, "Unsafe bundle path or link")
    return entry


def _directory(path, *, creating=False) -> Path:
    # Do not resolve symlinks or accept device, drive-relative or network paths.
    path = Path(path)
    require(".." not in path.parts and not str(path).startswith(("//", "\\\\"))
            and not (path.drive and not path.is_absolute()), "Unsafe bundle directory")
    root = path.absolute()
    if os.name == "nt":
        require(all(":" not in p and not p.endswith((" ", ".")) for p in root.parts[1:]),
                "Unsafe Windows path")
    for parent in reversed(root.parents):
        _ordinary(parent, directory=True)
    if creating:
        root.mkdir(exist_ok=False)
    _ordinary(root, directory=True)
    return root


def _read_file(root, name):
    # Only constant filenames are used, never manifest-supplied paths.
    path = root / name
    before = _ordinary(path, directory=False)
    require(0 < before.st_size <= _LIMITS[name], f"Invalid size for {name}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        handle = os.fstat(stream.fileno())
        require(stat.S_ISREG(handle.st_mode) and os.path.samestat(before, handle),
                "File changed while opening bundle")
        data = stream.read(before.st_size + 1)
    require(len(data) == before.st_size and os.path.samestat(before, _ordinary(path, directory=False)),
            "File changed during bundle read")
    return data


def _check_stream(data):
    """Check framing without executing opcodes. Only inspect already trusted bytes."""
    require(data.startswith(_HEADER), "Unexpected pickle protocol")
    try:
        for op, _, pos in pickletools.genops(data):
            require(op.proto <= PROTOCOL and (op.name != "PROTO" or pos == 0),
                    "Unsupported pickle protocol")
        # genops finishes only after reading STOP. Refuse appended streams.
        require(pos + 1 == len(data), "Trailing pickle data")
    except BundleError:
        raise
    except Exception as exc:
        raise BundleError("Invalid pickle stream") from exc


def _snapshot(path, trusted_manifest_sha256, approved_manifest_sha256):
    """Authenticate the manifest and capture all checked bytes before either load."""
    schema.require_hash(trusted_manifest_sha256)
    status = "candidate"
    if approved_manifest_sha256 is not None:
        schema.require_hash(approved_manifest_sha256)
        require(hmac.compare_digest(approved_manifest_sha256, trusted_manifest_sha256),
                "Independent approval does not match the trusted digest")
        status = "approved"
    try:
        root = _directory(path)
        require({p.name for p in root.iterdir()} == set(_LIMITS), "Unexpected or missing bundle files")
        raw = _read_file(root, MANIFEST)
        require(hmac.compare_digest(digest(raw), trusted_manifest_sha256),
                "Untrusted manifest digest")
        info = schema.parse_json(raw)
        schema.check_manifest(info)
        files = {}
        for name in (REPORT, MODEL, VECTORIZER):
            data = _read_file(root, name)
            require(digest(data) == info["sha256"][name], f"Checksum mismatch for {name}")
            files[name] = data
    except OSError as exc:
        raise BundleError("Unable to read a safe local bundle") from exc
    require(files[REPORT] == canonical(schema.expected_report(info)), "Evaluation report mismatch")
    for name in (MODEL, VECTORIZER):
        _check_stream(files[name])
    return ReleaseMetadata(info, trusted_manifest_sha256, status), files


def _parameters(classifier, vectorizer):
    require(type(classifier) is GradientBoostingClassifier and type(vectorizer) is TfidfVectorizer,
            "Unexpected model or vectorizer type")
    params = {"max_features": vectorizer.max_features, "ngram_range": vectorizer.ngram_range}
    # v1 supports the WP-05 vectorizer defaults with these two explicit overrides.
    require(vectorizer.get_params(deep=False) == TfidfVectorizer(**params).get_params(deep=False),
            "Unsupported TF-IDF settings")
    return {"classifier": classifier.get_params(deep=False), "vectorizer": params}


def _check_objects(classifier, vectorizer, info):
    try:
        require(canonical(_parameters(classifier, vectorizer)) == canonical(info["parameters"]),
                "Fitted configuration mismatch")
        check_is_fitted(classifier)
        check_is_fitted(vectorizer)
        features = info["features"]
        count = features["count"]
        require(vocabulary_digest(vectorizer) == features["vocabulary_sha256"],
                "Ordered vocabulary mismatch")
        require(len(vectorizer.vocabulary_) == count == classifier.n_features_in_,
                "Feature dimension mismatch")
        require(classifier.n_classes_ == 2 and classifier.n_estimators_ > 0
                and classifier.estimators_.shape == (classifier.n_estimators_, 1)
                and all(tree.n_features_in_ == count for tree in classifier.estimators_.flat),
                "Invalid fitted gradient boosting trees")
        require(classifier.classes_.dtype.kind in "iu"
                and classifier.classes_.tolist() == info["classes"], "Classifier classes mismatch")
        require(get_tags(classifier).input_tags.sparse, "Classifier lacks sparse support")
        check_matrix(vectorizer.transform([""]), 1, count)
    except BundleError:
        raise
    except (AttributeError, KeyError, IndexError, ValueError, TypeError) as exc:
        raise BundleError("Invalid fitted artifacts") from exc


def create_model_bundle(path, *, classifier, vectorizer, training: dict, evaluation: dict,
                        created_utc: str) -> ReleaseMetadata:
    """Package trusted in-memory objects against independent fit and evaluation records.

    Inputs must come from the trusted training process. This function never opens a
    source pickle, guesses provenance or approves a release. The parent must exist.
    """
    schema.keys(training, schema.TRAINING_FIELDS, "training receipt")
    schema.keys(training["sha256"], {MODEL, VECTORIZER}, "training pair")
    schema.keys(evaluation, {"metrics", "positive_label", "test_order_sha256", "sha256"},
                "evaluation report")
    report = canonical(evaluation)
    info = {
        **training, "schema_version": 1, "created_utc": created_utc,
        "serialization": schema.SERIALIZATION, "parameters": _parameters(classifier, vectorizer),
        "classes": [0, 1], "class_map": CLASS_MAP, "positive_label": evaluation["positive_label"],
        "metrics": evaluation["metrics"], "sha256": {**training["sha256"], REPORT: digest(report)},
    }
    info["release_id"] = schema.release_id(info)
    raw = canonical(info)
    info = schema.parse_json(raw)
    schema.check_manifest(info)
    require(report == canonical(schema.expected_report(info)), "Evaluation receipt mismatch")
    _check_objects(classifier, vectorizer, info)
    files = {REPORT: report, MANIFEST: raw}
    for name, obj in ((MODEL, classifier), (VECTORIZER, vectorizer)):
        data = pickle.dumps(obj, protocol=PROTOCOL)
        require(digest(data) == info["sha256"][name], f"Training receipt mismatch for {name}")
        files[name] = data
    require(all(len(data) <= _LIMITS[name] for name, data in files.items()), "Bundle too large")
    try:
        root = _directory(path, creating=True)
        # A partial candidate without the final manifest cannot be accepted.
        for name in (MODEL, VECTORIZER, REPORT, MANIFEST):
            with (root / name).open("xb") as stream:
                stream.write(files[name])
    except OSError as exc:
        raise BundleError("Candidate requires a fresh local directory") from exc
    return ReleaseMetadata(info, digest(raw), "candidate")


def get_model_release_metadata(path, *, trusted_manifest_sha256=None,
                               approved_manifest_sha256=None) -> ReleaseMetadata:
    """Check the package and report without deserializing either object."""
    metadata, _ = _snapshot(path, trusted_manifest_sha256, approved_manifest_sha256)
    return metadata


def load_verified_model_bundle(path, *, trusted_manifest_sha256=None,
                               approved_manifest_sha256=None) -> VerifiedBundle:
    """Only deserialize immutable bytes authenticated by an external manifest pin."""
    metadata, files = _snapshot(path, trusted_manifest_sha256, approved_manifest_sha256)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            classifier = pickle.loads(files[MODEL])
            vectorizer = pickle.loads(files[VECTORIZER])
    except Exception as exc:
        raise BundleError("Cannot deserialize the verified artifacts") from exc
    _check_objects(classifier, vectorizer, metadata.manifest)
    return VerifiedBundle(metadata, classifier, vectorizer)


def validate_model_bundle(path, *, trusted_manifest_sha256=None,
                          approved_manifest_sha256=None) -> ReleaseMetadata:
    """Full validation includes fitted-object checks, so requires a trusted publisher."""
    return load_verified_model_bundle(
        path, trusted_manifest_sha256=trusted_manifest_sha256,
        approved_manifest_sha256=approved_manifest_sha256,
    ).metadata
