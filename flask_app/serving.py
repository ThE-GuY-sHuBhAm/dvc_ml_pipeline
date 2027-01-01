"""Serving policy for one local WP-06 release. No registry or model discovery."""

import math
from pathlib import Path

import model_contract as bundles
from model_manifest import BundleError, require_hash
from review_text.adapters import normalize_serving_review
from review_text.resources import ResourceError, get_resources
from review_text.version import PREPROCESSING_VERSION
from sparse_features import check_matrix


class ServingError(RuntimeError):
    """Only fixed category names may cross the logging boundary."""


class InvalidReview(ValueError):
    """The supplied text cannot yield a usable review."""


def _bundle_category(exc):
    # WP-06 has a single exception type. Keep its diagnostic strings private.
    reason = str(exc)
    if reason.startswith(("Checksum mismatch", "Invalid size for model.pkl",
                          "Invalid size for vectorizer.pkl")):
        return "invalid_artifact_checksum"
    if "pickle" in reason or reason == "Cannot deserialize the verified artifacts":
        return "corrupt_artifact"
    if reason.startswith(("Unsafe ", "Unable to read", "Unexpected or missing bundle files")):
        return "missing_or_unsafe_bundle"
    return {
        "Independent approval does not match the trusted digest": "invalid_approval",
        "Untrusted manifest digest": "untrusted_manifest",
        "Unsupported schema version": "incompatible_schema",
        "Unsupported preprocessing version": "incompatible_preprocessing",
        "Dependency environment mismatch": "incompatible_runtime",
        "Incompatible sentiment classes": "incompatible_classes",
        "Classifier classes mismatch": "incompatible_classes",
        "Ordered vocabulary mismatch": "incompatible_pair",
        "Feature dimension mismatch": "incompatible_pair",
        "Fitted configuration mismatch": "incompatible_pair",
        "Invalid fitted artifacts": "incompatible_pair",
    }.get(reason, "invalid_manifest")


def load_serving_bundle(settings) -> bundles.VerifiedBundle:
    directory = settings.get("IMDB_BUNDLE_DIR")
    if not directory:
        raise ServingError("missing_bundle")
    if not Path(directory).is_absolute():
        raise ServingError("missing_or_unsafe_bundle")
    trusted = settings.get("IMDB_TRUSTED_MANIFEST_SHA256")
    approval = settings.get("IMDB_APPROVED_MANIFEST_SHA256")
    if not trusted:
        raise ServingError("missing_trust_anchor")
    try:
        require_hash(trusted)
    except BundleError:
        raise ServingError("invalid_trust_anchor") from None
    if approval is not None:
        try:
            require_hash(approval)
        except BundleError:
            raise ServingError("invalid_approval") from None

    pins = dict(trusted_manifest_sha256=trusted, approved_manifest_sha256=approval)
    try:
        # The general WP-06 loader also supports offline candidate inspection.
        # Require explicit approval here, before either pickle can execute.
        meta = bundles.get_model_release_metadata(directory, **pins)
        if approval is None or meta.status != "approved":
            raise ServingError("unapproved_candidate")
        if str(meta.manifest["schema_version"]) != settings.get("IMDB_SCHEMA_VERSION", "1"):
            raise ServingError("incompatible_schema")
        if meta.manifest["preprocessing_version"] != settings.get(
                "IMDB_PREPROCESSING_VERSION", PREPROCESSING_VERSION):
            raise ServingError("incompatible_preprocessing")

        get_resources()
        # WP-06 reauthenticates its own byte snapshot before deserialization.
        bundle = bundles.load_verified_model_bundle(directory, **pins)
        if bundle.metadata != meta:
            raise ServingError("release_changed")
        return bundle
    except ResourceError:
        raise ServingError("unavailable_nltk_resources") from None
    except BundleError as exc:
        raise ServingError(_bundle_category(exc)) from None


def _probabilities(classes, values):
    if len(values) != len(classes):
        raise ValueError("Invalid probability shape")
    by_label = dict(zip(classes, map(float, values)))
    if (not all(0 <= value <= 1 for value in by_label.values())
            or not math.isclose(sum(by_label.values()), 1.0, abs_tol=1e-8)):
        raise ValueError("Invalid probabilities")
    return by_label


def predict_review(bundle: bundles.VerifiedBundle, review: str) -> dict:
    try:
        text = normalize_serving_review(review)
    except (AssertionError, ValueError) as exc:
        # HTMLParser can reject malformed declarations in user input.
        raise InvalidReview("invalid_review") from exc
    if not text:
        raise InvalidReview("empty_review")

    info = bundle.metadata.manifest
    features = bundle.vectorizer.transform([text])
    check_matrix(features, 1, info["features"]["count"])
    classifier = bundle.classifier
    label = int(classifier.predict(features)[0])
    probabilities = _probabilities(classifier.classes_.tolist(), classifier.predict_proba(features)[0])
    names = {value: name for name, value in info["class_map"].items()}
    return {
        "label": label,
        "sentiment": names[label],
        "confidence": probabilities[label],
        "positive_probability": probabilities[info["positive_label"]],
    }
