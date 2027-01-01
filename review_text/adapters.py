"""Adapters for the text-v2 review contract. No model is selected here."""

from collections.abc import Mapping

from .normalization import normalize_text
from .version import PREPROCESSING_VERSION


class IncompatiblePreprocessingError(ValueError):
    """The supplied model has no verified match for this preprocessing contract."""


def normalize_training_review(text: str) -> str:
    """Normalize one non-missing raw training or evaluation review."""
    return normalize_text(text)


def normalize_serving_review(text: str) -> str:
    """Pure, model-independent serving transform for parity checks.

    Call normalize_for_model at the model boundary. This one-argument
    transform neither selects a model nor establishes compatibility.
    """
    return normalize_text(text)


def normalize_for_model(
    text: str, *, model_metadata: Mapping[str, object] | None = None
) -> str:
    """Reject unknown or incompatible bundles before touching NLP resources."""
    version = (
        model_metadata.get("preprocessing_version")
        if isinstance(model_metadata, Mapping)
        else None
    )
    if not isinstance(version, str) or version != PREPROCESSING_VERSION:
        raise IncompatiblePreprocessingError(
            f"Model metadata must declare preprocessing_version={PREPROCESSING_VERSION!r}."
        )
    return normalize_serving_review(text)
