"""Normalize the review column of the existing train and test splits."""

from importlib.metadata import version
import logging
from pathlib import Path
import sys

import pandas as pd

# The current DVC command runs this file by path from the repository root.
# In that mode Python only puts src/data, not the repository, on sys.path.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pipeline_contract as contract
from review_text.adapters import normalize_training_review
from review_text.resources import _ENGLISH_SHA256, _WORDNET_SHA256, get_resources
from review_text.version import PREPROCESSING_VERSION


logger = logging.getLogger("data_preprocessing")


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize reviews in place, preserving missing cells, labels and order.

    The ingestion stage rejects missing source fields before partitioning.
    A non-missing, non-string value raises TypeError before assignment.
    """
    df["review"] = df["review"].map(normalize_training_review, na_action="ignore")
    return df


def main() -> None:
    """Validate both splits and the declared local resource contract before writing."""
    params = contract.settings("data_preprocessing", preprocessing_version=str, nltk_version=str)
    if params["preprocessing_version"] != PREPROCESSING_VERSION:
        raise contract.ContractError("data_preprocessing.preprocessing_version does not match review_text")
    if params["nltk_version"] != version("nltk"):
        raise contract.ContractError("Install the pinned NLTK version for data_preprocessing.nltk_version")
    contract.require_files(contract.RAW_TRAIN, contract.RAW_TEST, contract.SPLIT)
    split = contract.read_json(contract.SPLIT)
    get_resources()
    logger.info("Normalizing reviews with %s", PREPROCESSING_VERSION)
    frames = {}
    partitions = {}
    for name, raw, clean in (
        ("train", contract.RAW_TRAIN, contract.CLEAN_TRAIN),
        ("test", contract.RAW_TEST, contract.CLEAN_TEST),
    ):
        frame = contract.read_reviews(raw, name, split)
        normalized = normalize_text(frame)
        frames[name] = normalized
        with contract.output(clean) as temp:
            normalized.to_csv(temp, index=False)
        partitions[name] = {
            **split["partitions"][name],
            "raw_sha256": split["sha256"][raw.name],
            "groups_sha256": contract.groups_digest(normalized),
            "empty_reviews": int(normalized["review"].eq("").sum()),
        }

    # A collision after lossy NLP is a diagnostic, never a reason to delete a row.
    overlaps = frames["test"]["review"].isin(frames["train"]["review"])
    contract.write_json(contract.PREPROCESSING, {
        **params, "source_sha256": split["source_sha256"],
        "dataset_kind": split["dataset_kind"], "source_name": split["source_name"],
        "grouping_version": split["fingerprint"],
        "implementation_sha256": contract.normalization_hashes(),
        "resource_sha256": {"english_stopwords": _ENGLISH_SHA256, "wordnet": _WORDNET_SHA256},
        "split_sha256": contract.sha256(contract.SPLIT),
        "partitions": partitions, "normalized_test_rows_in_train": int(overlaps.sum()),
        "sha256": contract.hashes(contract.CLEAN_TRAIN, contract.CLEAN_TEST),
    })


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    contract.cli(main)
