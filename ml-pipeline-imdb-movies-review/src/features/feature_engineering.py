"""Export ordered CSR partitions with the frozen final training vectorizer."""

from pathlib import Path
import pickle
import sys

from scipy import sparse

# DVC invokes this file by path, so include the repository root for shared code.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import model_manifest as schema
import pipeline_contract as contract
import sparse_features as storage


def apply_tfidf(train_data, test_data, vectorizer):
    train = sparse.csr_matrix(vectorizer.transform(train_data["review"]))
    test = sparse.csr_matrix(vectorizer.transform(test_data["review"]))
    for matrix in (train, test):
        matrix.sort_indices()
    return train, test


def load_vectorizer(receipt, params):
    evidence = receipt["bundle_training"]
    if (receipt["inputs"] != contract.hashes(*contract.TRAINING_INPUTS)
            or evidence["environment"] != schema.runtime_versions()
            or evidence["preprocessing_version"] != storage.PREPROCESSING_VERSION):
        raise contract.ContractError("Training inputs or runtime changed after fit")
    contract.require_files(contract.VECTORIZER)
    data = contract.VECTORIZER.read_bytes()
    if schema.digest(data) != evidence["sha256"][contract.VECTORIZER.name]:
        raise contract.ContractError("Vectorizer changed since fit")
    # Local stage outputs only. The WP-06 verifier handles distributed bundles.
    vectorizer = pickle.loads(data)
    if (storage.vocabulary_digest(vectorizer) != evidence["features"]["vocabulary_sha256"]
            or len(vectorizer.vocabulary_) != evidence["features"]["count"]
            or params != {"max_features": vectorizer.max_features,
                          "ngram_range": list(vectorizer.ngram_range)}):
        raise contract.ContractError("Incompatible fitted vectorizer")
    return vectorizer


def main() -> None:
    params = contract.settings("feature_engineering", max_features=int, ngram_range=list)
    contract.validate_tfidf(params)
    contract.require_files(contract.CLEAN_TRAIN, contract.CLEAN_TEST, contract.PREPROCESSING)
    metadata = contract.read_json(contract.PREPROCESSING)
    if metadata.get("preprocessing_version") != storage.PREPROCESSING_VERSION:
        raise contract.ContractError("Unrecognized preprocessing version")
    for key in ("source_sha256", "split_sha256"):
        contract.require_digest(metadata.get(key), key)
    training = contract.read_reviews(contract.CLEAN_TRAIN, "train", metadata)
    testing = contract.read_reviews(contract.CLEAN_TEST, "test", metadata)
    if set(training.group_id) & set(testing.group_id) or set(training.row_id) & set(testing.row_id):
        raise contract.ContractError("Overlapping row IDs or duplicate groups")
    fit = contract.read_json(contract.FIT)
    for part, frame in (("train", training), ("test", testing)):
        identity = fit["partitions"][part]
        if (contract.groups_digest(frame) != identity["groups_sha256"]
                or contract.order_digest(frame) != identity["order_sha256"]):
            raise contract.ContractError("Partition changed since fit")
    vectorizer = load_vectorizer(fit, params)
    train, test = apply_tfidf(training, testing, vectorizer)
    vocab_digest = storage.vocabulary_digest(vectorizer)
    partitions = {}
    for part, matrix, frame, source in (
        ("train", train, training, contract.CLEAN_TRAIN),
        ("test", test, testing, contract.CLEAN_TEST),
    ):
        raw_digest = metadata["partitions"][part]["raw_sha256"]
        contract.require_digest(raw_digest, "raw_sha256")
        partitions[part] = {
            **storage.save_partition(part, matrix, frame, len(vectorizer.vocabulary_)),
            "raw_sha256": raw_digest,
            "normalized_sha256": metadata["sha256"][source.name],
        }

    contract.write_json(contract.FEATURES, {
        "format": "scipy-csr-npz", "dtype": "float64", "class_map": contract.CLASS_MAP,
        "params": params, "partitions": partitions, "vocabulary_sha256": vocab_digest,
        "source_sha256": metadata["source_sha256"], "split_sha256": metadata["split_sha256"],
        "preprocessing_version": metadata["preprocessing_version"],
        "preprocessing_sha256": contract.sha256(contract.PREPROCESSING),
        "sha256": contract.hashes(contract.TRAIN, contract.TRAIN_LABELS, contract.TEST,
                                  contract.TEST_LABELS, contract.VECTORIZER),
    })
    # Seal the earlier fit evidence together with the post-fit sparse outputs.
    hashes = contract.hashes(*contract.EXPORT_INPUTS)
    contract.write_json(contract.TRAINING, {
        "fit": fit, "fit_sha256": contract.sha256(contract.FIT),
        "sha256": {**hashes, **fit["bundle_training"]["sha256"]},
    })


if __name__ == "__main__":
    contract.cli(main)
