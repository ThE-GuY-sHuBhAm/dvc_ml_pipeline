"""Select by grouped text CV and fit the final reference pipeline on training only."""

import math
from pathlib import Path
import sys

# DVC invokes this file by path, so include the repository root for shared code.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pipeline_contract as contract
from training_workflow import fit_training


def main():
    params = contract.settings(
        "model_building", n_estimators=int, learning_rate=float, cv_folds=int, random_state=int
    )
    if (params["n_estimators"] < 1 or params["cv_folds"] < 2
            or not 0 < params["learning_rate"] < math.inf
            or not 0 <= params["random_state"] < 2**32):
        raise contract.ContractError("Invalid model_building hyperparameters in params.yaml")

    features = contract.settings("feature_engineering", max_features=int, ngram_range=list)
    contract.validate_tfidf(features)
    inputs = contract.hashes(*contract.TRAINING_INPUTS)
    metadata = contract.read_json(contract.PREPROCESSING)
    frame = contract.read_reviews(contract.CLEAN_TRAIN, "train", metadata)
    final, pair, receipt = fit_training(frame, metadata, params, features)
    for path in (contract.MODEL, contract.VECTORIZER):
        with contract.output(path) as temp:
            temp.write_bytes(pair[path.name])
    contract.write_json(contract.FIT, {**receipt, "inputs": inputs})
    return final, receipt


if __name__ == "__main__":
    contract.cli(main)
