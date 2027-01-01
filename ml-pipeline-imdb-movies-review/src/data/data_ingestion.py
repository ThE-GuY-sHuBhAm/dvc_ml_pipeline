"""Validate source records and create a deterministic group-isolated holdout."""

import csv
from pathlib import Path
import sys

import pandas as pd

# DVC invokes this file by path, so include the repository root for shared code.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pipeline_contract as contract
from dataset_integrity import split_reviews


def main() -> None:
    params = contract.settings(
        "data_ingestion", dataset_kind=str, expected_rows=int, test_size=float, random_state=int
    )
    kind = params.pop("dataset_kind")
    if (kind not in ("imdb", "synthetic") or not 0 < params["test_size"] < 1 or params["expected_rows"] < 1
            or not 0 <= params["random_state"] < 2**32):
        raise contract.ContractError("Invalid data_ingestion split configuration")
    contract.require_files(contract.SOURCE)
    source_hash = contract.sha256(contract.SOURCE)
    with contract.SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        if len(set(header)) != len(header):
            raise contract.ContractError("Duplicate source column names")
    frame = pd.read_csv(contract.SOURCE, keep_default_na=False, skip_blank_lines=False,
                        dtype={"review": str}, encoding="utf-8-sig")
    if not isinstance(frame.index, pd.RangeIndex):
        raise contract.ContractError("Unexpected source fields outside CSV header")
    train, test, audit = split_reviews(frame, **params)
    for split, path in ((train, contract.RAW_TRAIN), (test, contract.RAW_TEST)):
        with contract.output(path) as temp:
            split.to_csv(temp, index=False)
    contract.write_json(contract.SPLIT, {
        **audit, "dataset_kind": kind, "source_name": contract.SOURCE.name,
        "source_sha256": source_hash, "params": params,
        "sha256": contract.hashes(contract.RAW_TRAIN, contract.RAW_TEST),
    })


if __name__ == "__main__":
    contract.cli(main)
