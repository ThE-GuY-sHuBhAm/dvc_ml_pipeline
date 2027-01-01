"""Source validation and leakage-resistant holdout selection for IMDb reviews."""

import hashlib
import html
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import pipeline_contract as c


FINGERPRINT = "review-group-v1"
_APOSTROPHES = str.maketrans({ch: "'" for ch in "\u2018\u2019\u02bc\uff07"})
_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)


def canonical_review(text: str) -> str:
    """Retain lexical content, punctuation and digits. Never use model tokens."""
    if not isinstance(text, str):
        raise c.ContractError("Missing or non-string review")
    decoded = _BREAK.sub(" ", html.unescape(text)).translate(_APOSTROPHES)
    canonical = " ".join(unicodedata.normalize("NFC", decoded.lower()).split())
    if not canonical:
        raise c.ContractError("Missing or blank review")
    return canonical


def duplicate_group(text: str) -> str:
    return hashlib.sha256(canonical_review(text).encode("utf-8")).hexdigest()


def _label(value) -> int:
    if isinstance(value, str) and value in c.CLASS_MAP:
        return c.CLASS_MAP[value]
    if type(value) is not bool and isinstance(value, (int, np.integer)) and value in (0, 1):
        return int(value)
    raise c.ContractError("Unexpected sentiment label. Expected negative/positive or 0/1")


def validate_source(frame: pd.DataFrame, expected_rows: int) -> pd.DataFrame:
    """Assign each source position a unique identity, including exact repeats."""
    if frame.empty or len(frame) != expected_rows:
        raise c.ContractError(f"Expected {expected_rows} source rows, found {len(frame)}")
    if not frame.columns.is_unique or not {"review", "sentiment"}.issubset(frame.columns):
        raise c.ContractError("Expected unique review and sentiment columns")
    if {"row_id", "group_id"}.intersection(frame.columns):
        raise c.ContractError("Source contains reserved row_id or group_id columns")
    if frame["review"].isna().any():
        raise c.ContractError("Missing review")
    if frame["sentiment"].isna().any() or frame["sentiment"].eq("").any():
        raise c.ContractError("Missing sentiment label")
    result = frame.reset_index(drop=True).copy()
    result["sentiment"] = result["sentiment"].map(_label)
    result["row_id"] = np.arange(len(result))
    result["group_id"] = result["review"].map(duplicate_group)
    if set(result["sentiment"]) != {0, 1}:
        raise c.ContractError("Both sentiment classes are required")
    return result


def _candidates(counts, fraction, seed):
    """Try all small partitions. For larger ones, repair sampled group splits
    with singletons of the right class, never by splitting a duplicate group.
    """
    n = len(counts)
    rng = np.random.default_rng(seed)
    if n <= 12:
        order = rng.permutation(n)
        for bits in range(1, 2**n - 1):
            yield order[((bits >> np.arange(n)) & 1) == 1]
        return

    singletons = counts.sum(axis=1) == 1
    pools = [rng.permutation(np.flatnonzero(singletons & (counts[:, k] == 1)))
             for k in (0, 1)]
    target = np.rint(counts.sum(axis=0) * fraction).astype(int)
    target = np.clip(target, 1, counts.sum(axis=0) - 1)
    splitter = GroupShuffleSplit(n_splits=64, test_size=fraction, random_state=seed)
    # The input is already one row per group. Score actual row and class
    # counts below, because GroupShuffleSplit sizes the holdout in groups.
    for _, chosen in splitter.split(counts, groups=np.arange(n)):
        yield chosen
        fixed = chosen[~singletons[chosen]]
        need = np.maximum(0, target - counts[fixed].sum(axis=0))
        yield np.concatenate([fixed, pools[0][:need[0]], pools[1][:need[1]]])


def choose_groups(counts, fraction, seed):
    """Minimize row and class errors subject to explicit feasibility bounds."""
    totals = counts.sum(axis=0)
    if ((counts > 0).sum(axis=0) < 2).any():
        raise c.ContractError("Each class needs at least two independent groups")
    n = int(totals.sum())
    target = n * fraction
    size_limit = max(1.0, 0.01 * n, counts.sum(axis=1).max() / 2)
    best, selected = None, None
    for positions in _candidates(counts, fraction, seed):
        test = counts[positions].sum(axis=0)
        train = totals - test
        if min(*test, *train) < 1:
            continue
        size_error = abs(test.sum() - target)
        if size_error > size_limit:
            continue
        # Allow a one-row rounding error or one percentage point per side.
        error = abs(test[1] - test.sum() * totals[1] / n)
        if error > max(1.0, 0.01 * min(test.sum(), train.sum())):
            continue
        score = (size_error + error, size_error, error)
        if best is None or score < best:
            best, selected = score, positions
            if score[0] == 0:
                break
    if selected is None:
        raise c.ContractError("No isolated split found within size and class tolerances")
    return selected, float(size_limit)


def _distribution(frame):
    return {str(k): int((frame["sentiment"] == k).sum()) for k in (0, 1)}


def split_reviews(source, *, expected_rows, test_size, random_state):
    """Return two source-ordered frames and a review-free integrity audit."""
    if (type(test_size) is not float or not 0 < test_size < 1
            or type(random_state) is not int or not 0 <= random_state < 2**32
            or type(expected_rows) is not int or expected_rows < 1):
        raise c.ContractError("Invalid data_ingestion split configuration")
    frame = validate_source(source, expected_rows)
    groups = frame.groupby("group_id", sort=True)
    counts = groups["sentiment"].value_counts().unstack(fill_value=0).loc[:, [0, 1]]
    selected, size_limit = choose_groups(counts.to_numpy(), test_size, random_state)
    mask = frame["group_id"].isin(counts.index[selected])
    train, test = frame.loc[~mask].copy(), frame.loc[mask].copy()
    if set(train.group_id) & set(test.group_id):
        raise c.ContractError("Duplicate groups cross the holdout boundary")
    if sorted([*train.row_id, *test.row_id]) != list(range(expected_rows)):
        raise c.ContractError("Split lost or repeated source records")

    # Singletons implicitly represent one record and one distinct source text.
    sizes = counts.sum(axis=1)
    distinct = groups["review"].nunique()
    repeats = {
        key: {"rows": int(size), "distinct_reviews": int(distinct[key]),
              "negative": int(counts.at[key, 0]), "positive": int(counts.at[key, 1])}
        for key, size in sizes[sizes > 1].items()
    }
    audit = {
        "size_tolerance_rows": size_limit,
        "class_tolerance_rows": max(1.0, 0.01 * min(len(train), len(test))),
        "fingerprint": FINGERPRINT, "records": len(frame), "groups": len(counts),
        "class_counts": _distribution(frame),
        "duplicate_records": int(source.duplicated().sum()),
        "duplicate_reviews": int(source["review"].duplicated().sum()),
        "raw_conflicts": int((frame.groupby("review")["sentiment"].nunique() > 1).sum()),
        "duplicate_groups": repeats,
        "large_groups": sizes.index[sizes >= 10].tolist(),
        "conflicting_groups": counts.index[(counts > 0).all(axis=1)].tolist(),
        "group_overlap": 0, "raw_test_rows_in_train": int(test.review.isin(train.review).sum()),
        "partitions": {
            name: {"rows": len(part), "class_counts": _distribution(part),
                   "order_sha256": c.order_digest(part)}
            for name, part in (("train", train), ("test", test))
        },
    }
    return train, test, audit
