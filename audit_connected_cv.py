"""Reproduce the WP-08B.1 assignment audit offline. No feature or model stage."""

import csv
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from connected_cv import check_outer_boundary, plan_folds
from dataset_integrity import FINGERPRINT, validate_source
import model_manifest as schema
import pipeline_contract as c
from review_text.adapters import normalize_training_review
from review_text.resources import get_resources, _ENGLISH_SHA256, _WORDNET_SHA256
from review_text.version import PREPROCESSING_VERSION
from training_workflow import fingerprint


DATA = c.PROJECT / "data"
FROZEN = DATA / "wp08a-audit"
PREVIOUS = DATA / "wp08b-run" / "preflight"
OUTPUT = DATA / "wp08b1-audit"
AUDIT_SHA = "456aa8cfa2543235bf17f481b5bdb00b0c1383f486ebf83c160ffbcb449b9e5c"
OVERLAP_SHA = "e53ea5ac1887da3f5d87d98768f7e6c2488c031984e9c246736b3d1d2bdf370e"


def require(condition, message):
    if not condition:
        raise c.ContractError(message)


def load_frozen():
    audit = FROZEN / "audit.json"
    diagnostic = PREVIOUS / "normalized_overlap_audit.json"
    require(c.sha256(audit) == AUDIT_SHA and c.sha256(diagnostic) == OVERLAP_SHA,
            "Frozen evidence changed")
    info = c.read_json(audit)
    previous = c.read_json(diagnostic)
    ref = previous["metadata"]
    require(ref["implementation_sha256"] == c.normalization_hashes()
            and ref["preprocessing_version"] == PREPROCESSING_VERSION
            and ref["grouping_version"] == FINGERPRINT
            and ref["resource_sha256"] == {"english_stopwords": _ENGLISH_SHA256,
                                            "wordnet": _WORDNET_SHA256},
            "Preprocessing or grouping identity mismatch")
    runtime = dict(schema.runtime_versions(), pandas=pd.__version__)
    require(runtime == info["runtime"], "WP-08A environment mismatch")
    for name, digest in info["implementation_sha256"].items():
        require(c.sha256(Path(name)) == digest, "Frozen implementation mismatch")
    source = FROZEN / "imdb_dataset.csv"
    require(c.sha256(source) == info["verified_copy"]["sha256"] == ref["source_sha256"],
            "Authoritative dataset mismatch")
    for name, entry in info["proposed_artifacts"].items():
        require(c.sha256(FROZEN / name) == entry["sha256"], "Frozen split artifact mismatch")

    def read(path):
        return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False,
                           skip_blank_lines=False, dtype={"review": str})

    frame = validate_source(read(source), 50000)
    index = pd.read_csv(FROZEN / "assignments.csv", dtype=str, keep_default_na=False)
    require(index.row_id.tolist() == frame.row_id.astype(str).tolist()
            and index.group_id.tolist() == frame.group_id.tolist()
            and set(index.partition) == {"train", "holdout"}, "Row or source group mismatch")
    # Use only outer membership. Historical fold numbers never enter the splitter.
    parts = {}
    for side in ("train", "holdout"):
        rows = frame.loc[index.partition.eq(side)].copy().reset_index(drop=True)
        raw = read(FROZEN / f"proposed_{side}.csv")
        expected = info["outer"]["partitions"][side]
        require(rows.review.equals(raw.review)
                and rows.sentiment.equals(raw.sentiment.map(c.CLASS_MAP))
                and c.order_digest(rows) == expected["order_sha256"]
                and c.groups_digest(rows) == expected["groups_sha256"],
                "Frozen outer partition mismatch")
        parts[side] = rows
    return parts["train"], parts["holdout"], info, previous


def normalize(train, holdout, previous):
    get_resources()  # Verifies the exact stopwords and WordNet member digests.
    for name, rows, ref in (("train", train, c.CLEAN_TRAIN), ("test", holdout, c.CLEAN_TEST)):
        before = c.order_digest(rows)
        rows["review"] = rows.review.map(normalize_training_review)
        require(c.order_digest(rows) == before, "Record identity changed")
        # Match WP-08B's in-memory CSV fingerprint. No review text is persisted.
        digest = schema.digest(rows.to_csv(index=False, lineterminator="\r\n").encode("utf-8"))
        require(digest == previous["metadata"]["sha256"][ref.name],
                "Normalized partition differs from the verified WP-08B input")
        print(name, len(rows), "records normalized", flush=True)
    check_outer_boundary(train, holdout)


def describe(rows):
    return {
        "rows": len(rows), "source_groups": int(rows.group_id.nunique()),
        "effective_groups": int(rows.effective_group_id.nunique()),
        "normalized_strings": int(rows.review.nunique()),
        "negative": int(rows.sentiment.eq(0).sum()), "positive": int(rows.sentiment.eq(1).sum()),
        "order_sha256": c.order_digest(rows),
    }


def validate_folds(train, plan):
    rows = train.assign(effective_group_id=train.group_id.map(plan.source_to_component))
    coverage = np.zeros(len(rows), dtype=int)
    reports = []
    for i, (fit, valid) in enumerate(plan.folds):
        a, b = rows.iloc[fit], rows.iloc[valid]
        overlap = {key: len(set(a[key]) & set(b[key]))
                   for key in ("row_id", "group_id", "effective_group_id", "review")}
        require(not any(overlap.values()) and len(a) + len(b) == len(rows)
                and set(a.sentiment) == set(b.sentiment) == {0, 1}
                and b.effective_group_id.map(plan.assignments).eq(i).all(),
                "Fold isolation, class or assignment failure")
        np.add.at(coverage, valid, 1)
        reports.append({"fold": i, "training": describe(a), "validation": describe(b),
                        "overlap": overlap})
    require(len(reports) == 5 and np.all(coverage == 1)
            and sum(f["validation"]["effective_groups"] for f in reports) == len(plan.components),
            "Incomplete validation coverage")
    return reports


def audit_components(plan, previous):
    historical = previous["all_multigroup_strings"]
    detected = collision_membership(plan.rows, plan.collisions)
    require(set(historical) == set(plan.collisions), "Different set of normalized collisions")
    direct = set()
    for key, stats in plan.collisions.items():
        require({(r["row_id"], r["group_id"]) for r in historical[key]} == detected[key],
                "Historical collision membership mismatch")
        direct.update(combinations(stats["source_groups"], 2))
    pairs = sum(n * (n - 1) // 2 for n in (v["source_group_count"] for v in plan.components.values()))
    return {
        "direct_colliding_strings": len(plan.collisions),
        "direct_source_pairs": len(direct), "transitive_only_pairs": pairs - len(direct),
        "source_groups_per_component": dict(Counter(s["source_group_count"]
                                                     for s in plan.components.values())),
        "records_per_component": dict(Counter(s["records"] for s in plan.components.values())),
        "multi_string_components": sum(s["normalized_strings"] > 1 for s in plan.components.values()),
        "conflicting_components": len(plan.conflicts),
        "records_in_conflicting_components": sum(x["records"] for x in plan.conflicts.values()),
        "conflicting_normalized_collisions": sum(v["classes"] > 1 for v in plan.collisions.values()),
    }


def collision_membership(rows, keys):
    membership = {key: set() for key in keys}
    for r in rows:
        if r["normalized_sha256"] in membership:
            membership[r["normalized_sha256"]].add((r["row_id"], r["group_id"]))
    return membership


def publish(plan, report):
    # Exclusive writes. Only a complete audit has an audit.json marker.
    OUTPUT.mkdir(exist_ok=False)

    def write(name, data):
        with (OUTPUT / name).open("xb") as stream:
            stream.write(schema.canonical(data) + b"\n")

    with (OUTPUT / "assignments.csv").open("x", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plan.rows[0]))
        writer.writeheader()
        writer.writerows(plan.rows)
    write("components.json", plan.components)
    write("source_to_component.json", plan.source_to_component)
    write("effective_folds.json", plan.assignments)
    write("label_conflicts.json", {"mixed_components": plan.conflicts,
                                   "all_normalized_collisions": plan.collisions})
    report["artifact_sha256"] = c.hashes(*OUTPUT.iterdir())
    write("audit.json", report)


def main():
    start = time.perf_counter()
    require(Path.cwd() == Path(__file__).resolve().parent
            and OUTPUT.absolute() == OUTPUT.resolve() and not OUTPUT.exists()
            and not OUTPUT.is_symlink(), "Run in the worktree with an unused audit destination")
    ignored = subprocess.run(["git", "--no-optional-locks", "check-ignore", "-q", "--",
                              OUTPUT.as_posix() + "/"], check=False)
    require(ignored.returncode == 0, "Git must ignore the audit directory")
    train, holdout, info, previous = load_frozen()
    normalize(train, holdout, previous)
    frozen = info["outer"]["partitions"]
    settings = {"train_order_sha256": frozen["train"]["order_sha256"], "count": 5, "seed": 42}
    plan = plan_folds(train, **settings)
    reports = validate_folds(train, plan)
    summary = audit_components(plan, previous)
    print("First assignment and isolation checks complete", summary, flush=True)

    # Different input order, independent graph and splitter construction.
    replay = plan_folds(train.sample(frac=1, random_state=17).reset_index(drop=True), **settings)
    require(plan.provenance == replay.provenance and plan.rows == replay.rows
            and plan.components == replay.components and plan.assignments == replay.assignments
            and plan.collisions == replay.collisions, "Deterministic replay failed")
    report = {
        "scope": "WP-08B.1 grouping only", "model_fits": 0, "evaluations": 0,
        "decision": "blocked_label_conflicts" if plan.conflicts else "grouping_checks_passed",
        "source_sha256": info["verified_copy"]["sha256"], "frozen_audit_sha256": AUDIT_SHA,
        "previous_overlap_sha256": OVERLAP_SHA, "runtime": info["runtime"],
        "preprocessing": previous["metadata"], "training_rows": len(train),
        "source_groups": len(plan.source_to_component), "effective_groups": len(plan.components),
        "normalized_training_strings": int(train.review.nunique()), "holdout_rows": len(holdout),
        "holdout_order_sha256": c.order_digest(holdout), "outer_normalized_overlap": 0,
        "outer_source_group_overlap": 0, "holdout_rows_in_cv": 0, "summary": summary,
        "folds": reports, "validated_once": len(train), "components_validated_once": len(plan.assignments),
        "grouping": plan.provenance, "shuffled_replay": replay.provenance,
        "historical_assignment_sha256": info["fold_assignments"]["group_assignment_sha256"],
        "implementation_sha256": c.hashes(Path(__file__), Path("connected_cv.py")),
        "elapsed_seconds_before_writes": round(time.perf_counter() - start, 3),
    }
    publish(plan, report)
    print(report["decision"], plan.provenance, flush=True)


if __name__ == "__main__":
    c.cli(main)
