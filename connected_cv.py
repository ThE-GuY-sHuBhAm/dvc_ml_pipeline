"""Opt-in text-v2 CV planning. The input is an already normalized training frame.

The row_id and group_id columns always describe the original WP-05 records.
No review is retained in the returned plan. Only the temporary splitter view
uses component IDs in place of group_id.
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from dataset_integrity import FINGERPRINT
import pipeline_contract as c
from review_text.version import PREPROCESSING_VERSION
from training_workflow import checked_folds, fingerprint


VERSION = "text-v2-connected-group-v1"


def _text_id(text):
    return sha256(text.encode("utf-8")).hexdigest()


def check_outer_boundary(training, holdout):
    """Check before planning. Never send the holdout to the splitter."""
    for key in ("row_id", "group_id", "review"):
        if not set(training[key]).isdisjoint(holdout[key]):
            raise c.ContractError(f"Outer overlap in {key}")


def _components(frame):
    # Project each normalized-text vertex onto its adjacent source vertices.
    # Key by the entire string, including the empty string. Digests are for
    # persistence only. A digest ambiguity must not silently combine strings.
    parent = {}
    by_text = defaultdict(set)
    text_ids = {}
    class_counts = defaultdict(lambda: [0, 0])

    def find(group):
        while group != parent[group]:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for group, text, label in frame[["group_id", "review", "sentiment"]].itertuples(
            index=False, name=None):
        if not isinstance(text, str) or not isinstance(group, str):
            raise c.ContractError("Expected normalized strings and source group IDs")
        parent[group] = group
        by_text[text].add(group)
        class_counts[text][label] += 1

    for text, groups in by_text.items():
        key = _text_id(text)
        if text_ids.setdefault(key, text) != text:
            raise c.ContractError("Ambiguous normalized SHA-256")
        root = find(min(groups))
        for group in groups:
            parent[find(group)] = root

    members = defaultdict(list)
    for group in sorted(parent):
        members[find(group)].append(group)

    source_map, summaries = {}, {}
    for sources in members.values():
        component = fingerprint({"version": VERSION, "source_groups": sources})
        if component in summaries:
            raise c.ContractError("Ambiguous component SHA-256")
        source_map.update(dict.fromkeys(sources, component))
        summaries[component] = {
            "source_groups": sources, "source_group_count": len(sources),
            "records": 0, "normalized_strings": 0, "negative": 0, "positive": 0,
        }

    collisions = {}
    for key, text in text_ids.items():
        sources = by_text[text]
        component = source_map[min(sources)]
        negative, positive = class_counts[text]
        stats = summaries[component]
        stats["records"] += negative + positive
        stats["negative"] += negative
        stats["positive"] += positive
        stats["normalized_strings"] += 1
        if len(sources) > 1:
            collisions[key] = {
                "component": component, "source_groups": sorted(sources),
                "source_group_count": len(sources), "records": negative + positive,
                "negative": negative, "positive": positive,
                "classes": int(negative > 0) + int(positive > 0),
            }
    for stats in summaries.values():
        stats["classes"] = int(stats["negative"] > 0) + int(stats["positive"] > 0)
    return source_map, summaries, collisions


@dataclass
class FoldPlan:
    """Indices address the caller's input positions. The evidence is order independent."""

    folds: list
    source_to_component: dict
    components: dict
    collisions: dict
    assignments: dict
    rows: list
    provenance: dict

    @property
    def conflicts(self):
        return {k: v for k, v in self.components.items() if v["classes"] > 1}


def plan_folds(frame, *, train_order_sha256, count=5, seed=42, effective_groups=None):
    """Plan for diagnostics, including mixed-label components for review.

    train_order_sha256 is the trusted WP-05 training identity from the frozen
    split, never a digest supplied by the incoming rows themselves.
    """
    if FINGERPRINT != "review-group-v1" or PREPROCESSING_VERSION != "text-v2":
        raise c.ContractError("Connected grouping contract version mismatch")
    if type(count) is not int or count < 2 or type(seed) is not int or not 0 <= seed < 2**32:
        raise c.ContractError("Invalid fold settings")
    if not frame.columns.is_unique or not {"row_id", "group_id", "sentiment", "review"} <= set(frame):
        raise c.ContractError("Invalid training columns")
    if "partition" in frame and not frame.partition.eq("train").fillna(False).all():
        raise c.ContractError("Non-training partition")
    positions = np.argsort(frame.row_id.to_numpy(), kind="stable")
    ordered = frame.iloc[positions]
    if c.order_digest(ordered) != train_order_sha256:
        raise c.ContractError("Frozen training membership or label mismatch")
    mapping, components, collisions = _components(ordered)
    if effective_groups is not None and mapping != effective_groups:
        raise c.ContractError("Effective source-to-component mapping mismatch")

    view = ordered.assign(group_id=ordered.group_id.map(mapping))
    folds = checked_folds(view, count, seed)
    assignments = {}
    result = []
    for number, (left, right) in enumerate(folds):
        fit, valid = ordered.iloc[left], ordered.iloc[right]
        if (not set(fit.group_id).isdisjoint(valid.group_id)
                or not set(fit.review).isdisjoint(valid.review)):
            raise c.ContractError("Source group or normalized text crosses a CV boundary")
        validation_groups = set(view.iloc[right].group_id)
        if not validation_groups.isdisjoint(assignments):
            raise c.ContractError("Repeated validation component")
        assignments.update(dict.fromkeys(validation_groups, number))
        result.append((positions[left], positions[right]))
    if set(assignments) != set(components):
        raise c.ContractError("Incomplete component coverage")

    rows = []
    for row_id, source, text, label in ordered[["row_id", "group_id", "review", "sentiment"]].itertuples(
            index=False, name=None):
        component = mapping[source]
        rows.append({"row_id": row_id, "group_id": source, "normalized_sha256": _text_id(text),
                     "effective_group_id": component, "sentiment": label,
                     "validation_fold": assignments[component]})
    evidence = {
        "source_grouping_version": FINGERPRINT, "effective_grouping_version": VERSION,
        "preprocessing_version": PREPROCESSING_VERSION, "train_order_sha256": train_order_sha256,
        "strategy": "StratifiedGroupKFold", "n_splits": count, "shuffle": True, "random_state": seed,
        "source_to_component_sha256": fingerprint(mapping),
        "group_assignment_sha256": fingerprint(assignments),
        "row_assignment_sha256": fingerprint(rows),
    }
    return FoldPlan(result, mapping, components, collisions, assignments, rows, evidence)


def checked_training_folds(frame, *, train_order_sha256, effective_groups, expected_provenance,
                           count=5, seed=42):
    """Revalidate pinned IDs, normalized inputs and assignments before future CV.

    Return the checked positional folds together with the required grouping
    fields for the future training receipt. This interface performs no fitting.
    """
    if not isinstance(effective_groups, dict):
        raise c.ContractError("Explicit effective groups required")
    plan = plan_folds(frame, train_order_sha256=train_order_sha256, count=count,
                      seed=seed, effective_groups=effective_groups)
    if plan.conflicts:
        raise c.ContractError("Conflicting component labels require review")
    if plan.provenance != expected_provenance:
        raise c.ContractError("Frozen CV evidence mismatch")
    return plan.folds, plan.provenance
