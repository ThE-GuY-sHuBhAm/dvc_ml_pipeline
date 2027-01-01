"""Synthetic, fit-free regression checks for the text-v2 connected grouping."""

from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import connected_cv as cv
import pipeline_contract as c
from training_workflow import fingerprint


def group(name):
    return sha256(name.encode("utf-8")).hexdigest()


def records(*extra):
    # Already normalized synthetic strings. Distinct source IDs can share text.
    background = [(f"base-{i}", f"unique {chr(97 + i)}", i % 2) for i in range(20)]
    return pd.DataFrame(
        [(2 * i, group(name), text, label)
         for i, (name, text, label) in enumerate([*extra, *background])],
        columns=["row_id", "group_id", "review", "sentiment"],
    )


def plan(frame):
    return cv.plan_folds(frame, train_order_sha256=c.order_digest(frame))


def training_inputs(frame, audit):
    return cv.checked_training_folds(
        frame, train_order_sha256=audit.provenance["train_order_sha256"],
        effective_groups=audit.source_to_component, expected_provenance=audit.provenance,
    )


class TestConnectedCV(unittest.TestCase):
    def test_direct_collision_preserves_records_and_source_ids(self):
        frame = records(("A", "identical", 0), ("B", "identical", 0))
        original = frame.copy()
        audit = plan(frame)
        pd.testing.assert_frame_equal(frame, original)
        key = fingerprint({"version": "text-v2-connected-group-v1",
                           "source_groups": sorted([group("A"), group("B")])})
        self.assertEqual(audit.source_to_component[group("A")], key)
        self.assertEqual(audit.source_to_component[group("B")], key)
        self.assertEqual(audit.components[key]["records"], 2)
        self.assertEqual(audit.collisions[group("identical")]["component"], key)
        self.assertEqual(len(audit.rows), len(frame))
        self.assertNotIn("identical", repr(audit))

    def test_transitive_collision(self):
        frame = records(("A", "x", 1), ("C", "y", 1), ("B", "x", 1), ("B", "y", 1))
        audit = plan(frame)
        ids = {audit.source_to_component[group(name)] for name in "ABC"}
        self.assertEqual(len(ids), 1)
        stats = audit.components[ids.pop()]
        self.assertEqual((stats["source_group_count"], stats["normalized_strings"],
                          stats["records"], stats["classes"]), (3, 2, 4, 1))
        self.assertEqual(len(audit.collisions), 2)

    def test_one_source_multiple_normalized_strings(self):
        audit = plan(records(("A", "x", 0), ("A", "y", 0)))
        self.assertEqual(audit.rows[0]["validation_fold"], audit.rows[1]["validation_fold"])
        self.assertFalse(audit.collisions)
        self.assertEqual(audit.components[audit.source_to_component[group("A")]]["normalized_strings"], 2)

    def test_no_merge_for_different_strings(self):
        frame = records(("A", "x", 1), ("B", "x ", 1))
        audit = plan(frame)
        self.assertEqual(len(audit.components), len(frame))
        self.assertEqual(len(set(audit.source_to_component.values())), len(frame))
        self.assertFalse(audit.conflicts)

    def test_conflict_persists_and_blocks_training(self):
        frame = records(("A", "x", 1), ("B", "x", 0), ("B", "y", 0), ("C", "y", 0))
        audit = plan(frame)
        self.assertEqual(len(audit.conflicts), 1)
        stats = next(iter(audit.conflicts.values()))
        self.assertEqual((stats["negative"], stats["positive"], stats["records"]), (3, 1, 4))
        self.assertEqual(audit.collisions[group("x")]["classes"], 2)
        self.assertEqual(audit.collisions[group("y")]["classes"], 1)
        self.assertEqual([r["sentiment"] for r in audit.rows], frame.sentiment.tolist())
        with self.assertRaisesRegex(c.ContractError, "Conflicting"):
            training_inputs(frame, audit)

    def test_order_independent_ids_assignments_and_returned_positions(self):
        frame = records(("A", "x", 0), ("B", "x", 0))
        a = plan(frame)
        shuffled = frame.sample(frac=1, random_state=17).reset_index(drop=True)
        b = cv.plan_folds(shuffled, train_order_sha256=c.order_digest(frame))
        self.assertEqual(a.rows, b.rows)
        self.assertEqual(a.provenance, b.provenance)
        self.assertEqual(a.components, b.components)
        for (_, left), (_, right) in zip(a.folds, b.folds):
            self.assertEqual(frame.iloc[left].row_id.tolist(), shuffled.iloc[right].row_id.tolist())

    def test_all_three_boundaries_and_receipt_fields(self):
        frame = records(("A", "x", 0), ("B", "x", 0), ("B", "y", 0))
        audit = plan(frame)
        folds, fields = training_inputs(frame, audit)
        self.assertEqual(fields["source_grouping_version"], "review-group-v1")
        self.assertEqual(fields["effective_grouping_version"], cv.VERSION)
        self.assertEqual(fields["group_assignment_sha256"], fingerprint(audit.assignments))
        for left, right in folds:
            a, b = frame.iloc[left], frame.iloc[right]
            for part in (a, b):
                self.assertEqual(set(part.sentiment), {0, 1})
            self.assertTrue(set(a.group_id).isdisjoint(b.group_id))
            self.assertTrue(set(a.review).isdisjoint(b.review))
            self.assertTrue(set(a.group_id.map(audit.source_to_component)).isdisjoint(
                b.group_id.map(audit.source_to_component)))

    def test_complete_coverage(self):
        frame = records(("A", "", 1), ("B", "", 1))
        audit = plan(frame)
        self.assertEqual(len(audit.folds), 5)
        self.assertIn(group(""), audit.collisions)
        valid = np.concatenate([right for _, right in audit.folds])
        np.testing.assert_array_equal(np.sort(valid), np.arange(len(frame)))
        self.assertEqual(set(audit.assignments), set(audit.components))

    def test_holdout_rejected_before_splitter(self):
        frame = records()
        expected = c.order_digest(frame)
        with patch.object(cv, "checked_folds") as split:
            for bad in (frame.assign(partition="holdout"), frame.iloc[:-1],
                        pd.concat([frame, frame.iloc[:1].assign(row_id=999)])):
                with self.assertRaises(c.ContractError):
                    cv.plan_folds(bad, train_order_sha256=expected)
            split.assert_not_called()

    def test_outer_check_blocks_normalized_match_between_different_groups(self):
        train, test = records().iloc[:10].copy(), records().iloc[10:].copy()
        cv.check_outer_boundary(train, test)
        test.loc[10, "review"] = train.review.iloc[0]
        with self.assertRaisesRegex(c.ContractError, "review"):
            cv.check_outer_boundary(train, test)

    def test_normalized_input_and_relationship_sensitivity(self):
        frame = records()
        a = plan(frame)
        frame.loc[0, "review"] = "changed"
        b = plan(frame)
        self.assertEqual(a.source_to_component, b.source_to_component)
        self.assertNotEqual(a.provenance["row_assignment_sha256"], b.provenance["row_assignment_sha256"])
        with self.assertRaisesRegex(c.ContractError, "evidence"):
            training_inputs(frame, a)
        frame.loc[0, "review"] = frame.review.iloc[2]
        merged = plan(frame)
        self.assertNotEqual(a.provenance["source_to_component_sha256"],
                            merged.provenance["source_to_component_sha256"])
        self.assertNotEqual(a.provenance["group_assignment_sha256"],
                            merged.provenance["group_assignment_sha256"])
        with self.assertRaisesRegex(c.ContractError, "mapping"):
            training_inputs(frame, a)

    def test_hash_ambiguity_fails_closed(self):
        with patch.object(cv, "_text_id", return_value="f" * 64):
            with self.assertRaisesRegex(c.ContractError, "Ambiguous"):
                plan(records())

    def test_five_folds_infeasible_after_merges(self):
        frame = records()
        frame.loc[frame.sentiment.eq(1), "review"] = "one positive group"
        with self.assertRaisesRegex(c.ContractError, "independent groups"):
            plan(frame)


if __name__ == "__main__":
    unittest.main()
