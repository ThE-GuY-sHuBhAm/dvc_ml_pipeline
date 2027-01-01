# Normalization-aware CV planning

WP-08B.1 is an offline diagnostic. It neither fits a vectorizer or classifier nor changes the outer split. The WP-07 entry point still uses its historical source-group semantics. Do not run it for the revised IMDb experiment without explicitly integrating the checked plan.

## Identities

* `row_id` is the zero-based data record position in the verified source CSV.
* `group_id` remains the original WP-05 `review-group-v1` identity.
* `normalized_sha256` is SHA-256 of the exact UTF-8 bytes returned by the shared `text-v2` adapter, including the empty string when applicable.
* `effective_group_id` is the `text-v2-connected-group-v1` component identity.

Each source group connects to every distinct normalized string observed among its records. The algorithm compares entire strings in memory. It unions all source groups incident to the same string, preserving chains of collisions and groups with multiple outputs. A digest ambiguity is an error. Each component ID is SHA-256 over the project's canonical JSON for `{"version":"text-v2-connected-group-v1","source_groups":[...]}` with member IDs sorted lexicographically.

No records or labels are changed. Both direct normalized collisions and complete components receive separate class counts. Any component with two classes blocks use for training, including a mixed component whose labels disagree only indirectly.

## Reproducing the frozen audit

Use the engineering worktree root, the retained Python 3.11.9 environment and the locally verified NLTK resource root. The audit requires the WP-08A files and the original WP-08B overlap evidence. It requires a fresh ignored output path and refuses to overwrite an existing audit. Preserve the original evidence when planning another run.

```powershell
$env:NLTK_DATA = Join-Path $env:APPDATA 'nltk_data'
& .\venv\Scripts\python.exe -B -s -m unittest tests.test_connected_cv
& .\venv\Scripts\python.exe -B -s audit_connected_cv.py
```

The runner checks the original source and partition identities, the pinned preprocessing implementation and the normalized CSV fingerprints recorded by WP-08B on Windows. The normalized CSV representation exists only in memory. Holdout rows are used for identity and outer-isolation checks. They never enter the graph or splitter.

The training rows are ordered by source row ID for deterministic grouping and splitting. A temporary frame gives WP-07 `checked_folds` the effective IDs. Its positional indices are mapped back to the caller's input order. Each component gets one zero-based validation fold. Replay reconstructs the graph and five folds with shuffled input and compares both the identities and assignments.

## Output and future receipt

The ignored `ml-pipeline-imdb-movies-review/data/wp08b1-audit/` directory contains the following evidence.

| File | Contents |
|---|---|
| `assignments.csv` | Training row, original group, normalized digest, component, original class ID and validation fold |
| `source_to_component.json` | Source group to effective component |
| `components.json` | Sorted membership and per-component counts |
| `effective_folds.json` | Effective component to validation fold |
| `label_conflicts.json` | All direct normalized collisions and mixed-label component details |
| `audit.json` | Completion marker, decision, counts, fold checks, provenance, replay and artifact hashes |

A missing completion marker means the audit is incomplete. A completed audit can still be blocked by mixed labels. Neither status grants training authorization.

For a future authorized training run, verify the frozen audit and assignment file digests independently. Pass only normalized training rows to `connected_cv.checked_training_folds`. Supply the original training order pin from WP-08A, the explicit source-to-component mapping and `audit["grouping"]` as expected provenance. This recomputes the graph and assignments and rejects changed membership, labels, normalized strings, mappings, fold identities and mixed-label components.

The returned pair contains positional folds and the required grouping fields. The future caller must use those exact folds and retain the grouping fields in its training receipt, including both grouping versions, preprocessing version, splitter settings and all three digests. The group assignment digest binds effective IDs to fold numbers. The row assignment digest additionally binds every normalized digest, source group, label and row ID. Never substitute historical fold numbers, regenerate source-only assignments for fitting, or insert extra fields into the WP-06 closed bundle manifest. WP-08B.1 emits no fit receipt.
