# Architecture guide

[Project overview](../../README.md) · [Evaluation](../model-evaluation.md) · [Reproduction](../reproducibility.md)

Start with the decision you want to verify. Each diagram links to the implementation responsible for that decision.

| View | Follow this path | Key distinction |
| --- | --- | --- |
| [1 · System](system.md) | Local input → experiment → release boundary → service | CI verifies software. An independent authority approves a specific model. |
| [2 · Training](training.md) | Grouped split → fold-local TF-IDF → final fit → evaluation | The five DVC stages and the connected-group experiment use different fold identities. |
| [3 · Inference](release-and-inference.md) | Manifest → approval → model loading → response | Authentic bytes can still belong to an unapproved candidate. |

## Follow the evidence

- **Which data was scored?** [Dataset recovery](../reproducibility.md#dataset-identity-and-recovery) identifies the CSV. [Evaluation](../model-evaluation.md) records the split, counts and class-specific errors.
- **What crosses the release boundary?** [Model lifecycle](../model-lifecycle.md) separates the bundle from trust and approval. [Historical files](../historical-artifacts.md) explain why a tracked pickle is insufficient.
- **What runs on a push?** The [workflow](../../.github/workflows/ci.yaml) selects the [verification suites](../../tests/ci_verification.py). The [CI audit](../../ml-pipeline-imdb-movies-review/docs/ci.md) describes the change from the older automation.

Solid arrows trace data or decisions. Dotted arrows identify shared dependencies and verification. The diagrams are editable Mermaid source. The serving paths show the conditions for a ready service. No approved IMDb bundle is distributed.
