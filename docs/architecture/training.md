# Training pipeline

[Architecture guide](README.md) · [Next · Release and inference](release-and-inference.md)

The [DVC graph](../../dvc.yaml) puts model building **before** feature export. Fitting TF-IDF once on the whole training partition before cross-validation would expose each validation fold to its own vocabulary and document frequencies.

```mermaid
---
config:
  flowchart:
    nodeSpacing: 24
    rankSpacing: 32
    padding: 9
---
flowchart TB
    subgraph data["1–2 · Data preparation"]
        ingest["data_ingestion"] --> split["Grouped outer split"]
        split --> prep["data_preprocessing"]
        prep --> train["Training text"]
        prep --> test["Held-out text"]
    end
    subgraph fit["3 · model_building"]
        folds["StratifiedGroupKFold"] --> fresh["Fresh TF-IDF and classifier per fold"]
        fresh --> score["Score each validation fold"]
        score --> pass{"All five folds passed?"}
        pass -->|Yes| final["Refit on all training rows"]
        pass -->|No| halt["Stop"]
    end
    subgraph exportStage["4 · feature_engineering"]
        export["Transform without fitting"] --> csr["CSR matrices and labels"]
    end
    subgraph metrics["5 · model_evaluation"]
        verify["Check pair and test inputs"] --> evaluate["Score holdout"]
        evaluate --> evidence["Metrics, matrix and candidate.json"]
    end
    train --> folds
    final -->|Vectorizer and receipt| export
    train --> export
    test --> export
    final -->|Classifier| verify
    csr -->|Test partition| verify
    classDef separate fill:#e0edff,stroke:#3465a4,color:#122e58
    classDef guard fill:#fff3cd,stroke:#96640d,color:#472d00
    classDef blocked fill:#fee2e2,stroke:#b33939,color:#601818
    class test,csr separate
    class pass,verify guard
    class halt blocked
```

*The holdout has no path into vocabulary fitting or fold selection. The stage-4 arrows carry transformations using the already fitted vectorizer.*

## Which grouping does the diagram use?

| Path | Fold identity | End product |
| --- | --- | --- |
| [Default DVC model building](../../ml-pipeline-imdb-movies-review/src/models/model_building.py) | [Source groups](../../training_workflow.py) from the conservative review fingerprint | Local sparse exports and evaluation evidence |
| [WP-08B experiment](../../run_effective_experiment.py) | [Connected components](../../connected_cv.py) of source groups sharing any normalized text | Recorded five-fold results, one holdout evaluation and a verified experimental bundle |

The experiment validates the frozen outer split and fold assignments in [effective training](../../effective_training.py). It applies the same fold-local fitting rule, then transforms held-out text directly with its final vectorizer. It does not obtain its scores by rerunning the five DVC stages.

[Stage input and output contracts](../../ml-pipeline-imdb-movies-review/docs/pipeline.md) · [Measured results](../model-evaluation.md)
