# Historical artifact inventory

[Project overview](../README.md) · [Current evaluation](model-evaluation.md) · [Release controls](model-lifecycle.md)

All 40 entries below were already tracked at `aaeeb775b8fb8c5ad120f5d884c295f7feb1d5f7`. These artifacts predate the current candidate. Their presence in Git gives them no serving authority.

## Findings

| Area | Files | Git bytes | Windows checkout bytes |
| --- | ---: | ---: | ---: |
| `mlflow.db` | 1 | 585,728 | 585,728 |
| `mlruns/0/` run outputs excluding the model directory | 8 | 73,044 | 73,068 |
| `mlruns/0/models/` | 20 | 562,193 | 562,396 |
| `dvclive/` | 7 | 385 | 404 |
| `dvc.lock` | 1 | 4,206 | 4,341 |
| `ml-pipeline-imdb-movies-review/notebooks/` | 3 | 19,906,264 | 19,918,228 |
| **Total** | **40** | **21,131,820** | **21,144,165** |

The `mlruns/` subtotal is 28 files, 635,237 Git bytes and 635,464 checkout bytes. Git sizes count each path, including duplicate content, before compression. Checkout sizes reflect local text line endings. The TMDB CSV accounts for most of this inventory.

### Interpreting the records

- The read-only SQLite inventory found 38 runs, four logged models and one registered model record. None establishes independent approval. The four MLmodel records describe January–February 2026 cloudpickle artifacts with MLflow 3.8.1 and scikit-learn 1.8.0. They lack the required four-file IMDb bundle structure.
- Four historical metrics files report accuracies of 72%, 72%, 79.775% and 80.175%. Two paths share identical metric and confusion matrix Git blobs. These scores lack the current experiment's verified split and connected-fold context. Do not use them as comparable baselines.
- The eight-stage lock includes older registration and testing entries. The [current five-stage graph](../dvc.yaml) ends at evaluation. The DVCLive files and historical notebook outputs are separate from the [reported real-data run](model-evaluation.md).
- The tracked TMDB notebook CSV contains review-related fields. The IMDb pipeline has a separate input and recovery record. No rows are reproduced here.

### Disclosure and cleanup decisions

The audit examined metadata as text and queried SQLite read-only. Notebook output was inspected as data. No notebook code or historical pickle was executed or deserialized. The review found local machine paths in metadata. Apparent token matches came from scikit-learn HTML/CSS identifiers and ordinary language in the CSV. No credible credential exposure was identified. Pattern checks do not cover every possible secret, embedded image content or serialized object.

A separate review should decide whether the TMDB data can be redistributed, whether local paths or stored experiment details warrant redaction, and whether to retain the old database, pickles, plots and lock in the public tree. Removing files in a later commit would still leave historical copies accessible. The [ignore rules](../.gitignore) do not untrack existing files. This inventory makes no change to the artifacts or history.

## Exact paths

Every row has Git status **tracked and unchanged** at the audited revision. Paths are relative to the repository root.

<details>
<summary>Show all 40 tracked paths, file types and byte counts</summary>

| Path | Type | Git bytes | Checkout bytes |
| --- | --- | ---: | ---: |
| `dvc.lock` | DVC lock (YAML) | 4,206 | 4,341 |
| `dvclive/metrics.json` | JSON | 181 | 188 |
| `dvclive/params.yaml` | YAML | 31 | 33 |
| `dvclive/plots/metrics/accuracy.tsv` | TSV metrics | 35 | 37 |
| `dvclive/plots/metrics/f1_score.tsv` | TSV metrics | 35 | 37 |
| `dvclive/plots/metrics/precision.tsv` | TSV metrics | 36 | 38 |
| `dvclive/plots/metrics/recall.tsv` | TSV metrics | 33 | 35 |
| `dvclive/plots/metrics/roc_auc.tsv` | TSV metrics | 34 | 36 |
| `ml-pipeline-imdb-movies-review/notebooks/.gitkeep` | Empty placeholder | 0 | 0 |
| `ml-pipeline-imdb-movies-review/notebooks/initial_code.ipynb` | Notebook (JSON) | 81,327 | 83,290 |
| `ml-pipeline-imdb-movies-review/notebooks/tmdb_movies_preprocessed.csv` | CSV | 19,824,937 | 19,834,938 |
| `mlflow.db` | SQLite database | 585,728 | 585,728 |
| `mlruns/0/18d0ea1dc10a4d0d87c86aa94d16dace/artifacts/confusion_matrix.png` | PNG matrix | 17,422 | 17,422 |
| `mlruns/0/18d0ea1dc10a4d0d87c86aa94d16dace/artifacts/metrics/metrics.json` | JSON | 166 | 172 |
| `mlruns/0/3f9c4d296b7642559cc0ce1fffef8ed8/artifacts/confusion_matrix.png` | PNG matrix | 17,422 | 17,422 |
| `mlruns/0/3f9c4d296b7642559cc0ce1fffef8ed8/artifacts/metrics/metrics.json` | JSON | 166 | 172 |
| `mlruns/0/4518a40bbc7f44d69d1d940173fd41e6/artifacts/confusion_matrix.png` | PNG matrix | 18,677 | 18,677 |
| `mlruns/0/4518a40bbc7f44d69d1d940173fd41e6/artifacts/metrics/metrics.json` | JSON | 169 | 175 |
| `mlruns/0/b68daee456c84975ba982f7a2652160d/artifacts/confusion_matrix.png` | PNG matrix | 18,853 | 18,853 |
| `mlruns/0/b68daee456c84975ba982f7a2652160d/artifacts/metrics/metrics.json` | JSON | 169 | 175 |
| `mlruns/0/models/m-4fd05497c5be46b6a433553a0404e43e/artifacts/MLmodel` | MLflow metadata (YAML) | 699 | 721 |
| `mlruns/0/models/m-4fd05497c5be46b6a433553a0404e43e/artifacts/conda.yaml` | YAML | 247 | 262 |
| `mlruns/0/models/m-4fd05497c5be46b6a433553a0404e43e/artifacts/model.pkl` | Cloudpickle per metadata | 139,452 | 139,452 |
| `mlruns/0/models/m-4fd05497c5be46b6a433553a0404e43e/artifacts/python_env.yaml` | YAML | 113 | 120 |
| `mlruns/0/models/m-4fd05497c5be46b6a433553a0404e43e/artifacts/requirements.txt` | Dependency pins | 123 | 130 |
| `mlruns/0/models/m-7d206f284ed3412194c8f08018cc46f3/artifacts/MLmodel` | MLflow metadata (YAML) | 658 | 679 |
| `mlruns/0/models/m-7d206f284ed3412194c8f08018cc46f3/artifacts/conda.yaml` | YAML | 247 | 262 |
| `mlruns/0/models/m-7d206f284ed3412194c8f08018cc46f3/artifacts/model.pkl` | Cloudpickle per metadata | 139,150 | 139,150 |
| `mlruns/0/models/m-7d206f284ed3412194c8f08018cc46f3/artifacts/python_env.yaml` | YAML | 113 | 120 |
| `mlruns/0/models/m-7d206f284ed3412194c8f08018cc46f3/artifacts/requirements.txt` | Dependency pins | 123 | 130 |
| `mlruns/0/models/m-c78426e61da74821b2835d272bedee51/artifacts/MLmodel` | MLflow metadata (YAML) | 699 | 721 |
| `mlruns/0/models/m-c78426e61da74821b2835d272bedee51/artifacts/conda.yaml` | YAML | 247 | 262 |
| `mlruns/0/models/m-c78426e61da74821b2835d272bedee51/artifacts/model.pkl` | Cloudpickle per metadata | 139,452 | 139,452 |
| `mlruns/0/models/m-c78426e61da74821b2835d272bedee51/artifacts/python_env.yaml` | YAML | 113 | 120 |
| `mlruns/0/models/m-c78426e61da74821b2835d272bedee51/artifacts/requirements.txt` | Dependency pins | 123 | 130 |
| `mlruns/0/models/m-f4de538efbde43fcb441558483a2e709/artifacts/MLmodel` | MLflow metadata (YAML) | 699 | 721 |
| `mlruns/0/models/m-f4de538efbde43fcb441558483a2e709/artifacts/conda.yaml` | YAML | 247 | 262 |
| `mlruns/0/models/m-f4de538efbde43fcb441558483a2e709/artifacts/model.pkl` | Cloudpickle per metadata | 139,452 | 139,452 |
| `mlruns/0/models/m-f4de538efbde43fcb441558483a2e709/artifacts/python_env.yaml` | YAML | 113 | 120 |
| `mlruns/0/models/m-f4de538efbde43fcb441558483a2e709/artifacts/requirements.txt` | Dependency pins | 123 | 130 |

</details>
