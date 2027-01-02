# IMDb Movie Review Sentiment Analysis — An Integrity-Aware MLOps Pipeline

This pipeline classifies IMDb reviews as positive or negative, keeps related reviews together during validation and checks independent model approval before inference.

[![Hosted verification at aaeeb775 — 155 passed](https://img.shields.io/badge/CI_at_aaeeb775-155_passed-18794e)](https://github.com/ThE-GuY-sHuBhAm/dvc_ml_pipeline/actions/runs/53179847234)
[![Python 3.11.9](https://img.shields.io/badge/Python-3.11.9-285887)](docs/reproducibility.md)
[![Model status — experimental candidate](https://img.shields.io/badge/Model-experimental_candidate-925b12)](docs/model-lifecycle.md)

[Architecture](docs/architecture/README.md) · [Evaluation](docs/model-evaluation.md) · [Model lifecycle](docs/model-lifecycle.md) · [Run locally](docs/reproducibility.md)

![The Flask editor showing a positive prediction for its built-in example, scored by a synthetic model](docs/screenshots/desktop-positive.png)

*The local Flask app scores a built-in example using the [synthetic frontend fixture](tests/test_frontend.py). [See the mobile views](#mobile-review-editor).*

## Why the split matters

Two different reviews can become the same text after preprocessing. In this experiment, **four normalized strings crossed validation boundaries** when folds used source groups alone. The revised experiment kept connected reviews together, fitted a new vocabulary inside each fold and reserved 10,000 reviews for one final evaluation.

At inference time, the classifier must receive features from the exact vectorizer used during evaluation. The service checks that pairing in a four-file bundle and verifies external trust and approval records before loading either object.

> **Release status** · The IMDb bundle is an experimental, unapproved candidate. No approved real-data model is available for public demonstration. The interface and synthetic checks work without distributing the dataset or candidate.

## Results at a glance

| Metric | Five-fold mean | One-time holdout |
| --- | ---: | ---: |
| Accuracy | 81.3325% | **81.79%** |
| Precision | 78.6914% | 78.8005% |
| Recall | 85.94% | 86.98% |
| F1 | 82.1555% | 82.6885% |
| ROC-AUC | 90.0363% | 90.4228% |

Precision, recall and F1 use the positive class. The model correctly identified **86.98% of positive reviews** and **76.60% of negative reviews** despite equal class counts. It mislabeled 1,170 negative reviews as positive and 651 positive reviews as negative.

These are offline WP-08B measurements. The holdout was evaluated once and was never used for further model selection. [See the confusion matrix, fold scores and limitations](docs/model-evaluation.md).

## Architecture

```mermaid
---
config:
  flowchart:
    nodeSpacing: 24
    rankSpacing: 32
    padding: 9
---
flowchart TB
    Data["IMDb CSV and DVC pointer"] --> Split["Group reviews and apply text-v2"]
    Split --> Fit["Fold-local CV and final fit"]
    Fit --> Score["Evaluate holdout and package candidate"]
    Score --> Gate{"Verified and approved?"}
    Trust["External trust and approval"] --> Gate
    Gate -->|Yes| Serve["Waitress and Flask inference"]
    Gate -->|No| Block["Readiness 503"]
    classDef guard fill:#fff4d5,stroke:#a26910,color:#482f08
    classDef ready fill:#dcfce7,stroke:#218455,color:#12442e
    class Gate,Trust guard
    class Serve ready
```

*The experimental path ends at a candidate. Serving requires a separate decision about the exact manifest.*

| Explore the design | Question answered |
| --- | --- |
| [System architecture](docs/architecture/system.md) | Where do data, CI and release authority meet? |
| [Training pipeline](docs/architecture/training.md) | Why does model fitting precede sparse feature export? |
| [Release and inference](docs/architecture/release-and-inference.md) | Which checks happen before deserialization? |

### Engineering choices

| Component | Technology | Responsibility |
| --- | --- | --- |
| Data and lineage | DVC, pandas, YAML | Validate input identity, preserve duplicate groups and record row order. |
| Language processing | Python 3.11.9, NLTK | Share one versioned transform and verify offline English resources. |
| Learning | scikit-learn, SciPy | Fit TF-IDF and gradient boosting per fold, then validate sparse matrices. |
| Serving | Flask, Waitress, HTML, CSS, JavaScript | Load a verified release once per worker and expose readiness separately from liveness. |
| Packaging and verification | Docker BuildKit, GitHub Actions | Build a restricted runtime and exercise synthetic success and refusal paths. |

## From reviews to a fitted model

**Dataset.** The source contains 50,000 IMDb reviews, equally divided between negative and positive labels. Git tracks the [DVC pointer](ml-pipeline-imdb-movies-review/data/imdb_dataset.csv.dvc). You must provide the CSV locally for real-data execution. The recovery audit preserved the original LF file and restored CRLF endings in a separate copy. Its byte count and MD5 matched DVC. [Dataset identity and recovery](docs/reproducibility.md#dataset-identity-and-recovery)

**Outer split.** [Source validation](dataset_integrity.py) checks row count, review text and labels. Each row keeps its own ID. A conservative fingerprint groups reviews after normalizing case, whitespace, markup breaks and apostrophes. The split keeps whole groups together, retaining 40,000 training rows and 10,000 holdout rows.

**Shared preprocessing.** [Text-v2](review_text/normalization.py) extracts visible text, removes URLs, separates embedded digits, expands negative contractions, filters stopwords and lemmatizes nouns. It preserves `cannot` and contrast words such as `only` and `but`. Both [adapters](review_text/adapters.py) call this function. Preprocessing never assigns sentiment.

```mermaid
flowchart LR
    A["Film2go"] --> T["film go"]
    B["Film go"] --> T
    T --> C["One validation group"]
```

*Illustrative strings show how two source groups can share a normalized input. The grouping algorithm follows transitive connections too.*

**Cross-validation.** The [five-stage DVC graph](dvc.yaml) uses source groups. The [reported experiment](effective_training.py) additionally validates [connected groups](connected_cv.py) before five stratified folds. Each fold learns TF-IDF vocabulary and inverse document frequencies from its training rows alone. Only after all folds succeed does a fresh pair fit all 40,000 training rows.

**Evidence.** The model uses up to 10,000 word unigrams and bigrams and 100 gradient boosting stages. The local pipeline exports [CSR features](sparse_features.py) with separate labels and records row, vocabulary and file identities. The DVC graph ends at evaluation evidence. Its `candidate.json` is distinct from a serving bundle.

## Try it locally

From the root of a fresh `engineering/preprocessing-v2` checkout, use Bash on Linux x86-64 with Git and Python **3.11.9**. These workflow policy tests need no dataset, NLP corpora or model. Stop if any command fails.

```bash
python3.11 -c 'import sys; sys.exit(sys.version_info[:3] != (3, 11, 9))'
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r flask_app/requirements-linux.lock
python -m pip check
python -B -m tests.ci_verification policy
```

To explore the editor and failure behavior with no model configured, start the loopback development server.

```bash
python -B -m flask_app.app
```

Open `http://127.0.0.1:5000/`. With no approved bundle, liveness returns 200, readiness returns 503 and valid prediction requests return `model_not_ready`. The [reproducibility guide](docs/reproducibility.md) covers the remaining synthetic tests, verified corpora, the full-data experiment prerequisites and the Waitress entry point.

## Inference and the review editor

[Flask](flask_app/app.py) accepts JSON with a `review` string or an HTML form with one `text` field. The [editor](flask_app/templates/index.html) counts up to 10,000 Unicode code points. The application limits the request body to 64 KiB.

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Responsive review editor with keyboard submission and a native form fallback. |
| `GET /health/live` | Reports whether the process can answer requests. |
| `GET /health/ready` | Returns 200 with an active verified model, otherwise 503. |
| `POST /predict` | Returns JSON for JSON requests or an HTML class result for form submissions. |

```bash
curl -i http://127.0.0.1:5000/health/ready
curl -i -H 'Content-Type: application/json' \
  -d '{"review":"dull boring plot"}' http://127.0.0.1:5000/predict
```

An example from the [temporary synthetic fixture](ml-pipeline-imdb-movies-review/docs/serving.md) shows the success response shape.

```json
{
  "label": 0,
  "sentiment": "negative",
  "confidence": 0.6341660400221742,
  "positive_probability": 0.3658339599778257
}
```

`confidence` is the predicted class probability. `positive_probability` always refers to class 1. With no approved model, the valid request above returns HTTP 503 and `{"error":{"code":"model_not_ready"}}`.

The [client](flask_app/static/analyzer.js) disables repeat submission while it shows “Analyzing…”. On success, it displays the class, a confidence meter and both probabilities as percentages. Editing clears the previous result. Validation, size and service errors leave the review available for correction or retry.

The [styles](flask_app/static/analyzer.css) stack the panels on narrow screens and respect reduced motion. Labels, live status, alerts and Ctrl/Command+Enter support keyboard and assistive technology users.

### Mobile review editor

These views show the editor in a 390-pixel-wide viewport. In the middle example, the synthetic model assigns **63.42%** to negative sentiment and **36.58%** to positive sentiment. With no model configured, Flask returns HTTP 503 and the review stays editable.

| Ready for input | Negative prediction | Model unavailable |
| :---: | :---: | :---: |
| [![Empty editor with a character counter and a button to try an example](docs/screenshots/mobile-editor.png)](docs/screenshots/mobile-editor.png) | [![Negative result with separate probabilities for the predicted class and the positive class](docs/screenshots/mobile-negative.png)](docs/screenshots/mobile-negative.png) | [![Model unavailable message with the example review still in the editor](docs/screenshots/mobile-unavailable.png)](docs/screenshots/mobile-unavailable.png) |

## Release controls and runtime

The [bundle contract](model_contract.py) binds `manifest.json`, `model.pkl`, `vectorizer.pkl` and `evaluation.json`. The [serving loader](flask_app/serving.py) requires an external trusted manifest SHA-256 and separate approval of the same bytes. A self-computed release ID conveys no approval. [Verification and rejection rules](docs/model-lifecycle.md)

The [Dockerfile](Dockerfile) pins the base image by digest and installs hash-locked wheels offline. An [allowlist](.dockerignore) restricts the source context. The image runs Waitress as UID/GID `10001:10001` with a readiness probe. Supply the bundle read-only and trust settings at runtime. [Container build and health checks](ml-pipeline-imdb-movies-review/docs/deployment.md)

## Verification-only CI

[GitHub Actions run 53179847234](https://github.com/ThE-GuY-sHuBhAm/dvc_ml_pipeline/actions/runs/53179847234) passed **155 checks** at commit `aaeeb775b8fb8c5ad120f5d884c295f7feb1d5f7`.

| Policy | Synthetic regression and Flask | Browser and frontend | Container | Skipped |
| ---: | ---: | ---: | ---: | ---: |
| 14 | 124 | 9 | 8 | 0 |

The [workflow](.github/workflows/ci.yaml) verifies pushes and pull requests targeting `master` or `engineering/preprocessing-v2`. Manual runs use the same read-only permissions, pinned actions and 30-minute timeout. It builds locally and checks container contents, startup, health and synthetic candidate rejection. It never pulls IMDb data from AWS, trains a real model, promotes a candidate, publishes an image or deploys. The two checks requiring the genuine local candidate stay outside hosted CI.

## Repository guide

| Path | Start here for |
| --- | --- |
| [review_text/](review_text/) | Versioned preprocessing and offline resource checks |
| [Pipeline stages](ml-pipeline-imdb-movies-review/src/) · [parameters](params.yaml) | Stage commands, configuration and output contracts |
| [Training workflow](training_workflow.py) · [effective training](effective_training.py) | Source-group CV and normalization-aware CV |
| [Manifest schema](model_manifest.py) · [Flask application](flask_app/) | Bundle compatibility, API and frontend |
| [Tests](tests/) · [architecture](docs/architecture/README.md) | Regression suites and editable diagrams |

## Limitations and next steps

- Recall differs by 10.38 percentage points. Investigate negative-class errors using training-only validation and reserve fresh data for future comparisons.
- Group checks cover exact canonical and normalized matches. Paraphrases and distribution shift remain possible. The displayed probabilities have no demonstrated calibration guarantee.
- The connected-group experiment requires local evidence beyond the default DVC graph. A future stage could make those checks a prerequisite of the standard training path.
- Independent approval, secure credential delivery and rollout controls remain operator responsibilities. [Historical artifacts](docs/historical-artifacts.md) require a separate retention and redistribution review.

## License and attribution

The [project metadata](ml-pipeline-imdb-movies-review/setup.py) credits Shubham. The [original scaffold](ml-pipeline-imdb-movies-review/README.md) credits Cookiecutter Data Science. The [license file](ml-pipeline-imdb-movies-review/LICENSE) contains no license terms. No project-wide reuse grant is documented. Check the rights for the dataset and third-party resources separately.
