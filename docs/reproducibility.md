# Reproducibility guide

[Overview](../README.md) · [Training diagram](architecture/training.md) · [Evaluation evidence](model-evaluation.md)

Choose the scope before running a command. The synthetic path runs from this branch with public dependencies.

| Goal | Inputs beyond the checkout | Expected outcome |
| --- | --- | --- |
| Software verification | Pinned wheels, English corpora, browser and local Docker engine for the full suite | 155 hosted checks across four groups |
| Real-data experiment | Authorized CSV, frozen evidence, matching code, configuration and environment | A controlled offline experiment requiring a separate reviewed run |
| Model-backed inference | Verified runtime, trusted bundle and independent approval | A ready worker only after successful verification |

## 1. Synthetic verification on Linux x86-64

Use Bash, Git and CPython 3.11.9. Start in a fresh clone. The commands below create a new virtual environment in the ignored `venv/` directory. Keep any existing environment and experiment workspace separate.

```bash
git clone --branch engineering/preprocessing-v2 --single-branch https://github.com/ThE-GuY-sHuBhAm/dvc_ml_pipeline.git
cd dvc_ml_pipeline
python3.11 -c 'import sys; sys.exit(sys.version_info[:3] != (3, 11, 9))'
python3.11 -m venv venv
source venv/bin/activate
```

Stop on any failed command. Run the remaining Bash blocks in the same shell from the repository root. The [Linux lock](../flask_app/requirements-linux.lock) specifies 24 binary wheels with SHA-256 hashes. It includes the application dependencies plus defusedxml and Waitress. The broader [project requirements](../requirements.txt) and [project lock](../requirements.lock.txt) are separate from this serving and verification environment.

```bash
inputs="$PWD/venv/wp10-inputs"
mkdir "$inputs" "$inputs/wheels" "$inputs/corpora"
python -I -m pip --isolated download --no-deps --only-binary=:all: \
  --require-hashes -r flask_app/requirements-linux.lock -d "$inputs/wheels"
python -I -m pip --isolated install --no-index --only-binary=:all: \
  --require-hashes --find-links="$inputs/wheels" -r flask_app/requirements-linux.lock
python -I -m pip check
python -B -m tests.ci_verification policy
```

### Provision the two English corpora

Download only during setup or supply trusted copies of the same archives. For existing copies, place them under the fresh `corpora/` directory and skip the download loop. The [resource loader](../review_text/resources.py) also verifies the required member bytes. It never downloads data during inference.

```bash
for corpus in stopwords wordnet; do
  curl --fail --silent --show-error --retry 3 --proto '=https' \
    -o "$inputs/corpora/$corpus.zip" \
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/$corpus.zip"
done
(
  cd "$inputs/corpora" && sha256sum --strict --check - <<'CORPORA'
48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b  stopwords.zip
cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59  wordnet.zip
CORPORA
)
```

Continue only if **both archives pass**. Set the absolute parent of `corpora/` before starting Python. Restart the process when changing resources.

```bash
export NLTK_DATA="$inputs"
python -B -c 'from review_text.resources import get_resources; get_resources()'
python -B -m tests.ci_verification regression
```

### Browser and container checks

Use Node.js 22+ with the built-in WebSocket client and a local Chrome or Chromium installation. The tests start a loopback Flask application with temporary synthetic inputs.

```bash
export FRONTEND_CHROME="$(command -v google-chrome || command -v chromium)"
node -e 'if (typeof WebSocket !== "function") process.exit(1)'
python -B -m tests.ci_verification frontend
```

For Docker, use the local default Linux engine with Buildx and BuildKit. The [Dockerfile](../Dockerfile) uses only the two archives and the verified wheels from the named input context. The pinned base image must already be cached or publicly retrievable. The build steps run without network access. Use an unused local tag.

```bash
epoch="$(git show -s --format=%ct HEAD)"
docker buildx build --platform linux/amd64 --network none --provenance=false \
  --build-arg "SOURCE_DATE_EPOCH=$epoch" --build-context "wp10inputs=$inputs" \
  --output type=docker,rewrite-timestamp=true -t imdb-serving:ci .
WP10_CONTEXT=default WP10_IMAGE=imdb-serving:ci python -B -m tests.ci_verification container
```

The [test selector](../tests/ci_verification.py) fails on skipped checks. The [recorded run](https://github.com/ThE-GuY-sHuBhAm/dvc_ml_pipeline/actions/runs/53179847234) had 14 policy, 124 regression, 9 frontend and 8 container checks. Two local rejection tests need the genuine candidate and are excluded. Avoid unrestricted discovery because [the legacy registry test](../tests/test_model.py) requests external artifacts. See [CI controls](../ml-pipeline-imdb-movies-review/docs/ci.md) and the [Windows Docker instructions](../ml-pipeline-imdb-movies-review/docs/deployment.md).

## Dataset identity and recovery

Git contains [the active pointer](../ml-pipeline-imdb-movies-review/data/imdb_dataset.csv.dvc) and [a historical pointer](../ml-pipeline-imdb-movies-review/data/IMDB%20Dataset.csv.dvc). Both identify the same expected bytes. The [pipeline](../pipeline_contract.py) reads only `ml-pipeline-imdb-movies-review/data/imdb_dataset.csv`. The CSV is not distributed here. Arrange authorized local access before real-data execution. The pointer fixes byte identity. The upstream download source and redistribution terms are not established by this repository.

| WP-08A observation | Bytes | MD5 |
| --- | ---: | --- |
| Available local `IMDB Dataset.csv` with LF | 66,212,309 | `308443a50e5c993e7b8a1cdb95750026` |
| Separate recovered copy with CRLF | 66,262,310 | `325be553cb5850b6e67a01e716c3b3e8` |

The recovery audit found 50,001 LF bytes, no carriage returns and no byte-order mark. It replaced each LF with CRLF in a separate copy, preserving every other byte. The 50,001-byte increase accounts for the entire difference. The copy matched the DVC size and MD5, and the audit recorded the following SHA-256.

```text
6f1314f123ac922d7d0f2bd5bd17f1734e167d90b2256c34963228bc63f6a4cb
```

This procedure was specific to the inspected file. Avoid normalizing arbitrary source files or overwriting the original. A DVC checksum helps identify bytes. It cannot establish origin or redistribution rights. The [historical TMDB CSV](historical-artifacts.md) is unrelated to this source.

If an authorized copy is available at the active path, verify its identity without invoking a stage or printing any review.

```python
from hashlib import sha256
from pathlib import Path

source = Path("ml-pipeline-imdb-movies-review/data/imdb_dataset.csv")
expected = "6f1314f123ac922d7d0f2bd5bd17f1734e167d90b2256c34963228bc63f6a4cb"
if source.stat().st_size != 66_262_310 or sha256(source.read_bytes()).hexdigest() != expected:
    raise SystemExit("Unexpected dataset identity")
```

## 2. Full-data experiment prerequisites

The [five local stages](../dvc.yaml) use the parameters in [params.yaml](../params.yaml). They implement source-group CV. The historical [DVC lock](../dvc.lock) describes a different graph. A generic DVC reproduction could run training and holdout scoring and would not recreate the normalization-aware experiment.

The recorded Windows experiment used Python 3.11.9, pandas 2.3.3, NumPy 2.4.1, SciPy 1.17.0, scikit-learn 1.8.0 and NLTK 3.10.4. The recorded run followed these steps.

1. Verify the source and freeze whole-group outer partitions, IDs, row order and file digests.
2. Audit text-v2 overlaps across partitions and within the initial folds. Use [the assignment audit](../audit_connected_cv.py) to compute connected components from training rows only.
3. Validate the frozen component mapping, fold membership, preprocessing identity and evidence hashes in [effective training](../effective_training.py). Complete all five folds before fitting the final pair.
4. Evaluate the previously untouched holdout once. Record fit, evaluation and candidate evidence outside Git.

The [experiment entry point](../run_effective_experiment.py) enforces a specific preflight, original Git state, Windows environment and unused output location. Its existing run is complete. A clean clone lacks the private inputs and cannot simply repeat that run. Preserve the evidence and design a separate reviewed run with fresh paths and independent evaluation data for future comparisons.

## 3. Serving

For the editor alone, run `python -B -m flask_app.app` and open `http://127.0.0.1:5000/`. The development listener uses loopback. The unconfigured app returns 503 on readiness.

Model-backed serving requires all [runtime inputs and approvals](model-lifecycle.md#configuration-and-failure-behavior) from authorized sources. Only after provisioning those inputs, start Waitress from the repository root with `python -B -m flask_app.wsgi`. It listens on all interfaces at `PORT`. Restrict network exposure and check `/health/ready` before routing traffic. The Docker image uses this same entry point. There is no approved IMDb bundle in this checkout.
