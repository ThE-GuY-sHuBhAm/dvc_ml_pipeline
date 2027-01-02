# Model lifecycle and trust

[Overview](../README.md) · [Decision diagram](architecture/release-and-inference.md) · [Serving contract](../ml-pipeline-imdb-movies-review/docs/serving.md)

**Current state** · The real-data experiment produced an unapproved candidate. A passing CI job, high F1 or a matching file checksum cannot grant permission to serve it.

## Three decisions

| Decision | Evidence | What it establishes |
| --- | --- | --- |
| Is this the expected package? | An authenticated publisher supplies a SHA-256 digest of the complete canonical manifest outside the directory. | The exact manifest bytes are trusted for verification. |
| Is this release authorized? | An independent release authority supplies its approval digest for that same manifest. | Matching digests establish approved metadata in the serving path. |
| Can this worker serve it? | File, runtime, NLP and fitted-object checks succeed. | The worker activates one verified classifier and vectorizer together. |

The service can compare the two supplied values. It cannot establish who made the decisions. Deployments must enforce separation of duties and protect both inputs. Copying a locally computed digest into both settings defeats that control.

## From training evidence to a bundle

The [DVC evaluation stage](../ml-pipeline-imdb-movies-review/src/models/model_evaluation.py) writes metrics, a confusion matrix and `candidate.json`. That file identifies evaluated local outputs. The [experiment runner](../run_effective_experiment.py) uses a separate [bundle creator](../model_contract.py) to package the evaluated pair. It keeps additional training receipts and fold evidence outside the bundle.

Schema 1 permits exactly four files.

| File | Purpose |
| --- | --- |
| `manifest.json` | Canonical JSON binding the release ID, provenance, runtime, parameters, label mapping, metrics and three file hashes |
| `model.pkl` | Fitted scikit-learn gradient boosting classifier |
| `vectorizer.pkl` | Fitted TF-IDF vocabulary and IDF weights paired with that classifier |
| `evaluation.json` | Evaluation bound to the fitted pair and test row order |

The [schema](../model_manifest.py) derives `release_id` from canonical manifest content **excluding** the ID field. The external trust and approval digests cover the **complete** manifest, including that field. An attacker able to replace the bundle could also recompute its internal IDs. Only an independently authenticated reference can distinguish the intended bytes.

## Worker startup

1. [Flask](../flask_app/app.py) initializes the worker once. The [serving loader](../flask_app/serving.py) expects an absolute local directory and validates the supplied digest formats. A supplied approval that disagrees with the trusted digest fails immediately.
2. The metadata check rejects unexpected members, unsafe paths, links, excessive sizes, changed files and noncanonical JSON. It verifies the manifest, schema, runtime versions, file digests, report binding and pickle framing without loading Python objects.
3. A trusted package without approval remains a candidate. Flask refuses it **before either pickle is deserialized**. The offline verification API can inspect and load trusted candidates for controlled comparison. Do not expose that API to requests.
4. For approved metadata, verify the configured schema, preprocessing version and local English resources. The loader rechecks a fresh byte snapshot and deserializes only the authenticated bytes.
5. Check object types, fitted parameters, classifier classes, tree dimensions, vocabulary ordering and feature width. The returned metadata must still match the startup check. Only then can the worker accept inference.

Pickle can execute code. Checksums and framing checks do not sandbox it. Supply artifacts only from a publisher trusted to produce executable content. Historical MLflow pickles are outside this contract.

## Configuration and failure behavior

| Setting | Expected source |
| --- | --- |
| `IMDB_BUNDLE_DIR` | Absolute path to one independently reviewed, read-only directory |
| `IMDB_TRUSTED_MANIFEST_SHA256` | Authenticated publisher record |
| `IMDB_APPROVED_MANIFEST_SHA256` | Independent authorization record for the identical manifest |
| `IMDB_SCHEMA_VERSION`, `IMDB_PREPROCESSING_VERSION` | Runtime contract values `1` and `text-v2` |
| `NLTK_DATA` | Absolute parent of the verified `corpora` directory |
| `PORT` | Waitress listener port, 1024–65535 |

The [Waitress entry point](../flask_app/wsgi.py) exits before listening if the port is missing or invalid or if a version setting or corpus location is absent. Once Flask starts, a rejected bundle leaves liveness at 200 and readiness at 503. Valid prediction requests return 503. Invalid requests still receive input errors first.

A ready worker transforms one normalized review, validates the sparse matrix and returns class probabilities in the verified class order. A resource failure returns 503. An unexpected inference failure returns 500. Both disable subsequent predictions. Correct the problem and restart the worker. There is no automatic fallback, hot reload or registry lookup.

For a change or revocation, remove the worker from traffic and replace it with one initialized from independently verified inputs. The [deployment guide](../ml-pipeline-imdb-movies-review/docs/deployment.md) covers operational prerequisites. The [bundle specification](../ml-pipeline-imdb-movies-review/docs/model_bundle.md) covers the lower-level validation API.
