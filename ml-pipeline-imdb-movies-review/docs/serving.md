# Flask serving contract

## Behavior before WP-09

| Request | Behavior in the engineering worktree |
| --- | --- |
| GET `/` | Returned the Movie Sentiment Analysis HTML form with no result. |
| POST `/predict` | Read the form field `text`. The same template rendered Positive for result 1 and Negative otherwise. |
| Invalid or failed prediction | Caught the exception, printed its details and usually returned the empty form with HTTP 200. |

There was no JSON prediction API or health endpoint. Import required a
DagsHub token and contacted MLflow for the latest Staging run, then the
unstaged run if Staging was empty. Registration did not guarantee that
either selection identified the intended release. The app unpickled a
downloaded classifier and vectorizer directly. A missing vectorizer
could select a historical local file with no proof of matching columns.
A load failure could leave the process running with incomplete state.

The route used its own preprocessing, converted sparse features to dense
arrays twice, and printed the raw review, normalized text and model output.
Startup downloads of NLTK data had already been removed in the engineering
worktree. The app still lacked a verified corpus readiness check. The
development entry point enabled debugging on all interfaces.

## Configuration and release controls

Start the WSGI application as `flask_app.app:app` with the repository root on
the Python import path. For local development only, `python -m flask_app.app`
uses loopback with debugging and reload disabled. Use Python 3.11.9 with
[the serving pins](../../flask_app/requirements.txt). Supply settings before
process startup. The factory accepts an isolated settings mapping for tests.
HTTP requests cannot select a directory, release, trust policy or model.

| Variable | Meaning |
| --- | --- |
| `IMDB_BUNDLE_DIR` | Required absolute local path to one protected [WP-06 bundle](model_bundle.md). |
| `IMDB_TRUSTED_MANIFEST_SHA256` | Required 64-character lowercase hex SHA-256 of the exact manifest bytes, obtained from an authenticated publisher record. |
| `IMDB_APPROVED_MANIFEST_SHA256` | Required for serving. The independent release authority must explicitly approve that same manifest digest. |
| `IMDB_SCHEMA_VERSION` | Defaults to `1`, the only supported schema. |
| `IMDB_PREPROCESSING_VERSION` | Defaults to `text-v2`, the only supported preprocessing version. |
| `NLTK_DATA` | Set to an absolute local directory containing `corpora` to restrict lookups. Otherwise the shared resource loader searches local NLTK paths. |

The four ordinary files are `manifest.json`, `evaluation.json`, `model.pkl`
and `vectorizer.pkl`. Protect their directory and parents against concurrent
writes. Never derive trust or approval from package contents, a local
checksum file or a release ID. Never copy the trust setting into the approval
setting. WP-06 checks equality of independently supplied values. It cannot
authenticate who provided them. Control access to both configuration sources.
Pickle can execute code, so publisher trust is essential.

**WP-08B remains a candidate without serving approval.** Its existing local
experiment summary is separate from these synthetic examples. The service
does not discover experiments, infer approvals or update release status.

## Worker lifecycle

1. Check the external configuration and call `get_model_release_metadata`.
   WP-06 verifies paths, the canonical manifest, release identity, runtime,
   feature and class contracts, all three checksums, evaluation binding and
   pickle framing without executing the serialized objects.
2. Require explicit approval and the expected versions. Verify the local
   English stopwords and WordNet members with `get_resources()`. No network
   provisioning occurs. A candidate stops before deserialization.
3. Call `load_verified_model_bundle` with both external values. It verifies
   a fresh snapshot, deserializes those same checked bytes, then checks
   estimator types, parameters, ordered vocabulary, feature dimensions,
   fitted trees, class order and sparse support. Require identical metadata
   across the two calls before making this pair available.
4. Retain the pair in memory for the worker lifetime. A failed load leaves
   the worker unready. There is no alternate stage, local model fallback or
   per-request reload. Replace or restart workers to change a release, revoke
   approval or recover after initialization or inference failure.

| Request | Success | Unavailable |
| --- | --- | --- |
| GET `/` | 200 HTML form | 200 HTML form |
| GET `/health/live` | 200 `{"status":"alive"}` | Same while the worker can answer HTTP |
| GET `/health/ready` | 200 `{"status":"ready"}` | 503 `{"status":"not_ready"}` |
| POST `/predict` | 200 JSON or HTML | 503 for a valid request without a ready pair |

Readiness describes the in-memory pair. It does not recheck files on disk.
Startup logs distinguish missing or unsafe bundles, missing or malformed
trust anchors, digest mismatches, invalid manifests, invalid artifact checksums,
corrupt serialization, unapproved or mismatched approval, unsupported schema,
runtime or preprocessing, incompatible classes or fitted pairs, and failed
NLTK verification. Unexpected startup exceptions give `initialization_failed`.
Clients receive only the readiness status.

## Prediction

Use a JSON object with one required string field `review`. The app accepts
`application/json` and JSON media types ending in `+json`. For the existing
HTML form, send the field `text` once in a URL-encoded or multipart body
without files. Successful form requests still render `index.html` with
`result` equal to the predicted integer label.

The body limit is 65,536 bytes including encoding overhead. The review limit
is 10,000 Unicode code points before normalization. Multipart input is
limited to four parts. Whitespace and reviews that normalize to no text are
rejected. Use the body for all review text. Never put it in a URL.

The shared `normalize_serving_review()` adapter produces the training
contract's `text-v2` input. Only the bundled fitted vectorizer transforms
it. Both classifier calls receive the checked single-row float64 CSR
matrix. A nonempty review outside the vocabulary follows the classifier's
native behavior on a zero vector. The label comes from `predict`. No
threshold is tuned or applied in Flask.

| JSON field | Meaning |
| --- | --- |
| `label` | Integer class from the classifier, 0 or 1. |
| `sentiment` | Manifest class name, `negative` or `positive`. |
| `confidence` | Probability of the predicted label. |
| `positive_probability` | Probability of the manifest's positive label. |

Both probabilities are numbers in [0, 1] selected by matching the verified
`classes_` order with `predict_proba`. These are model outputs without any
additional calibration.

### Examples from the temporary synthetic test bundle

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"review":"dull boring plot"}
```

```json
{"label":0,"sentiment":"negative","confidence":0.6341660400221742,"positive_probability":0.3658339599778257}
```

```http
POST /predict HTTP/1.1
Content-Type: application/json

{"review":"wonderful lively story"}
```

```json
{"label":1,"sentiment":"positive","confidence":0.6341660400221742,"positive_probability":0.6341660400221742}
```

For the form, `text=wonderful+lively+story` with
`application/x-www-form-urlencoded` returns HTML containing Positive.

### Errors and privacy

All prediction failures use a JSON error envelope. For example, sending
`{"review":" "}` yields HTTP 400 and `{"error":{"code":"empty_review"}}`.

| HTTP | Error codes |
| --- | --- |
| 400 | `invalid_json`, `invalid_body`, `missing_review`, `invalid_review_type`, `invalid_review`, `empty_review` |
| 413 | `request_too_large` |
| 415 | `unsupported_media_type` |
| 503 | `model_not_ready`, `resources_unavailable` |
| 500 | `inference_failed` |

Input validation precedes the readiness check. Invalid input leaves readiness
unchanged. A resource or inference failure disables further inference on
that worker. Every prediction response sets `Cache-Control: no-store` and a
server-generated `X-Request-ID`. Application logs use the identifier, status,
elapsed time, verified release ID and a fixed category. The application
stores no submitted text and excludes raw and normalized input, exception
details, request headers, paths and trust settings from prediction logs.
Keep body capture, debug tracebacks and query-string logging disabled in
any future server, proxy or monitoring configuration.

## Local verification and deployment prerequisites

From the repository root, use the retained environment with the verified
corpora and run `python -B -m unittest -v tests.test_flask_app`. The test
suite creates and removes isolated synthetic bundles. The genuine rejection
test uses only the ignored WP-08B run's verification record and checks that
neither the object loader nor the deserializer runs. It skips if the entire
local run is absent. A skip does not verify the genuine candidate.

A future deployment needs independent release approval, authenticated pin
delivery, a protected read-only bundle, verified local corpora, worker restart
and revocation procedures, production server review and readiness-based routing.
The [local container guide](deployment.md) covers the pinned Linux build,
Waitress lifecycle, required environment, synthetic checks and measurements.
Container startup requires explicit port, schema, preprocessing and corpus
settings. See the guide before using the image. CI and deployment automation
require separate review before any release.

## Review interface and browser verification

The homepage enhances the existing form with local CSS, JavaScript and two
SVGs. The enhanced form posts JSON to `/predict`. It uses the returned label,
sentiment, predicted class probability and positive probability. Editing the
review clears the visible result. Ctrl+Enter or Command+Enter submits. The
example button only fills the input. Without JavaScript, the original HTML
form still submits `text` and renders the predicted class. Its response
does not include probabilities.

Run from the repository root with the approved local `NLTK_DATA` setting.
The frontend tests use a temporary synthetic bundle and a loopback server.
For the browser check, use a locally installed Chrome or Chromium and Node
22+ with the built-in WebSocket API. No npm install is needed.

```powershell
$env:FRONTEND_CHROME = "$env:ProgramFiles\Google\Chrome\Application\chrome.exe"
.\venv\Scripts\python.exe -B -s -m unittest -v tests.test_frontend
```

The browser check skips when Node or the browser is absent. Optionally set
`FRONTEND_PREVIEWS` to an existing private directory to capture synthetic
screenshots. The browser runs in a disposable profile. Real positive and
negative responses come from the synthetic Flask fixture. Browser-only
error simulations exercise recovery without changing the server.

Use a fresh local image tag when following the [container guide](deployment.md).
The earlier 13-file build predates the four assets. The current Docker
inventory verifies 17 application files and the HTTP probe checks all four
static URLs. For the local WP-10.1 build, set `WP10_IMAGE` to
`imdb-serving:wp10-1-9a582aa7`.
