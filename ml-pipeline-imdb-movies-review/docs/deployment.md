# Local serving image and deployment prerequisites

WP-10 covers **local Linux amd64 verification only**. The WP-08B IMDb
experiment remains unapproved. Never supply an approval for it or use its
verification record as a release authorization. All positive serving
checks below use a temporary WP-06 synthetic fixture.

## Build inputs

The [Dockerfile](../../Dockerfile) pins the Python 3.11.9 slim Bookworm
image by digest. The previous floating Python tag could break WP-06 runtime
matching. The old image flattened the Flask package, omitted shared modules,
copied a historical vectorizer, fetched resources over the network, ran as
root, hardcoded the port and used an uninstalled Gunicorn with the wrong
module path. It had no readiness probe or context allowlist.

The [allowlist](../../.dockerignore) admits explicit serving files. BuildKit
mounts a separate, restricted local context named `wp10inputs`. Its only
contents are 24 pinned binary wheels in `wheels/` and two verified English
corpus archives in `corpora/`. Never point it at a full environment, home
directory or corpus collection. The [Linux lock](../../flask_app/requirements-linux.lock)
contains the 22 WP-09 pins plus the project's `defusedxml==0.7.1` (required by
NLTK) and `waitress==3.0.2`. Pip verifies every wheel hash and checks installed
dependencies offline. No wheel cache enters the final filesystem.

Use the repository root. The engineering workspace already has verified
inputs under ignored `venv/wp10-inputs`. For a fresh local context only, use
the following PowerShell commands with a build-host Python that has pip.
They download binary wheels to a new directory without installing them.
Supply an absolute `NLTK_DATA` containing the two approved ZIPs. Do not
download corpora at startup.

```powershell
$ErrorActionPreference = 'Stop'
$inputs = './venv/wp10-inputs'
if (Test-Path -LiteralPath $inputs) { throw 'Use a fresh input directory' }
New-Item -ItemType Directory -Path "$inputs/wheels","$inputs/corpora" | Out-Null
python -m pip download --only-binary=:all: --require-hashes --no-deps `
  --implementation cp --python-version 3.11.9 --abi cp311 `
  --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 `
  -r flask_app/requirements-linux.lock -d "$inputs/wheels"
if ($LASTEXITCODE) { throw 'Wheel preparation failed' }
$expected = @{
  'stopwords.zip' = '48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b'
  'wordnet.zip' = 'cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
}
foreach ($name in $expected.Keys) {
  $source = Join-Path $env:NLTK_DATA "corpora/$name"
  if ((Get-FileHash -Algorithm SHA256 -LiteralPath $source).Hash -ne $expected[$name]) {
    throw 'Corpus integrity check failed'
  }
  Copy-Item -LiteralPath $source -Destination "$inputs/corpora/$name"
}
```

## Reproducible local build

Use a local Docker Desktop Linux context with BuildKit. Base image retrieval
may require network access if the pinned image is absent. All Dockerfile
RUN steps have networking disabled. The non-root build check imports
Waitress and shared modules and verifies the approved corpus members.
The container does not need any package or data download at startup.

```powershell
$epoch = git show -s --format=%ct HEAD
$image = 'imdb-serving:wp10-96dc3ad2'
docker --context desktop-linux buildx build --no-cache --platform linux/amd64 `
  --network none --provenance=false --build-arg "SOURCE_DATE_EPOCH=$epoch" `
  --build-context wp10inputs=./venv/wp10-inputs `
  --output type=docker,rewrite-timestamp=true -t $image .
if ($LASTEXITCODE) { throw 'Local build failed' }
docker --context desktop-linux image inspect $image --format '{{.Id}} {{.Size}}'
```

Use the same source bytes, line endings, dependency lock, BuildKit version,
inputs and epoch for comparison. The epoch identifies a timestamp. Preserve the
full uncommitted source tree separately. Timestamp rewriting normalizes exported layers.
Local builds disable provenance attachments for digest comparison. A future
release needs a reviewed source snapshot and separately authenticated build
provenance.

## Verification with temporary fixtures

Run from the same tree with Git, the retained Python environment and verified
`NLTK_DATA`. Use only the image just built from reviewed code. The test
harness creates synthetic data using the existing WP-06 fixture and removes
its test containers and temporary bundles. No host ports are published.
The client runs inside each isolated container over loopback. Only the
rejection test mounts the genuine candidate, read-only and without approval.
It installs test guards that exit immediately if the WP-06 object loader
or pickle deserializer runs.

```powershell
$env:WP10_CONTEXT = 'desktop-linux'
$env:WP10_IMAGE = $image
.\venv\Scripts\python.exe -B -s -m unittest -v tests.test_container
```

Without `WP10_IMAGE`, Docker tests skip. A clean checkout without the
ignored WP-08B run skips its genuine rejection test. Neither skip constitutes
full local acceptance. See [the serving contract](serving.md) for the JSON
and HTML API, response examples and WP-09 tests.

## Configuration and local run

Pass all settings before process start. Neither the Dockerfile nor the image
provides model configuration. The normal container entry point requires the
following environment.

| Setting | Value or source |
| --- | --- |
| `PORT` | Unprivileged TCP port from 1024 to 65535. Tested with 8123. |
| `NLTK_DATA` | `/opt/nltk_data` for the packaged verified corpora. |
| `IMDB_SCHEMA_VERSION` | `1` |
| `IMDB_PREPROCESSING_VERSION` | `text-v2` |
| `IMDB_BUNDLE_DIR` | Absolute container path to one read-only WP-06 release, e.g. `/bundle`. |
| `IMDB_TRUSTED_MANIFEST_SHA256` | Publisher-authenticated manifest digest from outside the bundle. |
| `IMDB_APPROVED_MANIFEST_SHA256` | Independent approval of the exact same manifest by the release authority. |

For a manual **failure check**, use a separate temporary synthetic directory
with the four WP-06 files. The two deliberately mismatched fake values below
exercise rejection. The automated suite above exercises the ready path.
Never substitute the IMDb candidate. The example passes only names on the
Docker command line and does not publish a port.

```powershell
$bundle = (Resolve-Path -LiteralPath './venv/synthetic-example').Path
$env:IMDB_TRUSTED_MANIFEST_SHA256 = '0' * 64
$env:IMDB_APPROVED_MANIFEST_SHA256 = '1' * 64
docker --context desktop-linux run --detach --name imdb-local-check --pull=never `
  --network none --read-only --cap-drop ALL --security-opt=no-new-privileges `
  --pids-limit 128 --memory 1536m --tmpfs /tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777 `
  --mount "type=bind,source=$bundle,target=/bundle,readonly" `
  --env PORT=8123 --env NLTK_DATA=/opt/nltk_data --env IMDB_BUNDLE_DIR=/bundle `
  --env IMDB_SCHEMA_VERSION=1 --env IMDB_PREPROCESSING_VERSION=text-v2 `
  --env IMDB_TRUSTED_MANIFEST_SHA256 --env IMDB_APPROVED_MANIFEST_SHA256 $image
docker --context desktop-linux inspect imdb-local-check --format '{{.State.Health.Status}}'
docker --context desktop-linux stop --time 15 imdb-local-check
docker --context desktop-linux rm imdb-local-check
```

Wait for the Docker health status to settle before stopping the container.
Use a disposable shell for this failure example. The container's root
filesystem and model mount are read-only. Files must be readable and parent
directories traversable by UID/GID 10001. The only application scratch space
is the limited in-memory `/tmp`. No writable persistent storage is required.

## Serving, health and failure behavior

The exec-form entry point runs `python -B -m flask_app.wsgi` as PID 1.
Waitress 3.0.2 uses a single process, one request thread, a connection
limit of 32 and backlog of 16. Native math thread pools are limited to one.
There is no pre-fork sharing, reloader or Flask debug server. Initialization
loads a single verified pair per process before binding the listener.
Liveness is unreachable during imports and initialization. A slow request
can delay health responses because requests are serialized. Measure under
representative load before increasing concurrency. Each additional process
would need its own initialization and memory budget.

* A missing or invalid port, missing version setting or absent `NLTK_DATA`
  setting exits nonzero before the listener opens. Import and bind failures
  likewise prevent successful startup.
* Invalid approval, checksum failures, missing model files, an incompatible
  runtime or unreadable corpus data leave the process live and unready.
  `GET /health/live` returns 200. `GET /health/ready` and valid prediction
  requests return 503. An initialized pair returns 200 on readiness.
* Docker checks readiness on loopback every five seconds, with a two-second
  client timeout, three-second Docker timeout, ten-second start period and
  three failed checks for unhealthy status. An unhealthy status by itself
  does not restart a Docker container. Never route traffic on liveness alone.
* The Flask body limit is 64 KiB and reviews are limited to 10,000 characters.
  Waitress imposes a separate 128 KiB transport ceiling and a 16 KiB header
  limit. Server-level rejections may precede the application's JSON errors.
* Prediction logs include generated request IDs, status, duration, error
  categories and verified release identity. Avoid logging reviews, URLs,
  environment dumps, trust values or exception text. Disable upstream body
  capture, query logging and debugging. Docker administrators can inspect
  container environment values. Restrict daemon access.
* On SIGTERM or SIGINT the listener stops accepting connections. Waitress
  pumps queued responses for up to eight seconds and allows up to two more
  for thread shutdown. Use a 15-second stop timeout. Long-running work can
  exceed the drain window. Drain upstream traffic first. A restart repeats
  verification with the container's original settings. Recreate the container
  to change a pin or mount. No model is hot-reloaded.

## Release controls and rollback

Authenticate the publisher record through a protected channel. A separate
release authority must attest to the same immutable manifest after review.
Provision the two values independently through access-controlled runtime
configuration. WP-06 checks equality and integrity. It cannot establish the
identity or independence of the authorities. Never infer approval from a
model file, a neighboring checksum or the publisher pin. Pickle requires
trusted provenance even with verified checksums.

Keep an audit trail of approver, release, version, time and revocation status.
On revocation, withdraw readiness-based routing, drain and terminate all
workers holding the release, invalidate external approval and recreate only
with authorized settings. Removing a pin from the distribution service
does not evict a loaded model. Rollback needs an available, compatible,
previously verified image and immutable bundle with **current** independent
approval, matching runtime and corpora. Recheck readiness and smoke tests
before restoring traffic. There is no historical fallback.

## CI verification and local checks

WP-11 replaces the old privileged push job in the engineering worktree.
See [CI verification and release boundaries](ci.md) for the original risk
inventory, trigger filters, permissions, locked inputs, synthetic test
groups and release prerequisites. No remote workflow was changed or run.
Review the workflow present on each target ref before any push.

CI requires the local image inventory, synthetic approval and rejection,
health transitions and clean shutdown. The two guarded genuine-candidate
rejection cases are reserved for separate local checks. A successful run
does not approve any release.

The original WP-10 core suite below is for local use with the reviewed
fixtures. It includes the guarded Flask check. Use the explicitly selected
CI groups in [ci.md](ci.md) for verification without a real experiment.

```powershell
.\venv\Scripts\python.exe -B -s -m unittest `
  tests.test_model_contract tests.test_dataset_integrity tests.test_sparse_features `
  tests.test_dvc_graph tests.test_pipeline_failures tests.test_text_preprocessing `
  tests.test_preprocessing_parity tests.test_nltk_resources tests.test_training_workflow `
  tests.test_connected_cv tests.test_effective_training tests.test_flask_app
```

## WP-10 local verification record

The test host used Docker Desktop's Linux amd64 engine 29.10.2 and Buildx
0.39.0. Two uncached builds with epoch `1771598032` and timestamp rewriting
produced the same local image ID. Both used the same reviewed worktree and
verified inputs. Cross-host rebuilds remain untested.

* Local tag `imdb-serving:wp10-96dc3ad2`
* Image ID `sha256:e71e26b1dc68874145d01858c880644345ed8bb72c3591af63fe2262b3215aa9`
* Docker image inspect size of 578,748,965 bytes (551.94 MiB)
* Python 3.11.9, 24 locked runtime packages and 13 application files verified
  against the host. The image contains no bundled serving model or approval.

The following measurements describe one **synthetic** three-estimator
classifier, a small TF-IDF vocabulary, and verified English corpora in one
Waitress process. They do not estimate IMDb accuracy, production-model
memory, concurrent throughput or network latency outside the container.

| Metric | First start | Same container restarted |
| --- | ---: | ---: |
| Docker start command elapsed | 468 ms | 437 ms |
| First live response, PID 1 age | 7.44 s | 7.39 s |
| First ready response, PID 1 age | 7.44 s | 7.39 s |
| Worker RSS before requests | 322.99 MiB | 322.38 MiB |
| Worker RSS after requests | 323.34 MiB | 322.71 MiB |
| Peak worker RSS | 374.62 MiB | 376.92 MiB |
| Median HTTP prediction | 1.751 ms | 1.788 ms |
| 95th percentile HTTP prediction | 2.106 ms | 1.906 ms |
| Docker stop command elapsed | 922 ms | 750 ms |
| Process exit code | 0 | 0 |

The in-container client polled every 50 ms for liveness and immediately
checked readiness. Both endpoints became available after initialization.
Docker health status converged separately. The client timed 50 sequential
loopback requests per run, each with a fresh connection, alternating two
synthetic reviews after two warmups. Times include HTTP and JSON handling.
Memory uses PID 1 VmRSS and VmHWM from Linux procfs. Docker Desktop, the
test client, probe processes and filesystem cache are outside those RSS
figures. The test memory cap was 1536 MiB. Shutdown followed completed
requests. Sustained load and long in-flight shutdown remain unmeasured.

All nine WP-10 checks passed without skips. The running containers used
no network interface beyond loopback, no host port, a read-only root
filesystem and read-only model mounts. Docker reported healthy for the
approved fixture and unhealthy for the synthetic candidate. Corrupt
artifacts, missing resources and the genuine unapproved WP-08B candidate
returned 503 on readiness and valid prediction requests while liveness
remained 200. The candidate guards never reached deserialization. A missing
schema setting terminated startup with a nonzero exit. No real data was
scored. No deployment, registry push or model approval took place.
