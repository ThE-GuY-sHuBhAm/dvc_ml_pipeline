# CI verification and release boundaries

**A successful CI run verifies software correctness and container buildability. It does not approve a model or authorize deployment.**

## Inventory before WP-11

Inspected the engineering worktree on `engineering/preprocessing-v2` at
`e1304db8c90ddd6a951b50afb3a02c8a0c55adb9` before changing the workflow.
The initial tree had 17 modified tracked files, 45 untracked files and no
staged changes. The workflow itself already differed from HEAD. Its initial
worktree SHA-256 was
`88212001253a9703ef5677367fb7d54de3ddb0232d265d991eae4b9c6d81dd47`.
The local remote-tracking HEAD points to `origin/master`. Other branches
include `dev-v3` and `version-2-dev`.

There was exactly one file under `.github/workflows/`, `ci.yaml`, named
**CI Pipeline**. It defined one job, `project-testing`, on `ubuntu-latest`.
All 13 steps shared one workspace. There were no job dependencies, reusable
workflow calls, downstream workflows, protected environments, concurrency
controls, or explicit token permissions.

| Trigger | Scope and authority before WP-11 |
| --- | --- |
| `push` | All branch and tag pushes, without path filters. The single job could reach every operation below. Five secret names were referenced. Actual availability and token write scopes depended on external settings, which were neither read nor changed. |
| `pull_request`, `pull_request_target` | Absent. No PR job or permissions grant. A push to a same-repository PR branch still triggered the push job. |
| `workflow_dispatch`, `workflow_run`, `workflow_call` | Absent. No manual gate, workflow chain or reusable release path. |
| `schedule`, `release`, `repository_dispatch`, all other events | Absent. No jobs or secret, token, model, registry or deployment operations via these events. |

### Old job in execution order

| Steps | Operation and risk |
| --- | --- |
| 1–3 | Mutable `actions/checkout@v3` with default credential persistence, `actions/setup-python@v4` selecting any 3.11 patch, and `actions/cache@v3` with a broad pip restore prefix. |
| 4–5 | Installed the full project requirements, then provisioned checksum-verified English stopwords and WordNet. Code and installed dependencies shared a runner with later privileged operations. |
| 6 | `dvc pull` used `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` for remote data access. |
| 7 | `dvc repro` received `DAGSHUB_PAT` and MLflow tracking configuration. The engineering graph can ingest real data, preprocess it, train, generate features and evaluate when stages run. Its local graph ends at evaluation. |
| 8 | `tests/test_model.py` requested the latest Staging model from DagsHub via MLflow, downloaded and unpickled a registry artifact, paired it with a local vectorizer and used holdout data. Test discovery would also include this module. |
| 9 | After prior success, `promote_model.py` could archive Production and move a Staging version to Production based on F1. It re-queried the registry before the Flask tests. There was no independent release approval. |
| 10 | Repeated the registry tests and ran Flask tests while exposing DagsHub and tracking credentials to the step. |
| 11–13 | `docker/login-action@v2` consumed `DOCKER_HUB_USERNAME` and `DOCKER_HUB_ACCESS_TOKEN`. A build followed by a push targeted the mutable Docker Hub `latest` tag. The old build also lacked the WP-10 named input context. |

The committed `dvc.yaml` at this HEAD separately declared registration and
registry tests. Its evaluation code also contained MLflow logging and
artifact uploads. In the engineering tree, registration is an explicit
command outside the stage graph. The old workflow still invoked promotion
directly. Missing files, credentials or a failing stage could interrupt
execution, but none was an approval control. There was no direct application
deployment command. Changing a Production model or publishing `latest`
could affect external consumers. No downstream deployment was verified.

Repository-controlled code executing early in a shared job could influence
later steps. Moving the same operations to another automatic job would
still grant an ordinary event release authority. WP-11 removes that path.

## Verification workflow after WP-11

The only workflow is [Verification](../../.github/workflows/ci.yaml). Its
only job is `verify` on a GitHub-hosted `ubuntu-24.04` runner. Every enabled
event runs the same steps with workflow-level `contents: read`. There are
no permission overrides, job environments, release secrets, OIDC grants,
service accounts, reusable workflows or downstream jobs.

| Event | Scope | Effect |
| --- | --- | --- |
| `push` | Exactly `master` or `engineering/preprocessing-v2` | Verify the pushed revision. No tags, other branches or path exceptions. |
| `pull_request` | Base branch `master` or `engineering/preprocessing-v2`, default PR activity types | Verify the proposed merge using the same read-only checks. |
| `workflow_dispatch` | A selected ref with this workflow, no inputs | Repeat verification only. No flag or conditional can select release operations. |
| All other events | Disabled, including `pull_request_target`, `workflow_run`, schedules, releases and `repository_dispatch` | No job. |

`master` comes from the local remote-tracking HEAD. The engineering branch
is explicitly listed to cover review during this work. The older development
branches are outside this scope. Concurrency uses the event name and full
ref, so a newer run cancels a stale run of the same type on that ref. PR
and push runs remain independent. The job times out after 30 minutes.

### Permissions and review boundary

Checkout has depth one and disables credential persistence. The platform's
short-lived token is limited to reading contents for the job. No token is
passed to test commands. The workflow requests no write, package, deployment
or identity-token permissions and references no repository or environment
secrets. PR titles, bodies, commits, ref names and inputs are never
interpolated into shell source. GitHub expressions occur only in concurrency.

Treat the checked-out workflow, tests, dependencies, application, logs and
image as untrusted. A PR can also propose changes to its own checks. The
local tests detect unsafe edits against this policy. They cannot enforce
repository settings or protect against someone deliberately replacing both
the policy and the workflow. Existing refs may still contain the unsafe
workflow. Before permitting pushes, review what will run on each target ref,
restrict changes to workflows and their entry points through independent
review, and verify that broadly accessible repository or organization
secrets cannot supply release credentials. Isolate any such credentials
behind separately protected approval gates. No remote settings were inspected
or changed for WP-11.

### Action inventory

The original local records contained major tags only. The two retained
identities were read without credentials from the official public tag refs
with explicit approval. Both returned commit objects.

| Original action | Local decision |
| --- | --- |
| [actions/checkout@v3](https://api.github.com/repos/actions/checkout/git/ref/tags/v3) | Pin `a37ce9120846195fa4ece8f58b268e6043cb2f26`. |
| [actions/setup-python@v4](https://api.github.com/repos/actions/setup-python/git/ref/tags/v4) | Pin `7f4fc3e22c37d6ff65e88745f38bd3157c663f7c`. |
| `actions/cache@v3` | Removed. No shared workflow dependency or build cache. |
| `docker/login-action@v2` | Removed. No registry credentials or login. |

No mutable action references remain. The pins identify the reviewed major
versions at lookup time. They do not establish which commits an older run
used or establish the absence of vulnerabilities. Runtime support for the
retained actions, runner image changes, browser availability and Python
tool-cache availability need review on hosted infrastructure. No action
upgrade was made. Future changes need fresh verification and review.

## What is verified

1. Require a real Git checkout and Python 3.11.9. Verify the Dockerfile,
   deny-by-default `.dockerignore` and Linux lock against reviewed SHA-256
   digests before package installation. Reject a Dockerfile-specific ignore
   override. Use a fresh virtual environment and 24 hash-locked binary wheels.
   Install from the isolated wheel directory with the index disabled and
   run `pip check`. No general project or registry stack is installed.
2. Parse every workflow with the existing PyYAML dependency. Reject duplicate
   keys, aliases, YAML merges, new workflows, unexpected events, permission
   changes, extra jobs, altered actions, unreviewed shell commands and
   artifact handoffs. The multiline shell hashes cover the parsed strings.
   The entry-point hash covers UTF-8 source normalized to LF. Review changes
   before updating these assertions. Negative examples are inert test data.
3. Provision only the two approved English corpus ZIPs for the job. The
   public source branch can change, so both SHA-256 values must match
   before use. Set `NLTK_DATA` to their isolated parent. A fresh hosted run
   needs public access for the runtime, wheels, archives and base image.
   It needs no private data stores, cloud credentials or NLTK downloader.
4. Run [explicit test groups](../../tests/ci_verification.py) against
   synthetic inputs. The regression group includes Flask initialization,
   request handling, compatibility and rejection before deserialization.
   Synthetic fit and evaluation tests use temporary fixtures. The browser
   group uses local Chromium or Chrome, a loopback app and Node with a
   built-in WebSocket client. Missing prerequisites fail the job.
5. Build the reviewed [WP-10 image](deployment.md) for Linux amd64 with
   the Dockerfile's Python 3.11.9 base pinned by digest, isolated
   `wp10inputs` context, network-disabled build steps and revision timestamp.
   The Docker exporter loads only `imdb-serving:ci` into the local engine.
   There is no login, registry output, cache export, upload or push.
6. Require the local engine, expected locked packages, exact application
   files and hashes, UID/GID 10001, and no embedded approval or external
   configuration. The pinned recipe and context exclude model bundles,
   historical artifacts, credentials and deployment inputs. Test containers
   have no network, published ports or added capabilities. The filesystem
   is read-only with temporary scratch space. The bundle is mounted read-only.
   A temporary synthetic approval exercises startup, liveness, readiness,
   restart and shutdown. Unapproved, corrupt and missing-resource cases
   must fail closed. No production trust or approval is supplied.

Generic test discovery is unsafe here because `tests/test_model.py` accesses
a real registry. The CI runner never selects that module. It excludes
`FlaskAppTests.test_real_wp08b_candidate_rejected_before_deserialization`
and `LocalDockerTests.test_wp08b_rejection` before execution. They remain
guarded local checks only. The synthetic rejection cases are mandatory.

### Local verification and results

From the worktree root, use the retained Python 3.11.9 environment, valid
local corpora, a local browser with Node and the locally built WP-10 image.
Select the local engine using `WP10_CONTEXT` and set `WP10_IMAGE` to the
reviewed image tag. Run each command separately and require zero exit status.

```sh
python -B -m tests.ci_verification policy
python -B -m tests.ci_verification regression
python -B -m tests.ci_verification frontend
python -B -m tests.ci_verification container
```

| Group | CI selection | Additional local checks |
| --- | ---: | ---: |
| Workflow security | 14 | 0 |
| Pipeline and Flask | 124 | 1 |
| Frontend including browser | 9 | 0 |
| Packaging and local Docker | 8 | 1 |
| Total | 155 | 2 |

The pre-change baseline was 143 passing checks, including the nine WP-10.1
tests beyond the earlier count of 134. All 143 existing tests and all 14
new tests passed locally with no skips. The two local-only checks refused
the unapproved experiment with the loader guards active. No real candidate
was used to build the image or serve requests.

Local verification used PyYAML 6.0.3 and Bash syntax checks on all seven
shell blocks. No dedicated Actions linter was installed. All 24 cached
Linux wheels and both archives matched their expected hashes. A cached
BuildKit build reproduced the WP-10.1 image digest
`sha256:9fd87a9eac42d4ed064ffcdc766351f2936f26d7c526a8ff3d0b889b820dee16`.

An extra offline Linux check ran with selected sources only. The serving
image lacks Git and a checkout, so its initial regression run failed in
provenance checks. All 124 synthetic checks passed there when the four
read-only Git queries used recorded responses from the real host worktree.
The 14 policy tests passed there directly. Ordinary local runs used real
Git. The workflow requires Git on the host runner. This supplementary
check did not exercise a hosted runner, GitHub event delivery, public input
retrieval or GitHub permission enforcement. No remote workflow ran.

## Diagnostics and release prerequisites

The runner fails on errors, failures, skips, missing mandatory tests or
empty modules. It writes counts to the job summary and emits sanitized
test identifiers for failures. Reproduce failing groups locally to inspect
details. Keep raw reviews, assertions, environment dumps, bundles, manifests,
screenshots and image archives out of uploaded results. There are no
artifact upload or download actions, release consumers or privileged
`workflow_run` chains. Diagnostics have no release authority.

Real training, DVC remotes, DagsHub uploads, AWS operations, MLflow
registration and promotion, registry login, publishing and deployment
remain disabled in all workflow paths, including manual dispatch.

A future release requires separate authorization, review of the exact
trusted revision, protected environments with independent approvers,
restricted refs and scoped short-lived credentials. Verify model provenance,
checksums, compatibility and explicit approval independently. Rebuild or
independently verify the image from reviewed inputs, record its immutable
digest, and require an audited rollout and rollback plan. Never consume an
untrusted PR artifact as release evidence. No release workflow or environment
is created by this change.
