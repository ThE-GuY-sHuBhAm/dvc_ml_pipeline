# Local pipeline and release boundary

## Observed before WP-04

At e1304db8c90ddd6a951b50afb3a02c8a0c55adb9 with the approved preprocessing
changes present, DVC 3.66.1 reported the following edges in a metadata-only
copy. The two dataset pointers were isolated nodes.

    data_ingestion -> data_preprocessing -> feature_engineering
    feature_engineering -> model_building
    feature_engineering -> model_evaluation -> model_registration
    feature_engineering -> model_testing

Paths below are under ml-pipeline-imdb-movies-review unless prefixed with
a repository-root directory. All commands were Python scripts. The old
dvc.lock also contains an obsolete register_model stage in addition to
model_registration. Its directory hashes and outputs describe older runs.

| Stage | Actual reads and settings | Outputs and external effects | Missing or incorrect declarations |
|---|---|---|---|
| Ingest | src/data/data_ingestion.py, data/imdb_dataset.csv, params.yaml test_size, stratified sentiment split with seed 42 | data/raw/{train,test}.csv, data_ingestion.log, MLflow experiment, run and split parameter | The CSV had no edge. Both CSV pointers list 66,262,310 bytes and the same MD5. Only the lowercase underscore name is read. |
| Preprocess | src/data/data_preprocessing.py, both raw splits, all five root review_text modules, local English stopwords and WordNet via NLTK_DATA or NLTK search paths | data/interim/{train,test}_processed.csv | Directory input obscured individual files. Shared modules, contract and resource identity were absent. |
| Features | src/features/feature_engineering.py, both interim splits, max_features and ngram_range | data/processed/{train,test}_tfidf.csv, models/vectorizer.pkl, feature_engineering.log and two MLflow parameters | No script dependency. The vectorizer fits training reviews only. Null review rows are dropped. |
| Build | src/models/model_building.py, train_tfidf.csv only, n_estimators, learning_rate, five shuffled stratified F1 folds with seed 42 | models/model.pkl, model_building.log, MLflow parameters and mean CV F1 | Missing script. Broad directory included the test matrix. Classifier randomness had no fixed seed. |
| Evaluate | src/models/model_evaluation.py, models/model.pkl, test_tfidf.csv and optional vectorizer for upload | reports/metrics.json, reports/experiment_info.json, remote MLflow run, metrics, parameters, confusion matrix PNG, model and raw backup artifacts | No classifier or vectorizer edge. Entire src/models and processed directories tracked. DagsHub credentials required even on import. |
| Register | src/models/register_model.py, experiment_info.json, DagsHub token, run artifact listing | Registry name, version and Staging transition, no local output | Missing metadata or artifacts could return success. Broad exception handling treated arbitrary lookup failures as absence. |
| Test | root tests/test_model.py, latest remote Staging model_backup/model.pkl, local vectorizer and test features, hardcoded thresholds | Downloads remote artifact and runs signature and performance assertions | No binding between the remote model and either local input. There was no edge from registration. |

The ingestion, feature and training entry points caught errors and printed
them without failing the process. Their MLflow calls could use a configured
remote or create local tracking state. Evaluation raised exceptions but
accepted a missing vectorizer and wrote metrics before remote work finished.

Outside DVC, src/run_pipeline.py used a localhost MLflow endpoint and bare
script names. src/models/promote_model.py compares remote Staging and Production
F1, archives prior versions and promotes the challenger. The push workflow also
pulls remote data, invokes tests and promotion, and publishes an image.
tests/test_flask_app.py imports the registry-backed Flask application.
These are separate consumers with credentials and mutable state. Never use
unrestricted test discovery as an offline check.

## Revised local graph

The default file graph has five local stages. Every stage depends on its
own Python script and root pipeline_contract.py. Each parameter below is
read from its matching stage section in root params.yaml. The paths D, M and
R below stand for data/local, models/local and reports/local under this
project. No new product occupies an old prediction or registry-test path.

| Stage | Inputs and parameters | Required outputs |
|---|---|---|
| data_ingestion | data/imdb_dataset.csv via its existing .dvc pointer, dataset_integrity.py, dataset_kind, expected_rows, test_size, random_state | D/raw/{train,test}.csv and D/raw/split.json |
| data_preprocessing | both raw CSVs, split.json, root review_text/{__init__,adapters,normalization,resources,version}.py, preprocessing_version and nltk_version | D/interim/{train,test}_processed.csv and D/interim/preprocessing.json |
| model_building | D/interim/train_processed.csv, preprocessing.json, feature_engineering.max_features and ngram_range, model_building.n_estimators, learning_rate, random_state and cv_folds | M/model.pkl, M/vectorizer.pkl and M/fit.json |
| feature_engineering | both interim CSVs, preprocessing.json, the fitted vectorizer, fit.json, max_features and ngram_range | D/processed/{train,test}_features.npz, D/processed/{train,test}_labels.csv, M/features.json and M/training.json |
| model_evaluation | test_features.npz, test_labels.csv, model.pkl, vectorizer.pkl, features.json, fit.json and training.json, positive_label | R/metrics.json, R/confusion_matrix.json and R/candidate.json |

Model building, feature export and evaluation also depend on model_manifest.py,
sparse_features.py and review_text/{__init__,version}.py. Building depends
on training_workflow.py and all five shared review_text files for provenance.
Both fitting and export check the two feature settings. The training stage
receives the shared preprocessing receipt for lineage and no holdout CSV,
feature matrix, label file or pre-fitted vectorizer.

The lowercase source CSV must already be available locally. Its pointer
records MD5 325be553cb5850b6e67a01e716c3b3e8. DVC tracks the CSV itself.
The similarly named space-separated source remains outside this chain.
Neither a remote fetch nor a replacement dataset is part of any stage.

The environment must provide Python 3.11 or later and the project dependencies,
including PyYAML, pandas, NumPy, SciPy, scikit-learn and the pinned NLTK version.
The preprocessing stage checks text-v2 and NLTK 3.10.4 before processing.
review_text/resources.py defines the accepted English stopword and WordNet
member digests. NLTK_DATA locates local copies. A change to the accepted
bytes changes a tracked dependency. The machine-specific search path is
not a portable pipeline parameter. The configured dataset_kind describes the input and must be
set to synthetic for fixtures. The source digest binds the actual CSV bytes.
DVC does not treat Git HEAD or the active interpreter as file dependencies.
A reused fit describes the source and runtime of its original execution.

## Dataset and holdout contract

Ingestion validates 50,000 rows by default, unique column names, nonblank
reviews and both classes. Sentiment maps negative to 0 and positive to 1.
Integer 0 and 1 are also valid. Blank lines fail validation. A literal NA
review is text. The source position becomes a zero-based row_id before the
split. The source SHA-256 binds those positions to this particular CSV.

For review-group-v1, decode HTML entities once, treat HTML line breaks as
spaces, unify curved, modifier and fullwidth apostrophes, lowercase, apply
Unicode NFC and collapse whitespace. SHA-256 of the resulting UTF-8 string
is group_id. This absorbs common formatting and encoding differences while
keeping digits, other punctuation, accents, negations and word forms.
Distinct films or ratings can share text-v2 tokens. Model normalization is
therefore separate from grouping. No fuzzy matching is performed.

D/raw/split.json reports duplicate records and duplicate review strings as
occurrences beyond the first. It records exact-text conflicts separately.
For every nonsingleton group it gives the row count, number of distinct raw
texts and negative and positive counts. Each other group represents one row
and one raw text. Groups with at least ten rows are flagged for inspection.
Contradictory labels remain attached to their original records in one split.
The report identifies those groups explicitly. Review these flags before
any future training. No majority vote or deduplication is applied.

Sort groups by ID. Up to 12 groups, search all nontrivial subsets with a
seeded tie order. For larger inputs, GroupShuffleSplit proposes up to 64
seeded subsets. It sizes by group count. Also consider each subset with
singletons reselected by class to approach the target row counts. Rank
eligible candidates by the sum of the absolute test size error and absolute
positive count deviation from the source rate, then by size error. Stop at
zero error. This bounded search can miss a feasible split. Fail explicitly
if no candidate passes. Never fall back to assigning individual duplicates.

* Target test fraction is 0.20 with seed 42. Size error may be at most the
  largest of one row, 1% of source rows and half the largest group.
* Require both labels on both sides. For each partition the positive count
  may deviate from its source-rate expectation by at most the larger of one
  row and 1% of the smaller partition. Negative deviations have the same
  magnitude. Splits with a class confined to one group cannot qualify.
* Check exact coverage of the source row IDs and zero shared groups.
  The raw and normalized overlap counters count test rows with a match in
  training, including repeated matches. D/interim/preprocessing.json counts
  normalized collisions including empty strings. These diagnostics describe
  the new split only. Recounting the old split requires its actual rows.

## Grouped validation and final fitting

Before WP-07, the vectorizer learned the full outer training vocabulary and
document frequencies before internal validation. Validation-only terms could
enter the selected columns. Even shared terms could receive IDF weights
influenced by the validation fold. Grouping a precomputed matrix cannot undo
either effect.

The revised order is ingestion, shared text-v2 preprocessing, model building,
sparse export and evaluation. Text-v2 uses fixed rules and verified resources.
No dataset statistics are fitted during normalization. Within model building,
StratifiedGroupKFold uses the WP-05 group_id and labels. Verify the requested
number of folds, distinct-group support for each label, both classes on both
sides, disjoint groups, exact partition of row positions in each fold and
one validation assignment per outer training row. Any invalid split fails
before the first estimator fit. Never reduce the count or change splitters.

For each fold, construct a new Pipeline with TfidfVectorizer and
GradientBoostingClassifier. Fit on that fold's normalized training text and
predict from its validation text. Keep validation F1 and accuracy and their
unweighted mean and population standard deviation. No tuning or threshold
search is performed. The single reference configuration remains 100 trees,
learning rate 0.1, seed 42, five folds and positive class 1. No holdout text,
labels or summary statistics enter this decision. The preprocessing metadata
contains both partition identities for provenance.

After all folds succeed, fit a separate fresh pipeline on the entire outer
training partition. Only then may feature_engineering load the final vectorizer,
verify the two partitions, and transform both in source order. Preserve empty
normalized reviews as zero rows. Save sorted float64 SciPy CSR matrices in
compressed NPZ and separate CSVs of row_id, group_id and label. Evaluation uses
the stored holdout matrix once with the corresponding classifier. Failed fits
or exports cannot create an evaluated candidate.

## Evidence and fingerprints

Use SHA-256 with lowercase hexadecimal output. Hash exact bytes for the source
CSV, split and preprocessing JSON files, raw and normalized CSVs, implementation
files, protocol-4 pickles, label CSVs and NPZ files. For structured in-memory
values use model_manifest.canonical (sorted keys, compact UTF-8 JSON, no
nonfinite numbers or trailing newline). There are no raw reviews, term lists
or learned vocabulary dictionaries in the training receipt.

| Evidence | Calculation |
|---|---|
| Order | Feed ASCII row_id,group_id,label triples in source order, comma-separated with one LF per row, to SHA-256. This is pipeline_contract.order_digest. |
| Group membership | Hash the canonical sorted list of distinct group IDs for that partition. Keep the separate order digest to bind repeats and labels. |
| Fold assignments | Hash the canonical object mapping every training group ID to its zero-based validation fold number. |
| Vocabulary and IDF | Hash the canonical array of terms in feature-column order and separately the canonical array of float64 IDF values in that same order. |
| Configuration | Hash all shallow classifier and vectorizer parameters as one canonical object, representing the vectorizer dtype by its NumPy name. |
| NLP | Record the five review_text module hashes and the verified English stopword member hash and WordNet combined member digest from review_text.resources after successful resource validation. |
| Evaluation | Hash the canonical bundle_evaluation object. This is the exact evaluation.json digest for WP-06. The local metrics and confusion-count files also have independent byte digests. |

Model building writes fit.json alongside the frozen classifier and vectorizer.
Its bundle_training member contains exactly the six WP-06 fields. Other members
record CV, fold sizes and digests, configuration, input identities, source name,
grouping version, normalization and resource hashes. Required Git metadata
comes from the code worktree at fit time. Missing Git evidence fails the fit.
A dirty flag cannot by itself reproduce uncommitted files.

Sparse export seals a copy of fit.json and its file checksum in training.json
with the fitted pair and exported training file hashes. Evaluation checks this
chain, then writes bundle_evaluation and evaluation_sha256 in candidate.json.
For candidate creation, retain the original in-memory fitted pipeline returned
by model_building.main and use its named steps with fit.json's bundle_training
and candidate.json's bundle_evaluation. See model_bundle.md. The offline test
passes the digest returned by the trusted creator separately to the verifier.
No DVC stage publishes, approves or automatically creates a release.

The alternate src/run_pipeline.py launcher uses the same interpreter for the
five local scripts, in order, without shell commands or tracking and stops
on a failed child. Only DVC provides graph tracking and cache management.

## Integrity and release boundary

* New output files are written in a private directory beside the destination,
  checked for content and replaced individually. A multi-file stage is not a
  filesystem transaction. Do not consume partial outputs from a failed run.
* features.json links source, split and preprocessing digests and version,
  independent raw and normalized partition identities, ordered label digests,
  class mapping, shape, stored entries, zero rows, vectorizer parameters,
  ordered vocabulary digest and SHA-256 of both matrices, both label CSVs
  and the vectorizer. Loaders reject invalid CSR, nonfinite weights, label
  misalignment and mismatches with the fitted vocabulary.
* Evaluation verifies that the training receipt binds this feature manifest,
  training matrix, labels, vectorizer and classifier. It checks the test
  matrix and labels before loading the classifier.
  The test matrix is already transformed. Applying the vectorizer again would
  be incorrect. Only trusted local pickles may be used. These checks detect
  accidental substitution and do not authenticate a malicious artifact set.
* Evaluation removes any earlier local completion marker before validating
  the new run. It writes candidate.json last, binding the seven inputs to the
  metrics and confusion counts. It does not emit a remote run ID or approve
  a model. A missing output or error exits nonzero. CLI diagnostics retain
  exception types and stack locations without echoing arbitrary input or SDK
  error payloads.
* The separate register_model.py entry point requires an explicitly supplied
  --candidate-sha256 matching the selected marker. It verifies the status,
  file digests and finite metrics before loading service credentials. Legacy
  experiment_info.json and remote latest-version lookups cannot select a
  candidate. MLflow logging, plot rendering, artifact upload and registration
  belong to that separate release procedure. An upload or registry error
  propagates. There is no automatic Staging transition.
* Keep registration disabled until a compatible bundle, release validation
  and approval controls exist. The legacy Flask loader may select an unapproved
  registry version when Staging is empty. The old registry tests still combine
  a remote Staging classifier with historical local inputs. They do not validate
  this local candidate. The promotion script and privileged push workflow
  remain unchanged and must not be used to validate this graph.

## Offline verification

Run only the named local suites in the pinned project environment with
the approved NLTK resources available. They create synthetic files under
the system temporary directory. Point TEMP and TMP at an isolated scratch
directory for workspace-only runs.

    python -B -m unittest tests.test_dataset_integrity tests.test_sparse_features tests.test_text_preprocessing tests.test_preprocessing_parity tests.test_nltk_resources tests.test_dvc_graph tests.test_pipeline_failures tests.test_model_contract tests.test_training_workflow

The legacy tests/test_model.py pairs historical dense test data with a
remote model. Keep those artifacts isolated from this sparse contract.

## Deferred validation

dvc.lock is historical evidence. A later approved, isolated reproduction with
the correct source and resources must regenerate it through DVC, review exact
outputs, parameter values, hashes and removed registry stages, then verify
cache reuse and selective invalidation. Never copy hashes from older artifacts.
The controlled tests exercise small synthetic grouped fits, sparse export,
holdout evaluation and trusted bundle loading. No real IMDb data was processed.
Full-data group feasibility, historical leakage, runtime, memory, predictive
performance, DVC cache reuse and deployment compatibility remain unverified.
