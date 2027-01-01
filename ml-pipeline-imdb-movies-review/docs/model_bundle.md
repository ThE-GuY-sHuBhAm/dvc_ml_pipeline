# Local model bundles, schema 1

This contract is separate from DVC, Flask, registry operations and deployment.
It accepts a newly fitted pair from a trusted process. It has no historical
pickle import, model search, registry fallback or automatic approval path.

## Files and release identity

A fresh, local directory contains exactly four regular, single-link files.

| Member | Contents |
|---|---|
| `manifest.json` | Authoritative versioned metadata, release ID and three file digests |
| `model.pkl` | Fitted scikit-learn GradientBoostingClassifier |
| `vectorizer.pkl` | Fitted TfidfVectorizer in classifier column order |
| `evaluation.json` | Evaluation metrics and the evaluated pair and partition identities |

A directory avoids archive extraction. The manifest is written last. A failed
write can leave an incomplete directory. Never reuse it. No verified package
can omit the manifest or any of its three members.

The JSON encoding is Python UTF-8 with sorted keys, no insignificant whitespace,
no terminal newline, unescaped Unicode and finite numbers. See
`model_manifest.canonical` for the exact encoder. Both JSON documents must
match this encoding byte for byte. Duplicate keys and noncanonical encodings
are rejected.

1. Serialize the classifier and vectorizer using standard pickle protocol 4.
2. SHA-256 each member other than the manifest over its exact bytes.
3. Canonically encode the manifest with only the `release_id` field omitted.
   Prefix the lowercase SHA-256 hex digest of these bytes with `sha256:`.
4. Include this release ID and encode the complete manifest. The external
   trust pin is the 64-character lowercase SHA-256 of these final bytes.

A changed creation timestamp creates a different release. Supply the original
UTC creation time to reproduce a candidate. Identical bytes across independent
fits depend on the complete runtime, input order, source, settings and seeds.

## Required fields

All fields below are mandatory. Version 1 has no optional on-disk keys.
Unknown fields require a schema change. Digests are lowercase SHA-256 hex.

| Manifest field | Requirement |
|---|---|
| `schema_version`, `release_id`, `created_utc` | Integer 1, derived identity, UTC timestamp in YYYY-MM-DDTHH:MM:SSZ form |
| `serialization` | Exact format, protocol and two supported scikit-learn types from `model_manifest.SERIALIZATION` |
| `preprocessing_version` | `text-v2`, matching the installed review_text contract |
| `environment` | Exact `python`, `scikit-learn`, `numpy`, `scipy` and `nltk` runtime versions |
| `source` | Full `git_revision` and boolean `dirty` recorded by the trainer |
| `dataset` | `kind` (synthetic or imdb), `source_sha256`, `split_sha256`, `train_order_sha256`, `test_order_sha256` |
| `features` | `format` csr, `dtype` float64, positive integer `count`, ordered `vocabulary_sha256` |
| `parameters` | Complete scalar `classifier` configuration including an integer random seed, plus `vectorizer` max_features and ngram_range. Other vectorizer settings must match the WP-05 defaults. |
| `classes`, `class_map`, `positive_label` | Ordered integer classes [0,1], negative 0, positive 1, positive label 1 |
| `metrics` | Finite values in [0,1] for accuracy, precision, recall, f1_score and roc_auc |
| `sha256` | Separate digests of model.pkl, vectorizer.pkl and evaluation.json |

The evaluation document requires exactly `metrics`, `positive_label`,
`test_order_sha256` and `sha256` with the two fitted file digests. Each value
must match the manifest. No raw reviews or training matrices are distributed.

## Trusted creation

`model_contract.create_model_bundle` takes a new destination under an existing
parent, trusted in-memory classifier and vectorizer objects, a training record,
a separate evaluation record and an explicit creation timestamp. It returns
candidate metadata. See the synthetic fixture in `tests/test_model_contract.py`
for the complete input shape.

The trainer must capture the following evidence at fit time, independently
of the objects later presented for packaging.

* Supply the manifest's preprocessing_version, environment, source, dataset
  and features sections and a sha256 map for the two protocol-4 pickles.
* Carry source_sha256, split_sha256, each partition's order_sha256, feature
  width and ordered vocabulary digest forward from verified WP-05 records.
  The ordered digest covers every term at its actual column index. The
  vectorizer file digest also binds fitted IDF weights and configuration.
* Record the actual source revision and dirty state. A dirty HEAD alone
  cannot reproduce uncommitted source. Use a clean reviewed revision or
  preserve the precise source snapshot before authorizing a production run.
* Retain the exact trained objects through evaluation. The evaluator must
  identify this pair and its untouched test partition. Do not calculate a
  replacement training receipt from an arbitrary pair at packaging time.

There is no trusted way to infer the vocabulary originally used by a bare
classifier from feature width. Receipt provenance is essential. File-only
legacy artifacts lack this evidence and must stay unidentified.
The WP-07 fit.json and candidate.json records supply the two closed-schema
inputs. Older stage metadata remains insufficient.
Never open legacy pickles to populate these fields.

## Trust and verification

Only an independently authenticated publisher can authorize deserialization.
A digest computed from a downloaded manifest, a release ID in the package,
or a checksum stored beside the files is insufficient. Obtain the exact pin
through an access-controlled channel, such as a separately reviewed release
record. Pickle can execute code. A compromised trusted publisher can still
supply malicious bytes. Stream framing checks do not sandbox pickle.

```python
from model_contract import get_model_release_metadata, load_verified_model_bundle

# The caller supplies a pin from a trusted channel, never from bundle contents.
metadata = get_model_release_metadata(directory, trusted_manifest_sha256=trusted_pin)
loaded = load_verified_model_bundle(directory, trusted_manifest_sha256=trusted_pin)
```

The only optional policy input is `approved_manifest_sha256`. An external
approval authority must independently supply this value. A supplied approval
must match the trust pin. Without it, status remains candidate. Approval
status is external to the immutable release. Never duplicate the trust pin
as an approval shortcut. This API records no approval and performs no
promotion. A future production caller must require approved status and enforce
its source, data, governance and revocation policies.

* Missing or invalid trust fails closed. The verifier rejects traversal,
  unexpected names, links, Windows reparse points and nonregular members.
  Keep the parent and bundle directory local and protected from concurrent
  writers. JSON files are limited to 1 MiB each and pickles to 512 MiB each.
* The verifier authenticates the exact manifest bytes, validates the schema,
  release ID and runtime, and checks every file, report binding and pickle
  stream before deserializing either object. It loads the same in-memory
  bytes it checked. Plan memory for these buffers and the fitted objects.
* `get_model_release_metadata` performs the above checks without unpickling.
  It cannot establish fitted-object compatibility.
* `validate_model_bundle` performs full validation including deserialization
  and returns metadata. `load_verified_model_bundle` returns both validated
  objects and metadata. Each call independently rechecks all inputs.
* Check the ordered vocabulary digest, fitted object types and parameters,
  class ordering, feature width, fitted tree dimensions, sparse support and
  a CSR transform probe. A future caller can pass the verified manifest to
  `review_text.adapters.normalize_for_model` and transform with the bundled
  vectorizer. The approved text-v2 corpora still have to be provisioned locally.

The trust interface needs no repository signing keys or new dependencies.
Production must define publisher authentication, independent approval,
protected pin distribution, rotation, rollback and revocation. If signatures
are adopted, a separate verifier should validate the signed release record
against an independently managed public key before passing the exact digest
to this interface.

## Fit-time evidence from WP-07

The local training workflow now checks StratifiedGroupKFold assignments and
fits a fresh TF-IDF and gradient boosting Pipeline per fold. The final pair
is fitted separately on all outer training records after validation succeeds.
Feature export uses this frozen vectorizer. See pipeline.md for the stage
graph, exact fingerprints and outstanding full-data checks.

The new training and evaluation records are deliberately separate from the
closed bundle schema. Retain the trained objects in the trusted process.
Pass the following inputs to create_model_bundle.

| Argument | Source |
|---|---|
| classifier and vectorizer | The classifier and tfidf named steps of the final fitted pipeline |
| training | fit.json member bundle_training |
| evaluation | candidate.json member bundle_evaluation |
| created_utc | Actual release creation time supplied by the trusted creator |

Store the additional fold-level evidence alongside the release record.
The fit.json file identity is bound by training.json and candidate.json.
The digest of canonical bundle_evaluation must equal evaluation_sha256 in
candidate.json and the evaluation.json digest in the model manifest.
The extra evidence is not part of the four-member release directory.

The synthetic integration test uses a fixed fixture timestamp for repeatability.
It retains the exact fitted objects across the local calls. Separate DVC
processes persist artifacts and evidence only. There is no automatic conversion
from arbitrary pickles, promotion or deployment.
