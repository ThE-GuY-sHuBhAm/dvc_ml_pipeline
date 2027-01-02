# Model evaluation

[Overview](../README.md) · [Training diagram](architecture/training.md) · [Reproducibility](reproducibility.md)

**Question.** How well does a fixed classifier generalize when related reviews stay together and validation rows cannot influence the vocabulary?

The WP-08B experiment classified **8,179 of 10,000** held-out reviews correctly. The error distribution matters more than the headline score for a system that needs to find criticism. It missed 1,170 negative reviews and 651 positive reviews.

## One-time holdout

Rows are ground truth. Columns are the predicted class. The positive class is `1`.

| Actual ↓ / Predicted → | Negative (0) | Positive (1) | Support | Recall |
| --- | ---: | ---: | ---: | ---: |
| Negative (0) | **3,830** | 1,170 | 5,000 | 76.60% |
| Positive (1) | 651 | **4,349** | 5,000 | 86.98% |
| Predictions | 4,481 | 5,519 | 10,000 | — |

The two classes had equal support. Positive recall exceeded negative recall by **10.38 percentage points**. The model predicted positive 519 more times than the actual number of positives. This is an asymmetry in errors, even with balanced labels.

| Metric | Five-fold mean | Holdout | Interpretation |
| --- | ---: | ---: | --- |
| Accuracy | 81.3325% | 81.79% | Correct predictions across both classes |
| Precision | 78.6914% | 78.8005% | 4,349 true positives among 5,519 predicted positives |
| Recall | 85.94% | 86.98% | 4,349 true positives among 5,000 actual positives |
| F1 | 82.1555% | 82.6885% | Harmonic mean of positive precision and recall |
| ROC-AUC | 90.0363% | 90.4228% | Ranking based on class 1 probabilities across thresholds |

All scores are percentages. The confusion counts recover the first four holdout metrics. ROC-AUC requires the probability ranking and comes from the saved evaluation. Hard labels use the fitted classifier's `predict` method.

## Partitioning and leakage checks

1. **Keep every record.** The 50,000 rows contained 25,000 reviews per class and 49,582 distinct review strings. The [source fingerprint](../dataset_integrity.py) produced 49,578 groups. It folds case, whitespace and equivalent apostrophes, decodes entities and treats HTML line breaks as spaces. Digits and punctuation remain significant.
2. **Freeze the outer split.** Select complete groups with seed 42, targeting 20% holdout while checking row and class tolerances. Training had 20,000 rows per class. The holdout had 5,000 per class. The audit found zero shared source groups and zero identical text-v2 strings between partitions.
3. **Check what the vectorizer receives.** Source grouping alone left four normalized strings crossing the original CV boundaries. The [component planner](../connected_cv.py) connects source groups whenever they produce the same normalized string. Connectivity is transitive. It reduced 39,659 training source groups to 39,655 components with no conflicting labels. Original row and group identities remain intact.
4. **Validate the assignments.** [Effective training](../effective_training.py) checks the mapping, row order and fold fingerprints. No validation fold shares an effective group or normalized string with its training side. Every training row appears in validation exactly once. No holdout row enters CV.

The component check concerns equality of normalized strings. It does not establish semantic independence, detect all paraphrases or guarantee distinct vectors after feature selection.

## Five independent fits, then one final fit

The recorded configuration used shuffled `StratifiedGroupKFold` with seed 42. Each fold trained on 32,000 reviews and validated on 8,000. Every fold fitted a fresh word TF-IDF vectorizer with unigrams, bigrams and a 10,000-feature cap, then a gradient boosting classifier with 100 estimators, learning rate 0.1 and seed 42.

| Fold index | Accuracy | Positive F1 |
| ---: | ---: | ---: |
| 0 | 81.1375% | 81.9821% |
| 1 | 82.0750% | 82.8633% |
| 2 | 80.6000% | 81.5062% |
| 3 | 81.7375% | 82.4462% |
| 4 | 81.1125% | 81.9797% |
| **Mean** | **81.3325%** | **82.1555%** |

Means use the unrounded fold scores. The hyperparameters were fixed. After all folds passed, a fresh pair fitted the entire training partition. Its training matrix held 4,039,655 nonzero entries in 40,000 × 10,000 float64 CSR features.

The [experiment runner](../run_effective_experiment.py) evaluated the final pair on the holdout **once**. The holdout was never used for further model selection. The subsequent bundle reload comparison used training rows exclusively. The resulting [candidate](model-lifecycle.md) remains unapproved.

## What can be reproduced?

The source paths describe the procedure. The result tables were checked against the private run's CV aggregate and fold records, evaluation reports, confusion counts, training receipt and release status. Those generated files stay outside Git. The fit receipt records `dirty: true` at `e1304db8`. The later six-commit history preserved the engineering work, but the original Git revision alone cannot reconstruct the experiment. The later hosted CI commit verifies the software using synthetic fixtures.

These measurements describe one dataset and split. They provide no production drift, latency or probability calibration evidence. Future threshold or model comparisons should use training-only validation and a new independent evaluation set.
