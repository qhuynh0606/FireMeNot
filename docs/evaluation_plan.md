# FireMeNot Evaluation Plan

**Owner:** QA & Evaluation Lead (Quoc-Jonathan Huynh)
**Status:** Final. These standards are locked for the rest of the project.

## 1. Goal
Measure how accurately each model separates **smoke** from **no-smoke** images, with
particular attention to **missed smoke (false negatives)**. A missed detection means a
delayed wildfire response; a false alarm only costs someone a second look.

## 2. Shared rules
Every part of the codebase follows these. Changing one requires telling the whole team first.

| Rule | Standard |
|---|---|
| Labels | `1 = smoke`, `0 = no smoke` |
| Images | 224×224 RGB, `float32`, values in `[0, 1]` |
| Split | 70 / 15 / 15 (train / val / test), **by fire event**, seed `450` |
| Model interface | Subclass `SmokeClassifier`; `predict_proba(X)` returns a 1-D array of P(smoke) |
| Scoring | `src/evaluation/metrics.py` only. No hand-calculated numbers in reports or slides |
| Results log | Every reported run is logged with `log_results(...)` to `results/metrics.csv` |
| Repo hygiene | No images, datasets, or model weights committed (CI enforces this) |

## 3. Data splits
| Split | Share | Used for |
|---|---|---|
| Train | 70% | Fitting models |
| Validation | 15% | Comparing models, tuning hyperparameters and thresholds |
| Test | 15% | **Final results only.** Each final model is evaluated on it once |

- Splits are made **by fire event**, not by frame. FIgLib frames from the same fire are
  nearly identical, so splitting by frame leaks test data into training and inflates scores.
- Leakage is checked automatically by `check_split_leakage()` and `test_splits_contract`.

## 4. Metrics
All computed by `evaluate()` in `src/evaluation/metrics.py`.

| Metric | Formula | What it tells us |
|---|---|---|
| Accuracy | (TP + TN) / all | Overall correctness |
| **Recall** | TP / (TP + FN) | Share of smoke images caught |
| Specificity | TN / (TN + FP) | Share of clear images correctly left alone |
| Precision | TP / (TP + FP) | How trustworthy an alert is |
| **False negative rate** | FN / (TP + FN) | Primary risk metric: smoke we missed |
| ROC AUC | | Ranking quality, independent of threshold |
| Confusion matrix | | Required in every model report |

## 5. Models compared
1. Majority-class baseline (the floor every model must beat)
2. Logistic regression (baseline)
3. Support vector machine
4. CNN / transfer learning

## 6. Decision threshold
Each model is reported at two thresholds:
- **0.5** (default)
- **Tuned for 90% recall on validation**, using `threshold_for_recall(y_val, p_val, target_recall=0.90)`.
  The same threshold is then applied to the test set, never re-tuned on it.

## 7. Acceptance criteria (what passes QA)
| # | Criterion | Applies to |
|---|---|---|
| AC-1 | Beats the majority baseline on validation accuracy | Every model |
| AC-2 | Recall **≥ 70%** on the test set | Final model |
| AC-3 | Specificity **≥ 70%** on the test set | Final model |
| AC-4 | Accuracy **≥ 70%** on the test set | Final model |
| AC-5 | Zero fire events shared across train / val / test | Dataset |
| AC-6 | Zero duplicate images | Dataset |
| AC-7 | All contract tests pass and CI is green on `main` | Codebase |

For context: SmokeyNet, a UCSD research model trained on FIgLib using image sequences,
reported 83% accuracy and an F1 of 0.82. A single-image model reaching 70% or more is a
solid result for this project.

## 8. Test cases
| ID | Condition | How it's measured | Reported as |
|---|---|---|---|
| TC-01 | Early, faint smoke | Recall on smoke frames 1–300 s after ignition (filename offset `+00001` to `+00300`) | Recall, compared to overall recall |
| TC-02 | Clouds, fog, haze | False positive rate on a hand-picked set of no-smoke frames with clouds/fog/haze | FPR, compared to overall FPR |
| TC-03 | Different camera sites | Metrics broken down by camera / fire event location | Table, one row per site |
| TC-04 | Time of day | Metrics split into morning / midday / evening using the frame's Unix timestamp | Table, one row per period |
| TC-05 | Augmentation on vs. off | Same model trained both ways, compared on validation | Side-by-side metrics |

TC-01 and TC-02 are required. TC-03 through TC-05 are run if time allows before the
results freeze.

## 9. Reporting results
- Model PRs include validation results using the PR template table (paste `format_report(...)`).
- Test-set numbers are produced **once**, by QA, after the results freeze.
- Final report and slides use only numbers from `results/metrics.csv`.

## 10. Review process
- All changes go through a pull request; no direct pushes to `main`.
- A PR merges when CI is green and it has 1 approving review.
- QA reviews PRs within 48 hours.
- Defects are filed with the **Defect** issue template.

## 11. Schedule
| Milestone | Date |
|---|---|
| Everyone has at least 1 commit; working prototype | Friday, Dec 4 |
| Models trained, validation results logged | Monday, Dec 7 |
| Results freeze; final test-set evaluation (QA) | Tuesday, Dec 8 |
| Final presentation | Thursday, Dec 10 |
