# Final results (official)

These are the results used in the final report and presentation. They were copied from the
outputs of the Colab notebook run on **December 6, 2026** (code at commit `aeac5b2`), so they
match what the notebook shows. Nothing here was re-run to produce these files.

**Final model:** `cnn-diff`, a ResNet18 fine-tuned on change images (current frame, change since
5 minutes, change since 10 minutes). It was chosen on the **validation** fires, before the test
set was used.

## Headline numbers

`summary.csv` has every number below with its confusion counts.

| Split | Model | Threshold | Accuracy | Recall | Specificity | Precision | ROC AUC |
|---|---|---|---|---|---|---|---|
| Validation (563 frames, 8 fires) | majority baseline | 0.500 | 56.7% | 100.0% | 0.0% | 56.7% | 0.500 |
| Validation | random forest, tiles | 0.500 | 63.4% | 80.9% | 40.6% | 64.0% | 0.690 |
| Validation | cnn-diff | 0.500 | 66.6% | 62.1% | 72.5% | 74.7% | 0.720 |
| Validation | cnn-diff | 0.066 (tuned) | 60.9% | 90.3% | 22.5% | 60.4% | 0.720 |
| **Test (546 frames, 8 fires)** | majority baseline | 0.500 | 57.9% | 100.0% | 0.0% | 57.9% | 0.500 |
| **Test** | random forest, tiles | 0.456 | 61.2% | 88.0% | 24.3% | 61.5% | 0.619 |
| **Test** | **cnn-diff** | **0.066** | **65.4%** | **80.1%** | **45.2%** | **66.8%** | **0.733** |

No model met the team's target of at least 70% accuracy, recall and specificity on test.

## Files

| File | What it is |
|---|---|
| `summary.csv` | Headline numbers above, with TP / TN / FP / FN |
| `validation_report.md` | All classic models and feature sets on validation, with test cases and time to detection |
| `cnn-diff_validation_report.md` | cnn-diff on validation, at 0.5 and at the tuned threshold |
| `test_report.md` | All classic models on test, scored once at their validation thresholds |
| `cnn-diff_test_report.md` | cnn-diff on test (threshold 0.066), with TC-01, TC-03 and TC-04 |
| `train_vs_validation.md`, `train_vs_test.md` | Training accuracy vs. held-out accuracy (overfitting check) |
| `error_analysis_test.md` | Where the random forest on tiles went wrong on test |
| `dataset_audit.md` | Dataset audit from the same run |
| `eda_summary.md` | Exploratory data analysis summary (counts, time of day, image statistics) |
| [`docs/figures/final/`](../../docs/figures/final/) | Charts used in the report (`val_*`, `test_*`, `train_vs_*`, demo timeline) |
| [`docs/figures/eda/`](../../docs/figures/eda/) | Exploratory plots of the 50-fire dataset |

Images live under `docs/figures/` because the repository's check only allows image files in `docs/`.

## Notes for readers

- **One-time test set.** The test fires were scored once, at thresholds picked on validation.
  Do not re-run the notebook with `RUN_FINAL = True` to "refresh" these numbers.
- **"Best model by ROC AUC: knn" in `test_report.md`** is only the highest test AUC printed by the
  script. It is not our choice of final model. KNN's validation-tuned threshold is 0.000, which
  flags every frame as smoke.
- **cnn-diff varies a little between GPU runs.** The notebook's cnn-diff validation cell was run
  again after the final test and shows ROC AUC 0.732 (tuned threshold 0.027). The run that set the
  test threshold scored 0.720 with a tuned threshold of 0.066, and that run is the one recorded
  here. Jania's own run scored 0.732 as well.
- **The EDA counts include the warm-up frames** (3,930 images in total). The model results leave
  out the first 10 frames of each fire, so train / validation / test are 2,321 / 563 / 546 frames.
- **`results/metrics.csv` rows dated 2026-12-05** come from before the warm-up leak fix (643
  validation frames) and are kept only as history. Use the files in this folder instead.
