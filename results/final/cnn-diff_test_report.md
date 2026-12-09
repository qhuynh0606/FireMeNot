# cnn-diff: test results

Images evaluated: 546 (316 smoke). predictions file cnn-diff_test_predictions.csv.

### cnn-diff @ threshold 0.066
| Metric | Value |
|---|---|
| Accuracy | 65.4% |
| Recall (smoke caught) | 80.1% |
| Specificity | 45.2% |
| Precision | 66.8% |
| **False negative rate** | **19.9%** |
| ROC AUC | 0.733 |

Confusion matrix (rows = actual, cols = predicted):

| | Pred no smoke | Pred smoke |
|---|---|---|
| **Actual no smoke** | 104 (TN) | 126 (FP) |
| **Actual smoke** | 63 (FN) | 253 (TP) |

## Test cases (threshold 0.066)

| Test case | Result |
|---|---|
| TC-01 early smoke (≤ 300 s after ignition, 39 frames) | recall 64.1% vs 80.1% overall |
| TC-02 clouds / fog / haze | run on the hand-picked set (see docs) |

### TC-03: by camera
| Camera | Images | Recall | Specificity |
|---|---|---|---|
| bm-n-mobo-c | 71 | 0.0% | 100.0% |
| lp-s-mobo | 69 | 100.0% | 36.7% |
| lp-s-mobo-c | 71 | 100.0% | 0.0% |
| lp-w-mobo-m | 52 | 100.0% | 0.0% |
| mw-e-mobo-c | 71 | 85.0% | 100.0% |
| so-n-mobo-c | 71 | 57.5% | 100.0% |
| tp-w-mobo-c | 70 | 100.0% | 0.0% |
| wc-e-mobo-c | 71 | 100.0% | 0.0% |

### TC-04: by time of day
| Period | Images | Recall | Specificity |
|---|---|---|---|
| evening | 133 | 100.0% | 0.0% |
| midday | 341 | 71.6% | 40.8% |
| morning | 72 | 57.5% | 96.9% |
