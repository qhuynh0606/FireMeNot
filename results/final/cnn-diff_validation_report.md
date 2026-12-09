# cnn-diff: val results

Images evaluated: 563 (319 smoke). predictions file cnn-diff_val_predictions.csv.

### cnn-diff @ threshold 0.500
| Metric | Value |
|---|---|
| Accuracy | 66.6% |
| Recall (smoke caught) | 62.1% |
| Specificity | 72.5% |
| Precision | 74.7% |
| **False negative rate** | **37.9%** |
| ROC AUC | 0.720 |

Confusion matrix (rows = actual, cols = predicted):

| | Pred no smoke | Pred smoke |
|---|---|---|
| **Actual no smoke** | 177 (TN) | 67 (FP) |
| **Actual smoke** | 121 (FN) | 198 (TP) |

### cnn-diff @ threshold 0.066
| Metric | Value |
|---|---|
| Accuracy | 60.9% |
| Recall (smoke caught) | 90.3% |
| Specificity | 22.5% |
| Precision | 60.4% |
| **False negative rate** | **9.7%** |
| ROC AUC | 0.720 |

Confusion matrix (rows = actual, cols = predicted):

| | Pred no smoke | Pred smoke |
|---|---|---|
| **Actual no smoke** | 55 (TN) | 189 (FP) |
| **Actual smoke** | 31 (FN) | 288 (TP) |

## Test cases (threshold 0.066)

| Test case | Result |
|---|---|
| TC-01 early smoke (≤ 300 s after ignition, 40 frames) | recall 77.5% vs 90.3% overall |
| TC-02 clouds / fog / haze | run on the hand-picked set (see docs) |

### TC-03: by camera
| Camera | Images | Recall | Specificity |
|---|---|---|---|
| marconi-n-mobo-c | 71 | 100.0% | 0.0% |
| om-w-mobo-c | 140 | 98.7% | 0.0% |
| pi-s-mobo-c | 70 | 100.0% | 3.3% |
| rm-w-mobo-c | 70 | 50.0% | 93.3% |
| smer-tcs9-mobo-c | 71 | 100.0% | 3.2% |
| wilson-e-mobo-c | 70 | 100.0% | 0.0% |
| ws-n-mobo-c | 71 | 75.0% | 80.6% |

### TC-04: by time of day
| Period | Images | Recall | Specificity |
|---|---|---|---|
| evening | 129 | 100.0% | 2.7% |
| midday | 294 | 93.2% | 17.7% |
| morning | 140 | 73.8% | 46.7% |
