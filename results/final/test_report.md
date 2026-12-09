# FireMeNot experiment results (test split)

Train: 2,321 images from 34 fires. Test: 546 images from 8 fires (316 smoke, 230 no smoke).

## 1. Model comparison

| Model | Threshold | Accuracy | Recall | Specificity | False neg. rate | ROC AUC | Passes QA (≥70%) |
|---|---|---|---|---|---|---|---|
| majority-baseline | 0.500 | 57.9% | 100.0% | 0.0% | 0.0% | 0.500 | ❌ |
| logistic-regression | 0.500 | 51.6% | 49.4% | 54.8% | 50.6% | 0.607 | ❌ |
| logistic-regression | 0.026 | 53.1% | 52.5% | 53.9% | 47.5% | 0.607 | ❌ |
| knn | 0.500 | 64.1% | 68.4% | 58.3% | 31.6% | 0.725 | ❌ |
| knn | 0.000 | 57.9% | 100.0% | 0.0% | 0.0% | 0.725 | ❌ |
| svm | 0.500 | 57.9% | 100.0% | 0.0% | 0.0% | 0.639 | ❌ |
| svm | 0.543 | 60.6% | 82.6% | 30.4% | 17.4% | 0.639 | ❌ |
| random-forest | 0.500 | 60.1% | 73.4% | 41.7% | 26.6% | 0.657 | ❌ |
| random-forest | 0.377 | 57.7% | 99.7% | 0.0% | 0.3% | 0.657 | ❌ |
| gradient-boosting | 0.500 | 62.5% | 69.9% | 52.2% | 30.1% | 0.604 | ❌ |
| gradient-boosting | 0.001 | 57.9% | 100.0% | 0.0% | 0.0% | 0.604 | ❌ |
| ensemble-vote | 0.500 | 57.0% | 58.2% | 55.2% | 41.8% | 0.588 | ❌ |
| ensemble-vote | 0.263 | 53.5% | 82.6% | 13.5% | 17.4% | 0.588 | ❌ |
| logistic-regression-ref10 | 0.500 | 50.9% | 43.7% | 60.9% | 56.3% | 0.506 | ❌ |
| logistic-regression-ref10 | 0.001 | 54.4% | 83.9% | 13.9% | 16.1% | 0.506 | ❌ |
| knn-ref10 | 0.500 | 49.3% | 40.8% | 60.9% | 59.2% | 0.560 | ❌ |
| knn-ref10 | 0.000 | 57.9% | 100.0% | 0.0% | 0.0% | 0.560 | ❌ |
| svm-ref10 | 0.500 | 61.4% | 70.3% | 49.1% | 29.7% | 0.570 | ❌ |
| svm-ref10 | 0.446 | 57.3% | 85.4% | 18.7% | 14.6% | 0.570 | ❌ |
| random-forest-ref10 | 0.500 | 63.6% | 77.2% | 44.8% | 22.8% | 0.653 | ❌ |
| random-forest-ref10 | 0.405 | 57.9% | 100.0% | 0.0% | 0.0% | 0.653 | ❌ |
| gradient-boosting-ref10 | 0.500 | 53.5% | 48.7% | 60.0% | 51.3% | 0.550 | ❌ |
| gradient-boosting-ref10 | 0.007 | 57.9% | 100.0% | 0.0% | 0.0% | 0.550 | ❌ |
| ensemble-vote-ref10 | 0.500 | 57.1% | 54.1% | 61.3% | 45.9% | 0.553 | ❌ |
| ensemble-vote-ref10 | 0.250 | 57.5% | 90.5% | 12.2% | 9.5% | 0.553 | ❌ |
| logistic-regression-tiles | 0.500 | 50.9% | 51.3% | 50.4% | 48.7% | 0.503 | ❌ |
| logistic-regression-tiles | 0.281 | 55.5% | 90.8% | 7.0% | 9.2% | 0.503 | ❌ |
| knn-tiles | 0.500 | 52.6% | 41.5% | 67.8% | 58.5% | 0.573 | ❌ |
| knn-tiles | 0.197 | 60.3% | 94.0% | 13.9% | 6.0% | 0.573 | ❌ |
| svm-tiles | 0.500 | 55.7% | 77.5% | 25.7% | 22.5% | 0.550 | ❌ |
| svm-tiles | 0.462 | 57.9% | 88.0% | 16.5% | 12.0% | 0.550 | ❌ |
| random-forest-tiles | 0.500 | 58.6% | 78.2% | 31.7% | 21.8% | 0.619 | ❌ |
| random-forest-tiles | 0.456 | 61.2% | 88.0% | 24.3% | 12.0% | 0.619 | ❌ |
| gradient-boosting-tiles | 0.500 | 58.6% | 69.3% | 43.9% | 30.7% | 0.602 | ❌ |
| gradient-boosting-tiles | 0.157 | 60.6% | 92.7% | 16.5% | 7.3% | 0.602 | ❌ |
| ensemble-vote-tiles | 0.500 | 57.1% | 70.3% | 39.1% | 29.7% | 0.586 | ❌ |
| ensemble-vote-tiles | 0.406 | 58.8% | 86.7% | 20.4% | 13.3% | 0.586 | ❌ |
| logistic-regression-cnn | 0.500 | 44.9% | 58.2% | 26.5% | 41.8% | 0.439 | ❌ |
| logistic-regression-cnn | 0.002 | 58.4% | 100.0% | 1.3% | 0.0% | 0.439 | ❌ |
| knn-cnn | 0.500 | 48.2% | 41.5% | 57.4% | 58.5% | 0.470 | ❌ |
| knn-cnn | 0.275 | 51.6% | 76.6% | 17.4% | 23.4% | 0.470 | ❌ |
| svm-cnn | 0.500 | 57.0% | 93.7% | 6.5% | 6.3% | 0.476 | ❌ |
| svm-cnn | 0.521 | 56.2% | 86.4% | 14.8% | 13.6% | 0.476 | ❌ |
| random-forest-cnn | 0.500 | 57.9% | 98.4% | 2.2% | 1.6% | 0.541 | ❌ |
| random-forest-cnn | 0.525 | 57.3% | 89.2% | 13.5% | 10.8% | 0.541 | ❌ |
| gradient-boosting-cnn | 0.500 | 53.1% | 87.3% | 6.1% | 12.7% | 0.469 | ❌ |
| gradient-boosting-cnn | 0.275 | 54.6% | 93.0% | 1.7% | 7.0% | 0.469 | ❌ |
| ensemble-vote-cnn | 0.500 | 51.1% | 79.4% | 12.2% | 20.6% | 0.442 | ❌ |
| ensemble-vote-cnn | 0.350 | 53.8% | 91.8% | 1.7% | 8.2% | 0.442 | ❌ |

**Best model by ROC AUC: knn** (threshold 0.000)

## 3. Feature sets compared (ROC AUC: 0.5 = guessing, 1.0 = perfect)

- **single**: ~360 features from one 224×224 image
- **ref10**: single + how they changed since the same camera's frame 10 minutes earlier
- **tiles**: high-resolution (1024×768) tile-by-tile changes vs. 5 and 10 minutes earlier, measured against the same camera's previous 30 minutes; describes unusual change only, not the scenery
- **cnn**: a pretrained ImageNet CNN describes each 224×224 tile of a 1344×896 frame; features are the strongest tile, the tile that changed most since 10 minutes earlier, and change statistics vs. the camera's previous 10 frames

| Model | single | ref10 | tiles | cnn |
|---|---|---|---|---|
| logistic-regression | 0.607 | 0.506 | 0.503 | 0.439 |
| knn | 0.725 | 0.560 | 0.573 | 0.470 |
| svm | 0.639 | 0.570 | 0.550 | 0.476 |
| random-forest | 0.657 | 0.653 | 0.619 | 0.541 |
| gradient-boosting | 0.604 | 0.550 | 0.602 | 0.469 |
| ensemble-vote | 0.588 | 0.553 | 0.586 | 0.442 |

## 4. Test cases (knn @ 0.000)

| Test case | Result |
|---|---|
| TC-01 early smoke (≤ 5 min after smoke appears, 39 frames) | recall 100.0% vs 100.0% overall |
| TC-02 clouds / fog / haze | not run: pass --hard-negatives FOLDER |

TC-03 by camera:

| Camera | Images | Recall | Specificity |
|---|---|---|---|
| bm-n-mobo-c | 71 | 100.0% | 0.0% |
| lp-s-mobo | 69 | 100.0% | 0.0% |
| lp-s-mobo-c | 71 | 100.0% | 0.0% |
| lp-w-mobo-m | 52 | 100.0% | 0.0% |
| mw-e-mobo-c | 71 | 100.0% | 0.0% |
| so-n-mobo-c | 71 | 100.0% | 0.0% |
| tp-w-mobo-c | 70 | 100.0% | 0.0% |
| wc-e-mobo-c | 71 | 100.0% | 0.0% |

TC-04 by time of day:

| Period | Images | Recall | Specificity |
|---|---|---|---|
| evening | 133 | 100.0% | 0.0% |
| midday | 341 | 100.0% | 0.0% |
| morning | 72 | 100.0% | 0.0% |

## 5. Time to detection (alert = 2 frames in a row above the model's tuned threshold)

| Model | Fires detected | Median minutes after smoke appears | Alerted before smoke (false alarm) | Never alerted |
|---|---|---|---|---|
| majority-baseline | 0/8 | n/a | 8 | 0 |
| logistic-regression | 1/8 | 18 min | 4 | 3 |
| knn | 0/8 | n/a | 8 | 0 |
| svm | 1/8 | 6 min | 6 | 1 |
| random-forest | 0/8 | n/a | 8 | 0 |
| gradient-boosting | 0/8 | n/a | 8 | 0 |
| ensemble-vote | 0/8 | n/a | 7 | 1 |
| logistic-regression-ref10 | 0/8 | n/a | 8 | 0 |
| knn-ref10 | 0/8 | n/a | 8 | 0 |
| svm-ref10 | 0/8 | n/a | 7 | 1 |
| random-forest-ref10 | 0/8 | n/a | 8 | 0 |
| gradient-boosting-ref10 | 0/8 | n/a | 8 | 0 |
| ensemble-vote-ref10 | 0/8 | n/a | 8 | 0 |
| logistic-regression-tiles | 0/8 | n/a | 8 | 0 |
| knn-tiles | 0/8 | n/a | 8 | 0 |
| svm-tiles | 0/8 | n/a | 8 | 0 |
| random-forest-tiles | 0/8 | n/a | 8 | 0 |
| gradient-boosting-tiles | 0/8 | n/a | 8 | 0 |
| ensemble-vote-tiles | 0/8 | n/a | 8 | 0 |
| logistic-regression-cnn | 0/8 | n/a | 8 | 0 |
| knn-cnn | 0/8 | n/a | 8 | 0 |
| svm-cnn | 0/8 | n/a | 8 | 0 |
| random-forest-cnn | 0/8 | n/a | 8 | 0 |
| gradient-boosting-cnn | 0/8 | n/a | 8 | 0 |
| ensemble-vote-cnn | 0/8 | n/a | 8 | 0 |

## Charts

In `results/comparison_test/`: model_comparison[_ref10|_tiles][_tuned].png, roc_all[_ref10|_tiles].png, best_recall_by_camera.png, best_recall_by_time.png. Each model's confusion matrix is in `results/<model>_test/confusion.png`.
