# FireMeNot experiment results (val split)

Train: 2,321 images from 34 fires. Val: 563 images from 8 fires (319 smoke, 244 no smoke).

Tuned threshold = highest threshold that still catches 90% of smoke on validation. Because it is tuned on validation, tuned-threshold numbers here are optimistic; the test split gives the honest number.

## 1. Model comparison

| Model | Threshold | Accuracy | Recall | Specificity | False neg. rate | ROC AUC | Passes QA (≥70%) |
|---|---|---|---|---|---|---|---|
| majority-baseline | 0.500 | 56.7% | 100.0% | 0.0% | 0.0% | 0.500 | ❌ |
| logistic-regression | 0.500 | 41.9% | 44.8% | 38.1% | 55.2% | 0.441 | ❌ |
| logistic-regression | 0.026 | 51.2% | 90.3% | 0.0% | 9.7% | 0.441 | ❌ |
| knn | 0.500 | 41.2% | 42.3% | 39.8% | 57.7% | 0.385 | ❌ |
| knn | 0.000 | 56.7% | 100.0% | 0.0% | 0.0% | 0.385 | ❌ |
| svm | 0.500 | 56.7% | 100.0% | 0.0% | 0.0% | 0.424 | ❌ |
| svm | 0.543 | 51.2% | 90.3% | 0.0% | 9.7% | 0.424 | ❌ |
| random-forest | 0.500 | 59.5% | 56.4% | 63.5% | 43.6% | 0.623 | ❌ |
| random-forest | 0.377 | 52.9% | 90.3% | 4.1% | 9.7% | 0.623 | ❌ |
| gradient-boosting | 0.500 | 49.2% | 34.8% | 68.0% | 65.2% | 0.480 | ❌ |
| gradient-boosting | 0.001 | 53.6% | 90.3% | 5.7% | 9.7% | 0.480 | ❌ |
| ensemble-vote | 0.500 | 49.6% | 46.4% | 53.7% | 53.6% | 0.470 | ❌ |
| ensemble-vote | 0.263 | 52.6% | 90.3% | 3.3% | 9.7% | 0.470 | ❌ |
| logistic-regression-ref10 | 0.500 | 49.0% | 49.5% | 48.4% | 50.5% | 0.507 | ❌ |
| logistic-regression-ref10 | 0.001 | 51.7% | 90.3% | 1.2% | 9.7% | 0.507 | ❌ |
| knn-ref10 | 0.500 | 49.9% | 45.8% | 55.3% | 54.2% | 0.535 | ❌ |
| knn-ref10 | 0.000 | 56.7% | 100.0% | 0.0% | 0.0% | 0.535 | ❌ |
| svm-ref10 | 0.500 | 51.0% | 70.8% | 25.0% | 29.2% | 0.470 | ❌ |
| svm-ref10 | 0.446 | 54.0% | 90.3% | 6.6% | 9.7% | 0.470 | ❌ |
| random-forest-ref10 | 0.500 | 52.9% | 50.8% | 55.7% | 49.2% | 0.539 | ❌ |
| random-forest-ref10 | 0.405 | 53.6% | 90.3% | 5.7% | 9.7% | 0.539 | ❌ |
| gradient-boosting-ref10 | 0.500 | 52.8% | 47.0% | 60.2% | 53.0% | 0.537 | ❌ |
| gradient-boosting-ref10 | 0.007 | 53.6% | 90.3% | 5.7% | 9.7% | 0.537 | ❌ |
| ensemble-vote-ref10 | 0.500 | 54.4% | 48.9% | 61.5% | 51.1% | 0.525 | ❌ |
| ensemble-vote-ref10 | 0.250 | 55.8% | 90.3% | 10.7% | 9.7% | 0.525 | ❌ |
| logistic-regression-tiles | 0.500 | 56.3% | 54.9% | 58.2% | 45.1% | 0.566 | ❌ |
| logistic-regression-tiles | 0.281 | 55.6% | 90.3% | 10.2% | 9.7% | 0.566 | ❌ |
| knn-tiles | 0.500 | 55.2% | 39.8% | 75.4% | 60.2% | 0.638 | ❌ |
| knn-tiles | 0.197 | 61.3% | 90.3% | 23.4% | 9.7% | 0.638 | ❌ |
| svm-tiles | 0.500 | 60.9% | 80.6% | 35.2% | 19.4% | 0.616 | ❌ |
| svm-tiles | 0.462 | 60.2% | 90.3% | 20.9% | 9.7% | 0.616 | ❌ |
| random-forest-tiles | 0.500 | 63.4% | 80.9% | 40.6% | 19.1% | 0.690 | ❌ |
| random-forest-tiles | 0.456 | 63.1% | 90.3% | 27.5% | 9.7% | 0.690 | ❌ |
| gradient-boosting-tiles | 0.500 | 63.8% | 74.0% | 50.4% | 26.0% | 0.676 | ❌ |
| gradient-boosting-tiles | 0.157 | 58.8% | 90.3% | 17.6% | 9.7% | 0.676 | ❌ |
| ensemble-vote-tiles | 0.500 | 64.5% | 74.6% | 51.2% | 25.4% | 0.667 | ❌ |
| ensemble-vote-tiles | 0.406 | 63.4% | 90.3% | 28.3% | 9.7% | 0.667 | ❌ |
| logistic-regression-cnn | 0.500 | 48.7% | 45.5% | 52.9% | 54.5% | 0.485 | ❌ |
| logistic-regression-cnn | 0.002 | 53.3% | 90.3% | 4.9% | 9.7% | 0.485 | ❌ |
| knn-cnn | 0.500 | 50.8% | 53.9% | 46.7% | 46.1% | 0.492 | ❌ |
| knn-cnn | 0.275 | 55.6% | 90.3% | 10.2% | 9.7% | 0.492 | ❌ |
| svm-cnn | 0.500 | 54.7% | 96.2% | 0.4% | 3.8% | 0.486 | ❌ |
| svm-cnn | 0.521 | 54.4% | 90.3% | 7.4% | 9.7% | 0.486 | ❌ |
| random-forest-cnn | 0.500 | 56.3% | 97.2% | 2.9% | 2.8% | 0.500 | ❌ |
| random-forest-cnn | 0.525 | 56.3% | 90.3% | 11.9% | 9.7% | 0.500 | ❌ |
| gradient-boosting-cnn | 0.500 | 52.8% | 74.3% | 24.6% | 25.7% | 0.534 | ❌ |
| gradient-boosting-cnn | 0.275 | 54.7% | 90.3% | 8.2% | 9.7% | 0.534 | ❌ |
| ensemble-vote-cnn | 0.500 | 52.6% | 63.9% | 37.7% | 36.1% | 0.506 | ❌ |
| ensemble-vote-cnn | 0.350 | 54.2% | 90.3% | 7.0% | 9.7% | 0.506 | ❌ |

Training time: majority-baseline 0.0s, logistic-regression 1.0s, knn 0.4s, svm 4.5s, random-forest 10.5s, gradient-boosting 13.2s, ensemble-vote 28.0s, logistic-regression-ref10 0.8s, knn-ref10 0.1s, svm-ref10 7.5s, random-forest-ref10 13.2s, gradient-boosting-ref10 27.7s, ensemble-vote-ref10 49.8s, logistic-regression-tiles 0.0s, knn-tiles 0.0s, svm-tiles 1.8s, random-forest-tiles 6.0s, gradient-boosting-tiles 3.1s, ensemble-vote-tiles 10.9s, logistic-regression-cnn 0.5s, knn-cnn 0.2s, svm-cnn 11.0s, random-forest-cnn 19.2s, gradient-boosting-cnn 40.9s, ensemble-vote-cnn 75.0s

**Best model by ROC AUC: random-forest-tiles** (threshold 0.456)

## 2. Augmentation on vs off (TC-05)

| Model | Recall off → on | Specificity off → on | ROC AUC off → on |
|---|---|---|---|
| logistic-regression | 44.8% → 45.1% | 38.1% → 50.4% | 0.441 → 0.496 |
| knn | 42.3% → 52.7% | 39.8% → 36.5% | 0.385 → 0.478 |
| svm | 100.0% → 49.8% | 0.0% → 39.8% | 0.424 → 0.485 |
| random-forest | 56.4% → 56.4% | 63.5% → 37.3% | 0.623 → 0.473 |
| gradient-boosting | 34.8% → 30.7% | 68.0% → 72.1% | 0.480 → 0.511 |
| ensemble-vote | 46.4% → 45.5% | 53.7% → 59.0% | 0.470 → 0.501 |

## 3. Feature sets compared (ROC AUC: 0.5 = guessing, 1.0 = perfect)

- **single**: ~360 features from one 224×224 image
- **ref10**: single + how they changed since the same camera's frame 10 minutes earlier
- **tiles**: high-resolution (1024×768) tile-by-tile changes vs. 5 and 10 minutes earlier, measured against the same camera's previous 30 minutes; describes unusual change only, not the scenery
- **cnn**: a pretrained ImageNet CNN describes each 224×224 tile of a 1344×896 frame; features are the strongest tile, the tile that changed most since 10 minutes earlier, and change statistics vs. the camera's previous 10 frames

| Model | single | ref10 | tiles | cnn |
|---|---|---|---|---|
| logistic-regression | 0.441 | 0.507 | 0.566 | 0.485 |
| knn | 0.385 | 0.535 | 0.638 | 0.492 |
| svm | 0.424 | 0.470 | 0.616 | 0.486 |
| random-forest | 0.623 | 0.539 | 0.690 | 0.500 |
| gradient-boosting | 0.480 | 0.537 | 0.676 | 0.534 |
| ensemble-vote | 0.470 | 0.525 | 0.667 | 0.506 |

## 4. Test cases (random-forest-tiles @ 0.456)

| Test case | Result |
|---|---|
| TC-01 early smoke (≤ 5 min after smoke appears, 40 frames) | recall 97.5% vs 90.3% overall |
| TC-02 clouds / fog / haze | not run: pass --hard-negatives FOLDER |

TC-03 by camera:

| Camera | Images | Recall | Specificity |
|---|---|---|---|
| marconi-n-mobo-c | 71 | 82.5% | 25.8% |
| om-w-mobo-c | 140 | 87.3% | 27.9% |
| pi-s-mobo-c | 70 | 92.5% | 26.7% |
| rm-w-mobo-c | 70 | 100.0% | 13.3% |
| smer-tcs9-mobo-c | 71 | 90.0% | 35.5% |
| wilson-e-mobo-c | 70 | 85.0% | 40.0% |
| ws-n-mobo-c | 71 | 97.5% | 22.6% |

TC-04 by time of day:

| Period | Images | Recall | Specificity |
|---|---|---|---|
| evening | 129 | 87.0% | 32.4% |
| midday | 294 | 88.4% | 31.3% |
| morning | 140 | 97.5% | 15.0% |

## 5. Time to detection (alert = 2 frames in a row above the model's tuned threshold)

| Model | Fires detected | Median minutes after smoke appears | Alerted before smoke (false alarm) | Never alerted |
|---|---|---|---|---|
| majority-baseline | 0/8 | n/a | 8 | 0 |
| logistic-regression | 0/8 | n/a | 8 | 0 |
| knn | 0/8 | n/a | 8 | 0 |
| svm | 0/8 | n/a | 8 | 0 |
| random-forest | 0/8 | n/a | 8 | 0 |
| gradient-boosting | 0/8 | n/a | 8 | 0 |
| ensemble-vote | 0/8 | n/a | 8 | 0 |
| logistic-regression-ref10 | 0/8 | n/a | 8 | 0 |
| knn-ref10 | 0/8 | n/a | 8 | 0 |
| svm-ref10 | 0/8 | n/a | 8 | 0 |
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

In `results/comparison_val/`: model_comparison[_ref10|_tiles][_tuned].png, roc_all[_ref10|_tiles].png, best_recall_by_camera.png, best_recall_by_time.png. Each model's confusion matrix is in `results/<model>_val/confusion.png`.
