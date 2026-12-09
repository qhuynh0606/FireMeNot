# Training vs. held-out results

Each model at its saved threshold (tuned on validation). Held-out = **test** split.

| Model | Threshold | Train accuracy | Val accuracy | Test accuracy | Train recall | Test recall | Gap (train − test accuracy) |
|---|---|---|---|---|---|---|---|
| majority-baseline | 0.500 | 56.8% | 56.7% | 57.9% | 100.0% | 100.0% | -1.0 pts |
| logistic-regression | 0.026 | 58.1% | 51.0% | 53.1% | 100.0% | 52.5% | +5.0 pts |
| logistic-regression-ref10 | 0.001 | 58.4% | 51.5% | 54.4% | 100.0% | 83.9% | +4.0 pts |
| logistic-regression-tiles | 0.281 | 59.2% | 55.4% | 55.5% | 94.8% | 90.8% | +3.7 pts |
| logistic-regression-cnn | 0.002 | 59.5% | 53.1% | 58.4% | 100.0% | 100.0% | +1.1 pts |
| knn | 0.000 | 56.8% | 56.7% | 57.9% | 100.0% | 100.0% | -1.0 pts |
| knn-ref10 | 0.000 | 56.8% | 56.7% | 57.9% | 100.0% | 100.0% | -1.0 pts |
| knn-tiles | 0.197 | 100.0% | 61.3% | 60.3% | 100.0% | 94.0% | +39.7 pts |
| knn-cnn | 0.275 | 100.0% | 55.4% | 51.6% | 100.0% | 76.6% | +48.4 pts |
| svm | 0.543 | 74.3% | 51.0% | 60.6% | 99.2% | 82.6% | +13.7 pts |
| svm-ref10 | 0.446 | 57.4% | 54.0% | 57.3% | 100.0% | 85.4% | +0.1 pts |
| svm-tiles | 0.462 | 78.5% | 60.2% | 57.9% | 97.2% | 88.0% | +20.7 pts |
| svm-cnn | 0.521 | 96.9% | 54.4% | 56.2% | 99.5% | 86.4% | +40.7 pts |
| random-forest | 0.377 | 100.0% | 52.9% | 57.7% | 100.0% | 99.7% | +42.3 pts |
| random-forest-ref10 | 0.405 | 100.0% | 53.6% | 57.9% | 100.0% | 100.0% | +42.1 pts |
| random-forest-tiles | 0.456 | 100.0% | 62.9% | 61.2% | 100.0% | 88.0% | +38.8 pts |
| random-forest-cnn | 0.525 | 100.0% | 56.1% | 57.3% | 100.0% | 89.2% | +42.7 pts |
| gradient-boosting | 0.001 | 100.0% | 53.5% | 57.9% | 100.0% | 100.0% | +42.1 pts |
| gradient-boosting-ref10 | 0.007 | 100.0% | 53.6% | 57.9% | 100.0% | 100.0% | +42.1 pts |
| gradient-boosting-tiles | 0.157 | 100.0% | 58.8% | 60.6% | 100.0% | 92.7% | +39.4 pts |
| gradient-boosting-cnn | 0.275 | 100.0% | 54.7% | 54.6% | 100.0% | 93.0% | +45.4 pts |
| ensemble-vote | 0.263 | 92.3% | 52.6% | 53.5% | 100.0% | 82.6% | +38.9 pts |
| ensemble-vote-ref10 | 0.250 | 95.3% | 55.6% | 57.5% | 100.0% | 90.5% | +37.8 pts |
| ensemble-vote-tiles | 0.406 | 99.2% | 63.2% | 58.8% | 100.0% | 86.7% | +40.4 pts |
| ensemble-vote-cnn | 0.350 | 100.0% | 54.0% | 53.8% | 100.0% | 91.8% | +46.2 pts |

Largest train-vs-test gap: **knn-cnn** (+48.4 points). A large gap means the model memorized the training fires; a small gap with low scores means it's too simple to separate smoke from no smoke (underfitting).
