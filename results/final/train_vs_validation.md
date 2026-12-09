# Training vs. held-out results

Each model at its saved threshold (tuned on validation). Held-out = **val** split (run `run_experiments.py --final` for test numbers).

| Model | Threshold | Train accuracy | Val accuracy | Test accuracy | Train recall | Val recall | Gap (train − val accuracy) |
|---|---|---|---|---|---|---|---|
| majority-baseline | 0.500 | 56.8% | 56.7% | n/a | 100.0% | 100.0% | +0.2 pts |
| logistic-regression | 0.026 | 58.1% | 51.0% | n/a | 100.0% | 90.0% | +7.1 pts |
| logistic-regression-ref10 | 0.001 | 58.4% | 51.5% | n/a | 100.0% | 90.0% | +6.9 pts |
| logistic-regression-tiles | 0.281 | 59.2% | 55.4% | n/a | 94.8% | 90.0% | +3.8 pts |
| logistic-regression-cnn | 0.002 | 59.5% | 53.1% | n/a | 100.0% | 90.0% | +6.4 pts |
| knn | 0.000 | 56.8% | 56.7% | n/a | 100.0% | 100.0% | +0.2 pts |
| knn-ref10 | 0.000 | 56.8% | 56.7% | n/a | 100.0% | 100.0% | +0.2 pts |
| knn-tiles | 0.197 | 100.0% | 61.3% | n/a | 100.0% | 90.3% | +38.7 pts |
| knn-cnn | 0.275 | 100.0% | 55.4% | n/a | 100.0% | 90.0% | +44.6 pts |
| svm | 0.543 | 74.3% | 51.0% | n/a | 99.2% | 90.0% | +23.3 pts |
| svm-ref10 | 0.446 | 57.4% | 54.0% | n/a | 100.0% | 90.3% | +3.4 pts |
| svm-tiles | 0.462 | 78.5% | 60.2% | n/a | 97.2% | 90.3% | +18.3 pts |
| svm-cnn | 0.521 | 96.9% | 54.4% | n/a | 99.5% | 90.3% | +42.5 pts |
| random-forest | 0.377 | 100.0% | 52.9% | n/a | 100.0% | 90.3% | +47.0 pts |
| random-forest-ref10 | 0.405 | 100.0% | 53.6% | n/a | 100.0% | 90.3% | +46.4 pts |
| random-forest-tiles | 0.456 | 100.0% | 62.9% | n/a | 100.0% | 90.0% | +37.1 pts |
| random-forest-cnn | 0.525 | 100.0% | 56.1% | n/a | 100.0% | 90.0% | +43.9 pts |
| gradient-boosting | 0.001 | 100.0% | 53.5% | n/a | 100.0% | 90.0% | +46.5 pts |
| gradient-boosting-ref10 | 0.007 | 100.0% | 53.6% | n/a | 100.0% | 90.3% | +46.4 pts |
| gradient-boosting-tiles | 0.157 | 100.0% | 58.8% | n/a | 100.0% | 90.3% | +41.2 pts |
| gradient-boosting-cnn | 0.275 | 100.0% | 54.7% | n/a | 100.0% | 90.3% | +45.3 pts |
| ensemble-vote | 0.263 | 92.3% | 52.6% | n/a | 100.0% | 90.3% | +39.8 pts |
| ensemble-vote-ref10 | 0.250 | 95.3% | 55.6% | n/a | 100.0% | 90.0% | +39.7 pts |
| ensemble-vote-tiles | 0.406 | 99.2% | 63.2% | n/a | 100.0% | 90.0% | +36.0 pts |
| ensemble-vote-cnn | 0.350 | 100.0% | 54.0% | n/a | 100.0% | 90.0% | +46.0 pts |

Largest train-vs-val gap: **random-forest** (+47.0 points). A large gap means the model memorized the training fires; a small gap with low scores means it's too simple to separate smoke from no smoke (underfitting).
