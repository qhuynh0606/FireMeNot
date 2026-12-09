# FireMeNot™: Wildfire Smoke Detection System

![tests](../../actions/workflows/tests.yml/badge.svg)

Machine-learning system that analyzes wildfire camera images and predicts whether smoke
is present, along with a confidence score. Built for SDSU CS450.

## Motivation
Wildfires are a recurring hazard in California. Earlier smoke detection means earlier
response. We compare classic ML methods and a CNN to see which detect smoke most
reliably, with special focus on **missed smoke (false negatives)**.

## Dataset
[HPWREN Fire Ignition Library (FIgLib)](https://www.hpwren.ucsd.edu/FIgLib/): about 24,000
images from wildfire cameras across Southern California, covering both smoke and no-smoke
conditions.

> The dataset is **not** stored in this repo. `python scripts/download_figlib.py` downloads
> the team's fixed 50-fire subset (about 4 GB) into `data/figlib/`.
>
> Data courtesy of HPWREN, http://hpwren.ucsd.edu/ (UC San Diego).

## Models
All models use the same ~360 numerical features per image (see `src/models/features.py`).
Each is also trained on three time-based feature sets: `-ref10` (compared with the same camera
10 minutes earlier), `-tiles` (high-resolution tile changes) and `-cnn` (pretrained CNN on tiles).

| Model | Status |
|---|---|
| Majority-class baseline | ✅ |
| Logistic regression | ✅ prototype |
| K-nearest neighbors | ✅ prototype |
| Support vector machine | ✅ prototype |
| Random forest | ✅ prototype |
| Gradient boosting | ✅ prototype |
| Soft-vote ensemble (LR + SVM + RF + GB) | ✅ prototype |
| Pretrained CNN on high-res tiles (`-cnn`, transfer learning) | ✅ prototype (needs PyTorch) |
| Single-image CNN (`cnn-transfer`) | ✅ prototype (needs PyTorch) |
| **Fine-tuned CNN on change images (`cnn-diff`)** | ✅ **final model** (needs PyTorch, see `scripts/train_cnn_diff.py`) |

## Quick start: run the prototype
```bash
pip install -r requirements.txt
python scripts/download_figlib.py                       # ~4 GB, safe to stop and resume
python scripts/run_experiments.py --data data/figlib    # trains + compares every model
python scripts/predict.py --model models/<best>.joblib --sequence data/figlib/<fire> --plot timeline.png
```
Full walkthrough: [`docs/prototype.md`](docs/prototype.md).

## Results
Final results from the Colab run of December 6, 2026. Models were chosen on the 8 validation
fires, and the 8 test fires were scored **once**, at thresholds picked on validation.
Full reports and confusion counts: [`results/final/`](results/final/README.md). Charts and EDA plots:
[`docs/figures/`](docs/figures/).

**Test set (546 frames, 8 fires):**

| Model | Threshold | Accuracy | Recall | Specificity | False negative rate | ROC AUC |
|---|---|---|---|---|---|---|
| Majority baseline | 0.500 | 57.9% | 100.0% | 0.0% | 0.0% | 0.500 |
| Random forest, tiles (best classic model) | 0.456 | 61.2% | 88.0% | 24.3% | 12.0% | 0.619 |
| **cnn-diff (final model)** | **0.066** | **65.4%** | **80.1%** | **45.2%** | **19.9%** | **0.733** |

**Validation set (563 frames, 8 fires, threshold 0.5):**

| Model | Accuracy | Recall | Specificity | False negative rate | ROC AUC |
|---|---|---|---|---|---|
| Majority baseline | 56.7% | 100.0% | 0.0% | 0.0% | 0.500 |
| Random forest, tiles | 63.4% | 80.9% | 40.6% | 19.1% | 0.690 |
| cnn-diff | 66.6% | 62.1% | 72.5% | 37.9% | 0.720 |

No model reached the team's target of 70% accuracy, recall and specificity on test. The main
finding: comparing each frame with earlier frames from the same camera matters far more than
the choice of classifier, and most remaining errors are false alarms.

See [`docs/evaluation_plan.md`](docs/evaluation_plan.md) for how models are evaluated and
[`results/TESTING.md`](results/TESTING.md) for the test-suite results.

## Project structure
```
src/
  preprocessing/   load, resize, normalize, augment, split
  models/          SmokeClassifier interface + each model
  evaluation/      shared metrics + data-quality checks
  app/             single-image prediction + fire-sequence alert replay
scripts/           download, audit, run_experiments, predict, evaluate, compare
tests/             unit + contract tests (run with pytest)
docs/              evaluation plan and project docs
results/           metrics log; final/ = official results and reports
```

## Getting started
```bash
pip install -r requirements.txt
pytest -rs     # the 5 CNN tests skip unless PyTorch is installed (requirements-cnn.txt)
```
See [CONTRIBUTING.md](CONTRIBUTING.md) for workflow and team rules.

## Team
| Name | Role |
|---|---|
| Bobby Bavongkhoun | Project Manager / Repository Coordinator |
| Raphael Mainguy | Dataset & Preprocessing Lead |
| Jania Little | Machine-Learning / Model Lead |
| Fabian Llamas | Software Integration Lead |
| Quoc-Jonathan Huynh | QA & Evaluation Lead |
