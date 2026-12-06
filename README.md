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

## Quick start: run the prototype
```bash
pip install -r requirements.txt
python scripts/download_figlib.py                       # ~4 GB, safe to stop and resume
python scripts/run_experiments.py --data data/figlib    # trains + compares every model
python scripts/predict.py --model models/<best>.joblib --sequence data/figlib/<fire> --plot timeline.png
```
Full walkthrough: [`docs/prototype.md`](docs/prototype.md).

## Results
*Validation results will be filled in from `results/metrics.csv`.*

| Model | Accuracy | Recall | Specificity | False negative rate |
|---|---|---|---|---|
| | | | | |

See [`docs/evaluation_plan.md`](docs/evaluation_plan.md) for how models are evaluated.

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
results/           shared metrics table
```

## Getting started
```bash
pip install -r requirements.txt
pytest -rs     # skipped tests = work still to be done
```
See [CONTRIBUTING.md](CONTRIBUTING.md) for workflow and team rules.

## Team
| Name | Role |
|---|---|
| | Project Manager / Repository Coordinator |
| | Dataset & Preprocessing Lead |
| Jania Little | Machine-Learning / Model Lead |
| Fabian Llamas | Software Integration Lead |
| Quoc-Jonathan Huynh | QA & Evaluation Lead |
