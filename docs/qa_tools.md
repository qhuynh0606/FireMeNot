# QA Tools: how to audit data and score models

All commands run from the repo root. FIgLib goes in `data/figlib/` (one folder per fire
event). The `data/` folder is gitignored, so nothing you download there gets committed.

## 0. Download the data
FIgLib has 500+ fires (60–90 MB each), so the team uses a fixed subset of 50 (about 4 GB) listed in
`data_manifest.txt` (committed). Everyone downloads the same fires, so splits match.
```bash
python scripts/download_figlib.py            # downloads every sequence in data_manifest.txt
python scripts/download_figlib.py --limit 2  # quick test: just the first two
```
Safe to stop and re-run; finished sequences are skipped. Only JPEGs are kept.
(QA created the manifest once with `--make-manifest 50`. Don't regenerate it.)

## 1. Audit the dataset
```bash
python scripts/audit_dataset.py --data data/figlib --duplicates --check-images 500
```
- Writes `docs/dataset_audit.md`: image and event counts, class balance, early-smoke frames,
  time-of-day spread, duplicates, unreadable files, and (once `make_splits` exists) split
  sizes plus a leakage check.
- Saves `data/figlib_index.csv` (every image's event, camera, time and label), which the
  evaluate script reuses so it doesn't re-scan the folder.
- `--duplicates` hashes every file, so it's slow on the full dataset. Run it once.
- Exit code 0 = PASS, 2 = problems found (listed at the bottom of the report).

## 2. Score a model
```bash
# Train a model from src/models and score it on validation
python scripts/evaluate_model.py --data data/figlib --model logistic-regression --split val

# Also find the threshold that catches 90% of smoke on validation
python scripts/evaluate_model.py --data data/figlib --model svm --split val --tune-recall 0.90

# Score predictions made somewhere else (e.g. a CNN trained in Colab)
python scripts/evaluate_model.py --data data/figlib --predictions cnn_val.csv --name cnn-transfer --split val
```
Model names: `majority-baseline`, `logistic-regression`, `svm`, `cnn-transfer`.

**Predictions CSV format** (for `--predictions`): two columns, `path,prob`. `path` is the
image path relative to `data/figlib/`, exactly as in `data/figlib_index.csv`. `prob` is P(smoke).
Every image must come from the split being evaluated, or the script refuses to run.

Each run writes to `results/<model>_<split>/`:
| File | Use it for |
|---|---|
| `report.md` | Paste into your PR: metrics, confusion matrix, TC-01 / TC-03 / TC-04 |
| `confusion_t*.png` | Confusion matrix (missed smoke highlighted) |
| `roc.png` | ROC curve |
| `recall_by_camera.png`, `recall_by_time_of_day.png` | TC-03 / TC-04 |
| `predictions.csv` | Feeds the comparison chart |

It also appends one row per threshold to `results/metrics.csv`. **Commit that file**: it's
the team's shared results log. The plots stay local (attach them to the PR instead).

**Loading limits:** by default it loads 2,000 training and 2,000 evaluation images, so it
runs on a laptop. Use `--max-train 0 --max-eval 0` to load everything (needs a lot of RAM:
about 0.6 MB per image).

**Before the Dataset lead's code is ready**, add `--stand-ins` to use QA's temporary
`make_splits` and `load_image`. Results are marked `STAND-INS` in the log and don't count.

## 3. Compare all models (for the slides)
```bash
python scripts/compare_models.py --split val
```
Writes `results/comparison_val/`: `comparison.md` (table with pass/fail against the 70% bar),
`model_comparison.png`, and `roc_all.png` with every model on one chart.

## 4. Final test run (QA only, once, after the results freeze)
```bash
python scripts/evaluate_model.py --data data/figlib --model <final-model> --split test --final --threshold <from val>
python scripts/compare_models.py --split test
```
`--split test` refuses to run without `--final`, always uses the whole test set, and can't
use stand-ins.
