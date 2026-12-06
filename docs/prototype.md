# FireMeNot prototype

This prototype implements everything in the project proposal, end to end:

| Proposal item | Where it is |
|---|---|
| Analyze an image and predict smoke / no smoke, **with a confidence score** | `scripts/predict.py`, `src/app/predict.py` |
| HPWREN FIgLib dataset | `scripts/download_figlib.py` (50-fire subset, `data_manifest.txt`) |
| Resize + normalize images | `src/preprocessing/pipeline.py` `load_image` (224×224, values 0–1) |
| Train / validation / test split | `make_splits`: 70/15/15 **by fire**, seed 450 |
| Augmentation (cropping, flipping) | `augment`: flip, crop, brightness; tested on/off as an experiment |
| Convert images to numerical features | `src/models/features.py`: ~360 features per image |
| Logistic regression (baseline) | `src/models/classical.py` |
| K-nearest neighbors | `src/models/classical.py` |
| SVM with a non-linear kernel | `src/models/classical.py` (RBF kernel, calibrated probabilities) |
| Ensembles of decision trees | random forest, gradient boosting, plus a soft-vote ensemble |
| Compare algorithms | `scripts/run_experiments.py` → `results/experiments_report.md` |
| Accuracy, recall, specificity, confusion matrix | `src/evaluation/metrics.py`, every report and chart |
| Focus on false negatives | false negative rate in every table, thresholds tuned for 90% recall, missed smoke highlighted in confusion matrices |
| Test cases on different kinds of images | TC-01 early smoke, TC-02 clouds/fog/haze, TC-03 per camera, TC-04 time of day |
| How factors affect performance | augmentation on/off; single image vs. compared with 10 minutes earlier |

Extra: **time to detection**. Each validation fire is replayed in time order, and the report
shows how many minutes after smoke appeared the alert fired, plus any alarms before the fire.
This is the metric the FIgLib authors used for their SmokeyNet model.

## Run it

```bash
pip install -r requirements.txt

# 1. Data (about 4 GB; safe to stop and re-run)
python scripts/download_figlib.py

# 2. Check the data
python scripts/audit_dataset.py --data data/figlib --check-images 200

# 3. Train and compare every model, run every experiment (~10-20 min the first time;
#    resized images are cached in data/cache so later runs are much faster)
python scripts/run_experiments.py --data data/figlib
#    add --hard-negatives FOLDER for TC-02 (a folder of no-smoke images with clouds/fog/haze)

# 4. Use a trained model
python scripts/predict.py --model models/random-forest.joblib some_image.jpg
python scripts/predict.py --model models/<best model>.joblib \
    --sequence data/figlib/<a fire folder> --plot timeline.png
```

Outputs:
- `results/experiments_report.md`: every table for the slides (comparison, augmentation,
  reference-frame experiment, test cases, time to detection)
- `results/comparison_val/*.png`: comparison bar charts, ROC curves, recall by camera/time
- `results/<model>_val/confusion.png`: each model's confusion matrix
- `models/<model>.joblib`: trained models, each saved with its tuned threshold
- `results/metrics.csv`: one row per run (commit this; it's the shared results log)

## Final results (QA, once, after the results freeze)

```bash
python scripts/run_experiments.py --data data/figlib --final
```
Scores the saved models on the **test** split with the thresholds tuned on validation, and
writes `results/final_test_report.md`. These are the numbers for the final report.

## Three feature sets

- **Single image** (`logistic-regression`, `svm`, ...): ~360 features from one 224×224 photo.
  Works on any image, including one uploaded for the demo.
- **With reference frame** (`...-ref10`): the single-image features plus how they changed since the
  same camera's frame 10 minutes earlier.
- **High-resolution tiles** (`...-tiles`): 1024×768, 16×12 tiles, change vs. 5 and 10 minutes
  earlier, measured against the same camera's previous 10 frames. Describes unusual change only,
  never the scenery. Best so far on the real validation fires (~0.69 ROC AUC, random forest).

- **Pretrained CNN on tiles** (`...-cnn`, transfer learning): a frozen ImageNet ResNet18 describes
  each 224×224 tile of a 1344×896 frame; features are the strongest tile, the tile that changed most
  since 10 minutes earlier, and change statistics vs. the camera's previous 10 frames. Not run by
  default because it needs PyTorch:
  ```bash
  pip install -r requirements-cnn.txt     # CPU version; ~10 min for 50 fires on a fast laptop
  # NVIDIA GPU (much faster): pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  python scripts/run_experiments.py --data data/figlib --feature-sets basic,ref10,tiles,cnn
  ```
  The first run downloads the pretrained weights (~45 MB) and caches every fire's CNN features in
  `data/cache/cnn`, so reruns are fast. `--backbone mobilenet_v3_small` is about 3x faster.

The `-ref10`, `-tiles` and `-cnn` models need a sequence of frames, so use them with `--sequence`.
The first 10 frames of each fire are history only (`--warmup-frames 10`); see "Known limits".

## Older notes: two kinds of models

- **Single image** (`logistic-regression`, `svm`, ...): looks at one photo. Works on any
  image, including one uploaded for the demo.
- **With reference frame** (`...-ref10`): HPWREN cameras don't move, so these also compare the
  photo with the same camera's view from 10 minutes earlier, which highlights what's new in the
  scene (a plume) instead of what the scene always looks like (haze, clouds, terrain). They need
  a sequence of frames, so use them with `--sequence`.

## No data yet? Use the synthetic demo set

```bash
python scripts/make_demo_data.py --out data/demo_figlib
python scripts/run_experiments.py --data data/demo_figlib --index "" --out results_demo --models-dir models_demo
```
These are **computer-drawn fake scenes**, only for checking that the code runs. Never report
their numbers as project results.

## Known limits of the prototype

- **Warm-up leak (found and fixed):** with partial history windows, time-based models learned
  "how far into the sequence" instead of smoke (cross-validated AUC looked ~0.79, real ~0.62–0.66).
  Every fire's first 10 frames are now history only, for every feature set.
- FIgLib labels are tied to time order (everything after a moment is smoke), so any feature that
  drifts over time (sun angle, shadows) can look predictive. Always compare against the
  majority baseline and read the time-to-detection table, not only accuracy.

- Images are shrunk to 224×224, so a plume a few pixels wide in the first minutes can vanish.
  TC-01 (early smoke) measures exactly this.
- Hand-made features can't match a CNN; the CNN (`src/models/cnn.py`) is still a TODO.
- Tuned thresholds are picked on validation, so validation numbers at those thresholds are
  optimistic. The `--final` test run gives the honest numbers.
