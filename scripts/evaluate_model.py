"""Score a model the official way: shared metrics, test cases, plots, and the results log.

Owner: QA & Evaluation Lead

Two ways to use it:

1) Train + evaluate a model from src/models (logistic-regression, svm, cnn-transfer,
   majority-baseline):
       python scripts/evaluate_model.py --data data/figlib --model logistic-regression --split val

2) Evaluate predictions made elsewhere (e.g. a CNN trained in Colab). Give a CSV with
   columns `path,prob` where path is relative to the dataset folder, as in the index:
       python scripts/evaluate_model.py --data data/figlib --predictions cnn_val.csv \
           --name cnn-transfer --split val

Useful options:
  --tune-recall 0.90    on the val split, also report the threshold that reaches 90% recall
  --threshold 0.37      use a threshold tuned earlier on val (for the final test run)
  --stand-ins           use QA's temporary make_splits / load_image until the Dataset
                        lead's versions are implemented (results are NOT final)
  --split test --final  the one-time final test evaluation (QA only, after results freeze)

Outputs go to results/<model>_<split>/: report.md, confusion matrix, ROC curve,
per-camera and per-time-of-day recall, and predictions.csv. One row per threshold is
appended to results/metrics.csv.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import (  # noqa: E402
    evaluate,
    evaluate_by_group,
    format_report,
    log_results,
    threshold_for_recall,
)
from src.evaluation.plots import (  # noqa: E402
    plot_confusion_matrix,
    plot_group_recall,
    plot_roc_curves,
)
from src.models import ALL_MODELS  # noqa: E402
from src.preprocessing import pipeline  # noqa: E402
from src.preprocessing.index import ImageRecord, build_index, load_index, time_period  # noqa: E402

EARLY_SMOKE_MAX_S = 300
SEED = 450
MODELS = {cls.name: cls for cls in ALL_MODELS}


# ---------------------------------------------------------------------------
# Stand-ins: ONLY used with --stand-ins, until the Dataset lead's code is done.
# ---------------------------------------------------------------------------

def stand_in_splits(event_ids, ratios=pipeline.SPLIT_RATIOS, seed=pipeline.SEED):
    events = sorted(set(event_ids))
    random.Random(seed).shuffle(events)
    n_train = int(len(events) * ratios["train"])
    n_val = int(len(events) * ratios["val"])
    return {"train": events[:n_train], "val": events[n_train:n_train + n_val],
            "test": events[n_train + n_val:]}


def stand_in_load_image(path, size=pipeline.IMAGE_SIZE):
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize(size), dtype=np.float32) / 255.0


def get_splits(event_ids, use_stand_ins: bool) -> dict[str, list[str]]:
    try:
        return pipeline.make_splits(sorted(set(event_ids)))
    except NotImplementedError:
        if not use_stand_ins:
            raise SystemExit("make_splits isn't implemented yet. Re-run with --stand-ins to use "
                             "QA's temporary version (results won't be final).") from None
        print("WARNING: using stand-in make_splits (results are not final)")
        return stand_in_splits(event_ids)


def get_loader(use_stand_ins: bool):
    try:
        pipeline.load_image("__probe__")
    except NotImplementedError:
        if not use_stand_ins:
            raise SystemExit("load_image isn't implemented yet. Re-run with --stand-ins to use "
                             "QA's temporary version (results won't be final).") from None
        print("WARNING: using stand-in load_image (results are not final)")
        return stand_in_load_image
    except Exception:  # noqa: BLE001 - the probe path doesn't exist; that's expected
        pass
    return pipeline.load_image


# ---------------------------------------------------------------------------

def sample(records: list[ImageRecord], n: int, seed: int = SEED) -> list[ImageRecord]:
    if n <= 0 or n >= len(records):
        return list(records)
    return random.Random(seed).sample(records, n)


def load_images(root: Path, records: list[ImageRecord], loader) -> np.ndarray:
    first = loader(root / records[0].path)
    X = np.empty((len(records), *first.shape), dtype=np.float32)
    X[0] = first
    for i, r in enumerate(records[1:], 1):
        X[i] = loader(root / r.path)
        if i % 500 == 0:
            print(f"  loaded {i}/{len(records)} images")
    return X


def read_predictions(path: Path, by_path: dict[str, ImageRecord], allowed: set[str]):
    records, probs, outside = [], [], []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rel = row["path"].replace("\\", "/")
            if rel not in by_path:
                raise SystemExit(f"{path}: '{rel}' is not in the dataset index")
            if rel not in allowed:
                outside.append(rel)
            records.append(by_path[rel])
            probs.append(float(row["prob"]))
    if outside:
        raise SystemExit(f"{len(outside)} predicted images are not in this split, e.g. {outside[0]}. "
                         "Predictions must come from the split you're evaluating.")
    return records, np.array(probs)


def run(args) -> dict:
    root = Path(args.data)
    if args.index and Path(args.index).exists():
        records = load_index(args.index)
    else:
        records, _ = build_index(root)
    if not records:
        raise SystemExit(f"No FIgLib frames found under {root}")

    splits = get_splits([r.event_id for r in records], args.stand_ins)
    split_events = set(splits[args.split])
    split_records = [r for r in records if r.event_id in split_events]
    train_records = [r for r in records if r.event_id in set(splits["train"])]

    # --- get P(smoke) for each evaluated image ---
    if args.predictions:
        name = args.name or Path(args.predictions).stem
        by_path = {r.path: r for r in records}
        eval_records, probs = read_predictions(Path(args.predictions), by_path,
                                               {r.path for r in split_records})
        notes = f"predictions file {Path(args.predictions).name}"
    else:
        name = args.model
        loader = get_loader(args.stand_ins)
        tr = sample(train_records, args.max_train)
        eval_records = sample(split_records, args.max_eval)
        print(f"Loading {len(tr)} train images ...")
        X_tr, y_tr = load_images(root, tr, loader), np.array([r.label for r in tr])
        print(f"Training {name} ...")
        model = MODELS[name]()
        try:
            model.fit(X_tr, y_tr)
        except NotImplementedError as e:
            raise SystemExit(f"{name} isn't implemented yet: {e}") from None
        del X_tr
        print(f"Loading {len(eval_records)} {args.split} images ...")
        X_ev = load_images(root, eval_records, loader)
        probs = np.asarray(model.predict_proba(X_ev), dtype=float).ravel()
        notes = f"trained on {len(tr)} images"

    y = np.array([r.label for r in eval_records])
    if args.stand_ins:
        notes += "; STAND-INS"

    # --- thresholds to report ---
    thresholds = [args.threshold]
    if args.tune_recall:
        if args.split != "val":
            raise SystemExit("--tune-recall only works on the val split. For test, pass the "
                             "threshold you got from val with --threshold.")
        thresholds.append(threshold_for_recall(y, probs, args.tune_recall))

    out_dir = Path(args.out) / f"{name}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "prob", "label"])
        w.writerows((r.path, f"{p:.6f}", r.label) for r, p in zip(eval_records, probs, strict=True))

    report = [f"# {name}: {args.split} results", "",
              f"Images evaluated: {len(y):,} ({int(y.sum()):,} smoke). {notes}.", ""]
    all_results = {}
    for t in thresholds:
        res = evaluate(y, y_prob=probs, threshold=t)
        all_results[t] = res
        label = f"{name} @ threshold {t:.3f}"
        log_results(res, name, args.split, Path(args.out) / "metrics.csv",
                    notes=f"threshold {t:.3f}; {notes}")
        report += [format_report(res, label), ""]
        plot_confusion_matrix(res, label, out_dir / f"confusion_t{t:.2f}.png")

    # --- test cases, at the main threshold ---
    t0 = thresholds[-1]
    preds = (probs >= t0).astype(int)
    overall = all_results[t0]

    early = np.array([0 < r.offset_s <= EARLY_SMOKE_MAX_S for r in eval_records])
    smoke = y == 1
    tc01 = evaluate(y[early], preds[early]) if early.any() else None

    by_camera = evaluate_by_group(y, preds, [r.camera for r in eval_records])
    by_period = evaluate_by_group(y, preds, [time_period(r.local_hour()) for r in eval_records])

    report += [f"## Test cases (threshold {t0:.3f})", "",
               "| Test case | Result |", "|---|---|"]
    if tc01:
        report.append(f"| TC-01 early smoke (≤ {EARLY_SMOKE_MAX_S} s after ignition, "
                      f"{int(early.sum())} frames) | recall {tc01['recall']:.1%} vs "
                      f"{overall['recall']:.1%} overall |")
    else:
        report.append("| TC-01 early smoke | no early-smoke frames in this sample |")
    report.append("| TC-02 clouds / fog / haze | run on the hand-picked set (see docs) |")
    report += ["", "### TC-03: by camera", "| Camera | Images | Recall | Specificity |", "|---|---|---|---|"]
    report += [f"| {g} | {r['n']} | {r['recall']:.1%} | {r['specificity']:.1%} |"
               for g, r in by_camera.items()]
    report += ["", "### TC-04: by time of day",
               "| Period | Images | Recall | Specificity |", "|---|---|---|---|"]
    report += [f"| {g} | {r['n']} | {r['recall']:.1%} | {r['specificity']:.1%} |"
               for g, r in by_period.items()]

    plot_roc_curves({name: (y, probs)}, out_dir / "roc.png", title=f"{name} ROC ({args.split})")
    if smoke.any():
        plot_group_recall(by_camera, out_dir / "recall_by_camera.png",
                          f"{name}: recall by camera", overall["recall"])
        plot_group_recall(by_period, out_dir / "recall_by_time_of_day.png",
                          f"{name}: recall by time of day", overall["recall"])

    (out_dir / "report.md").write_text("\n".join(report).replace("nan%", "n/a") + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nFull report, plots and predictions: {out_dir}")
    return all_results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="FIgLib folder")
    ap.add_argument("--index", default="data/figlib_index.csv", help="index from audit_dataset.py (optional)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", choices=sorted(MODELS), help="model from src/models to train and score")
    src.add_argument("--predictions", help="CSV of path,prob made elsewhere")
    ap.add_argument("--name", help="model name to log (with --predictions)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tune-recall", type=float, metavar="R",
                    help="also report the val threshold that reaches recall R")
    ap.add_argument("--max-train", type=int, default=2000, help="train images to load (0 = all)")
    ap.add_argument("--max-eval", type=int, default=2000, help="eval images to load (0 = all)")
    ap.add_argument("--stand-ins", action="store_true", help="use QA's temporary splits/loader")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    if args.split == "test" and not args.final:
        ap.error("The test set is used once, for final results. Add --final if this is that run.")
    if args.split == "test" and args.stand_ins:
        ap.error("Final test results can't use stand-ins.")
    if args.split == "test":
        args.max_eval = 0  # the final test run always uses the whole test set
    run(args)


if __name__ == "__main__":
    main()
