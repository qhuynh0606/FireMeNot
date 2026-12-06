"""Run every experiment from the proposal with one command.

Owner: QA & Evaluation Lead (prototype)

    python scripts/run_experiments.py --data data/figlib

What it does (validation split unless --final):
  1. Loads train/val images (resized copies are cached in data/cache, so reruns are fast)
     and turns each into ~360 numerical features.
  2. Trains every model in the proposal: majority baseline, logistic regression, KNN,
     SVM, random forest, gradient boosting, and a soft-vote ensemble.
  3. Scores each with the shared metrics: accuracy, recall, specificity, false negatives,
     confusion matrix, at threshold 0.5 and at a threshold tuned to catch 90% of smoke.
  4. Experiment: augmentation (flip / crop / brightness) on vs off, for every model (TC-05).
  5. Test cases on the best model: early smoke (TC-01), clouds/fog/haze if you give
     --hard-negatives (TC-02), per camera (TC-03), per time of day (TC-04).
  6. Time to detection: replays each validation fire and reports how many minutes after
     smoke appeared the alert fired (2 frames in a row), and pre-fire false alarms.
  7. Saves trained models to models/<name>.joblib (with the tuned threshold) for
     scripts/predict.py, and writes results/experiments_report.md plus charts.

Final test run (QA, once, after the results freeze):
    python scripts/run_experiments.py --data data/figlib --final
  Loads the saved models and scores them on the test split with their saved thresholds.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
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
    plot_model_comparison,
    plot_roc_curves,
)
from src.models import PROPOSAL_MODELS  # noqa: E402
from src.models.base import load_model  # noqa: E402
from src.models.features import (  # noqa: E402
    REFERENCE_GAP_S,
    extract_features,
    reference_indices,
    with_reference,
)
from src.preprocessing.index import ImageRecord, build_index, load_index, time_period  # noqa: E402
from src.preprocessing.pipeline import SEED, augment, load_image, make_splits  # noqa: E402

EARLY_SMOKE_MAX_S = 300
REF_SUFFIX = "-ref10"
TILES_SUFFIX = "-tiles"
CNN_SUFFIX = "-cnn"
FEATURE_SETS = ("basic", "ref10", "tiles", "cnn")
PASS_MIN = 0.70
LOAD_CHUNK = 128


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


def load_features(root: Path, records: list[ImageRecord], cache: str | None,
                  with_augmented: bool = False, label: str = "") -> tuple[np.ndarray, np.ndarray | None]:
    """Load images chunk by chunk and keep only their features (keeps memory low)."""
    rng = np.random.default_rng(SEED)
    feats, aug_feats = [], []
    t0 = time.time()
    for i in range(0, len(records), LOAD_CHUNK):
        chunk = records[i:i + LOAD_CHUNK]
        X = np.stack([load_image(root / r.path, cache_dir=cache) for r in chunk])
        feats.append(extract_features(X))
        if with_augmented:
            aug_feats.append(extract_features(np.stack([augment(x, rng) for x in X])))
        done = min(i + LOAD_CHUNK, len(records))
        print(f"\r  {label}: {done}/{len(records)} images ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    return np.vstack(feats), (np.vstack(aug_feats) if with_augmented else None)


def pct_auc(r) -> str:
    return "n/a" if np.isnan(r["roc_auc"]) else f"{r['roc_auc']:.3f}"


def _tile_job(args):
    from src.models.tiles import cached_sequence_features, history_normalize

    fire_dir, files_and_offsets, cache = args
    raw = cached_sequence_features(Path(fire_dir), files_and_offsets, Path(cache) if cache else None)
    return history_normalize(raw, [o for _, o in files_and_offsets])


def tile_features(root: Path, records: list[ImageRecord], cache: str | None, label: str = "",
                  workers: int = 0) -> np.ndarray:
    """High-resolution tile-change features (src/models/tiles.py), one fire at a time, in parallel."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    from src.models.tiles import MODEL_FEATURE_NAMES

    by_fire: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        by_fire.setdefault(r.event_id, []).append(i)
    jobs = [(str(root / Path(records[idx[0]].path).parent),
             [(Path(records[i].path).name, records[i].offset_s) for i in idx], cache)
            for idx in by_fire.values()]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    F = np.empty((len(records), len(MODEL_FEATURE_NAMES)), dtype=np.float32)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, (idx, feats) in enumerate(zip(by_fire.values(), pool.map(_tile_job, jobs), strict=True), 1):
            F[idx] = feats
            print(f"\r  {label} tiles: {n}/{len(jobs)} fires ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    return F


def sequence_positions(records: list[ImageRecord]) -> dict[str, int]:
    """Each frame's position (0, 1, 2, ...) within its fire sequence, in time order."""
    by_fire: dict[str, list[ImageRecord]] = {}
    for r in records:
        by_fire.setdefault(r.event_id, []).append(r)
    pos = {}
    for rs in by_fire.values():
        for i, r in enumerate(sorted(rs, key=lambda r: r.offset_s)):
            pos[r.path] = i
    return pos


def cnn_features(root: Path, records: list[ImageRecord], cache: str | None, label: str = "",
                 backbone: str = "resnet18") -> np.ndarray:
    """Pretrained-CNN tile features (src/models/cnn_tiles.py), one fire at a time."""
    from src.models import cnn_tiles

    cnn_tiles.require_torch()
    net, device = cnn_tiles.load_backbone(backbone)
    print(f"  CNN: {backbone} on {device.type.upper()}")
    by_fire: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        by_fire.setdefault(r.event_id, []).append(i)
    F = np.empty((len(records), len(cnn_tiles.feature_names(backbone))), dtype=np.float32)
    t0 = time.time()
    for n, idx in enumerate(by_fire.values(), 1):
        fire_dir = root / Path(records[idx[0]].path).parent
        F[idx] = cnn_tiles.cached_sequence_features(
            fire_dir, [(Path(records[i].path).name, records[i].offset_s) for i in idx],
            Path(cache) if cache else None, backbone, device)
        print(f"\r  {label} CNN: {n}/{len(by_fire)} fires ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    return F


def write_predictions(path: Path, records, probs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "prob", "label"])
        w.writerows((r.path, f"{p:.6f}", r.label) for r, p in zip(records, probs, strict=True))


def time_to_detection(records, probs, threshold: float, consecutive: int = 2) -> list[dict]:
    """Replay each fire in time order; alert on `consecutive` frames in a row >= threshold."""
    by_fire: dict[str, list] = {}
    for r, p in zip(records, probs, strict=True):
        by_fire.setdefault(r.event_id, []).append((r.offset_s, p))
    rows = []
    for fire, frames in sorted(by_fire.items()):
        frames.sort()
        run, alert, false_frames = 0, None, 0
        for i, (offset, p) in enumerate(frames):
            flagged = p >= threshold
            false_frames += int(flagged and offset <= 0)
            run = run + 1 if flagged else 0
            if run == consecutive and alert is None:
                alert = frames[i - consecutive + 1][0]
        rows.append({"fire": fire, "alert_offset_s": alert, "false_alarm_frames": false_frames})
    return rows


def ttd_summary(rows) -> dict:
    detected = [r["alert_offset_s"] / 60 for r in rows if r["alert_offset_s"] is not None
                and r["alert_offset_s"] > 0]
    early = sum(1 for r in rows if r["alert_offset_s"] is not None and r["alert_offset_s"] <= 0)
    return {
        "fires": len(rows),
        "detected": len(detected),
        "median_min": float(np.median(detected)) if detected else float("nan"),
        "false_alarm_fires": early,
        "missed": sum(1 for r in rows if r["alert_offset_s"] is None),
    }


def load_hard_negatives(folder: Path, cache) -> tuple[np.ndarray, list[Path]]:
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise SystemExit(f"No images found in --hard-negatives folder {folder}")
    X = np.stack([load_image(p, cache_dir=cache) for p in paths])
    return extract_features(X), paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="FIgLib folder")
    ap.add_argument("--index", default="data/figlib_index.csv")
    ap.add_argument("--cache", default="data/cache", help="resized-image cache ('' to disable)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--only", nargs="*", help="model names to run (default: all proposal models)")
    ap.add_argument("--target-recall", type=float, default=0.90)
    ap.add_argument("--augment", action="store_true", help="train the saved models WITH augmentation")
    ap.add_argument("--skip-augment-experiment", action="store_true")
    ap.add_argument("--feature-sets", default="basic,ref10,tiles",
                    help="comma list of: basic (single image), ref10 (vs. 10 min earlier), tiles "
                         "(high-resolution tile changes), cnn (pretrained CNN on tiles; needs PyTorch). "
                         "Default: basic,ref10,tiles")
    ap.add_argument("--backbone", default="resnet18", help="CNN for --feature-sets cnn: resnet18, "
                    "mobilenet_v3_small (fastest) or efficientnet_b0")
    ap.add_argument("--warmup-frames", type=int, default=10,
                    help="first N frames of each fire are history only (not trained on or scored)")
    ap.add_argument("--workers", type=int, default=0, help="processes for tile features (0 = all CPUs - 1)")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the 'compare with the frame from 10 minutes earlier' experiment")
    ap.add_argument("--hard-negatives", help="folder of no-smoke images with clouds/fog/haze (TC-02)")
    ap.add_argument("--final", action="store_true", help="score saved models on the TEST split (once)")
    args = ap.parse_args(argv)

    root = Path(args.data)
    out = Path(args.out)
    cache = args.cache or None
    split = "test" if args.final else "val"

    records = load_index(args.index) if args.index and Path(args.index).exists() else build_index(root)[0]
    if not records:
        raise SystemExit(f"No FIgLib frames found under {root}")
    splits = make_splits([r.event_id for r in records])
    in_split = {name: set(ev) for name, ev in splits.items()}
    # Features are computed on whole sequences, but the first --warmup-frames of each sequence
    # are only used as history: never trained on or scored. Without this, frames early in a
    # sequence (all "no smoke") have shorter histories than later ones, and models can learn
    # "how far into the sequence" instead of "is there smoke" (a leak we found on real data).
    seq_pos = sequence_positions(records)
    train = [r for r in records if r.event_id in in_split["train"]]
    evalr = [r for r in records if r.event_id in in_split[split]]
    keep_tr = np.array([seq_pos[r.path] >= args.warmup_frames for r in train])
    keep_ev = np.array([seq_pos[r.path] >= args.warmup_frames for r in evalr])
    n_fires = sum(len(v) for v in in_split.values())
    print(f"{len(records):,} images from {n_fires} fires; first {args.warmup_frames} frames of each fire are "
          f"history only. Train: {int(keep_tr.sum()):,} images / {len(in_split['train'])} fires. "
          f"{split.capitalize()}: {int(keep_ev.sum()):,} images / {len(in_split[split])} fires.")

    model_classes = [m for m in PROPOSAL_MODELS if not args.only or m.name in args.only]

    sets = [s.strip() for s in args.feature_sets.split(",") if s.strip()]
    if args.no_reference and "ref10" in sets:
        sets.remove("ref10")
    unknown = set(sets) - set(FEATURE_SETS)
    if unknown or not sets:
        raise SystemExit(f"--feature-sets must be a comma list of {', '.join(FEATURE_SETS)}")

    # ---------- features ----------
    print("Extracting features (first run is slow; later runs use the cache)")
    variants = []
    F_tr = F_tr_aug = F_ev = None
    if "basic" in sets or "ref10" in sets:
        F_ev, _ = load_features(root, evalr, cache, label=split)
        if not args.final:
            need_aug = "basic" in sets and (args.augment or not args.skip_augment_experiment)
            F_tr, F_tr_aug = load_features(root, train, cache, with_augmented=need_aug, label="train")

    # "with reference frame" versions: each frame compared to the same camera 10 minutes earlier
    def ref_feats(F, recs):
        return with_reference(F, reference_indices([r.event_id for r in recs], [r.offset_s for r in recs]))

    if "basic" in sets:
        variants.append(("", F_tr, F_ev))
    if "ref10" in sets:
        F_tr_ref = ref_feats(F_tr, train) if F_tr is not None else None
        variants.append((REF_SUFFIX, F_tr_ref, ref_feats(F_ev, evalr)))
    if "tiles" in sets:
        T_ev = tile_features(root, evalr, cache, split, args.workers)
        T_tr = None if args.final else tile_features(root, train, cache, "train", args.workers)
        variants.append((TILES_SUFFIX, T_tr, T_ev))
    if "cnn" in sets:
        C_ev = cnn_features(root, evalr, cache, split, args.backbone)
        C_tr = None if args.final else cnn_features(root, train, cache, "train", args.backbone)
        variants.append((CNN_SUFFIX, C_tr, C_ev))

    hard = (load_hard_negatives(Path(args.hard_negatives), cache)
            if args.hard_negatives and "basic" in sets else None)

    # drop the warm-up frames now that every feature has been computed with full history
    def keep(a, mask):
        return None if a is None else a[mask]

    variants = [(suf, keep(Ftr, keep_tr), keep(Fev, keep_ev)) for suf, Ftr, Fev in variants]
    F_tr, F_tr_aug, F_ev = keep(F_tr, keep_tr), keep(F_tr_aug, keep_tr), keep(F_ev, keep_ev)
    train = [r for r, k in zip(train, keep_tr, strict=True) if k]
    evalr = [r for r, k in zip(evalr, keep_ev, strict=True) if k]
    y_tr = np.array([r.label for r in train])
    y_ev = np.array([r.label for r in evalr])

    # ---------- train + score ----------
    results, probs_by_model, models, aug_rows, timings = {}, {}, {}, [], {}
    for v, (suffix, Ftr, Fev) in enumerate(variants):
        for cls in model_classes:
            is_baseline = cls.name == "majority-baseline"
            if is_baseline and v > 0:
                continue                      # the baseline only needs to run once
            name = cls.name if is_baseline else cls.name + suffix
            if args.final:
                path = Path(args.models_dir) / f"{name}.joblib"
                if not path.exists():
                    print(f"  {name}: no saved model at {path}, skipping")
                    continue
                model = load_model(path)
                threshold = getattr(model, "threshold_", 0.5)
            else:
                t0 = time.time()
                print(f"Training {name} ...", end=" ", flush=True)
                if args.augment and not suffix and F_tr_aug is not None:
                    model = cls().fit_features(np.vstack([Ftr, F_tr_aug]),
                                               np.concatenate([y_tr, y_tr]))
                else:
                    model = cls().fit_features(Ftr, y_tr)
                model.name = name
                if suffix == REF_SUFFIX and not is_baseline:
                    model.reference_gap_s_ = REFERENCE_GAP_S
                if suffix == TILES_SUFFIX and not is_baseline:
                    model.tile_features_ = True
                if suffix == CNN_SUFFIX and not is_baseline:
                    model.cnn_backbone_ = args.backbone
                timings[name] = time.time() - t0
                print(f"{timings[name]:.1f}s")

            probs = np.asarray(model.predict_proba_features(Fev), dtype=float)
            probs_by_model[name] = probs
            models[name] = model

            if not args.final:
                threshold = (threshold_for_recall(y_ev, probs, args.target_recall)
                             if y_ev.sum() and cls.name != "majority-baseline" else 0.5)
                model.threshold_ = threshold
                model.save(Path(args.models_dir) / f"{name}.joblib")

            res_05 = evaluate(y_ev, y_prob=probs, threshold=0.5)
            res_t = evaluate(y_ev, y_prob=probs, threshold=threshold)
            results[name] = {"0.5": res_05, "tuned": res_t, "threshold": threshold}

            model_dir = out / f"{name}_{split}"
            write_predictions(model_dir / "predictions.csv", evalr, probs)
            note = "run_experiments" + ("; augmented" if args.augment and not suffix else "")
            log_results(res_05, name, split, out / "metrics.csv", notes=f"threshold 0.500; {note}")
            if threshold != 0.5:
                log_results(res_t, name, split, out / "metrics.csv",
                            notes=f"threshold {threshold:.3f}; {note}")
            plot_confusion_matrix(res_t, f"{name} @ {threshold:.2f} ({split})", model_dir / "confusion.png")
            (model_dir / "report.md").write_text(
                format_report(res_05, f"{name} @ 0.500") + "\n\n"
                + format_report(res_t, f"{name} @ {threshold:.3f}"),
                encoding="utf-8")

            # TC-05: augmentation on vs off (single-image models, val only)
            if (not args.final and not suffix and not args.skip_augment_experiment
                    and cls.name != "majority-baseline"):
                other = (cls().fit_features(np.vstack([F_tr, F_tr_aug]), np.concatenate([y_tr, y_tr]))
                         if not args.augment else cls().fit_features(F_tr, y_tr))
                p_other = np.asarray(other.predict_proba_features(F_ev), dtype=float)
                with_aug, without = (probs, p_other) if args.augment else (p_other, probs)
                aug_rows.append((name, evaluate(y_ev, y_prob=without), evaluate(y_ev, y_prob=with_aug)))

    if not results:
        raise SystemExit("No models were run.")

    # ---------- comparison charts ----------
    cmp_dir = out / f"comparison_{split}"
    names = list(results)
    def is_single(n):
        return not n.endswith((REF_SUFFIX, TILES_SUFFIX, CNN_SUFFIX))

    single = [n for n in names if is_single(n)]
    groups = [("", single, "Single-image models"),
              ("_ref10", [n for n in names if n.endswith(REF_SUFFIX)], "With 10-min reference frame"),
              ("_tiles", [n for n in names if n.endswith(TILES_SUFFIX)], "High-resolution tile changes"),
              ("_cnn", [n for n in names if n.endswith(CNN_SUFFIX)], "Pretrained CNN on tiles")]
    for tag, members, label in groups:
        members = [n for n in members if n != "majority-baseline" or tag == ""]
        if not members or (tag == "" and members == ["majority-baseline"] and len(names) > 1):
            continue
        short = {n.removesuffix(REF_SUFFIX).removesuffix(TILES_SUFFIX).removesuffix(CNN_SUFFIX): n
                 for n in members}
        plot_model_comparison({k: results[n]["0.5"] for k, n in short.items()},
                              cmp_dir / f"model_comparison{tag}.png", PASS_MIN,
                              title=f"{label} ({split}, threshold 0.5)")
        plot_model_comparison({k: results[n]["tuned"] for k, n in short.items()},
                              cmp_dir / f"model_comparison{tag}_tuned.png", PASS_MIN,
                              title=f"{label} ({split}, tuned thresholds)")
        plot_roc_curves({n: (y_ev, probs_by_model[n]) for n in members}, cmp_dir / f"roc_all{tag}.png",
                        title=f"ROC curves, {label.lower()} ({split})")

    # ---------- best model + test cases ----------
    candidates = [n for n in names if n != "majority-baseline"] or names
    best = max(candidates, key=lambda n: np.nan_to_num(results[n]["0.5"]["roc_auc"]))
    bt = results[best]["threshold"]
    b_probs = probs_by_model[best]
    b_pred = (b_probs >= bt).astype(int)
    early = np.array([0 < r.offset_s <= EARLY_SMOKE_MAX_S for r in evalr])
    tc01 = evaluate(y_ev[early], b_pred[early]) if early.any() else None
    by_cam = evaluate_by_group(y_ev, b_pred, [r.camera for r in evalr])
    by_time = evaluate_by_group(y_ev, b_pred, [time_period(r.local_hour()) for r in evalr])
    if y_ev.any():
        overall_recall = results[best]["tuned"]["recall"]
        plot_group_recall(by_cam, cmp_dir / "best_recall_by_camera.png", f"{best}: recall by camera",
                          overall_recall)
        plot_group_recall(by_time, cmp_dir / "best_recall_by_time.png", f"{best}: recall by time of day",
                          overall_recall)

    ttd = {n: ttd_summary(time_to_detection(evalr, probs_by_model[n], results[n]["threshold"]))
           for n in names}

    # ---------- report ----------
    L = [f"# FireMeNot experiment results ({split} split)", "",
         f"Train: {len(train):,} images from {len(in_split['train'])} fires. "
         f"{split.capitalize()}: {len(evalr):,} images from {len(in_split[split])} fires "
         f"({int(y_ev.sum()):,} smoke, {int((1 - y_ev).sum()):,} no smoke).", ""]
    if not args.final:
        L += [f"Tuned threshold = highest threshold that still catches {args.target_recall:.0%} of smoke on "
              "validation. Because it is tuned on validation, tuned-threshold numbers here are optimistic; "
              "the test split gives the honest number.", ""]
    L += ["## 1. Model comparison", "",
          "| Model | Threshold | Accuracy | Recall | Specificity | False neg. rate | ROC AUC "
          "| Passes QA (≥70%) |",
          "|---|---|---|---|---|---|---|---|"]
    for n in names:
        for key in ("0.5", "tuned"):
            r = results[n][key]
            t = 0.5 if key == "0.5" else results[n]["threshold"]
            if key == "tuned" and t == 0.5:
                continue
            ok = all(r[k] >= PASS_MIN for k in ("recall", "specificity", "accuracy"))
            auc = "n/a" if np.isnan(r["roc_auc"]) else f"{r['roc_auc']:.3f}"
            L.append(f"| {n} | {t:.3f} | {pct(r['accuracy'])} | {pct(r['recall'])} | "
                     f"{pct(r['specificity'])} | "
                     f"{pct(r['false_negative_rate'])} | {auc} | {'✅' if ok else '❌'} |")
    if timings:
        L += ["", "Training time: " + ", ".join(f"{n} {t:.1f}s" for n, t in timings.items())]
    L += ["", f"**Best model by ROC AUC: {best}** (threshold {bt:.3f})", ""]

    if aug_rows:
        L += ["## 2. Augmentation on vs off (TC-05)", "",
              "| Model | Recall off → on | Specificity off → on | ROC AUC off → on |", "|---|---|---|---|"]
        for n, off, on in aug_rows:
            L.append(f"| {n} | {pct(off['recall'])} → {pct(on['recall'])} | "
                     f"{pct(off['specificity'])} → {pct(on['specificity'])} | "
                     f"{pct_auc(off)} → {pct_auc(on)} |")
        L.append("")

    algos = [c.name for c in model_classes if c.name != "majority-baseline"]
    present = [(tag, suf) for tag, suf in (("single", ""), ("ref10", REF_SUFFIX), ("tiles", TILES_SUFFIX),
                                           ("cnn", CNN_SUFFIX))
               if any(a + suf in results for a in algos)]
    if len(present) > 1:
        L += ["## 3. Feature sets compared (ROC AUC: 0.5 = guessing, 1.0 = perfect)", "",
              "- **single**: ~360 features from one 224×224 image",
              "- **ref10**: single + how they changed since the same camera's frame 10 minutes earlier",
              "- **tiles**: high-resolution (1024×768) tile-by-tile changes vs. 5 and 10 minutes earlier, "
              "measured against the same camera's previous 30 minutes; describes unusual change only, "
              "not the scenery",
              "- **cnn**: a pretrained ImageNet CNN describes each 224×224 tile of a 1344×896 frame; "
              "features are the strongest tile, the tile that changed most since 10 minutes earlier, "
              "and change statistics vs. the camera's previous 10 frames", "",
              "| Model | " + " | ".join(t for t, _ in present) + " |",
              "|---|" + "---|" * len(present)]
        for a in algos:
            cells = [pct_auc(results[a + suf]["0.5"]) if a + suf in results else "n/a" for _, suf in present]
            L.append(f"| {a} | " + " | ".join(cells) + " |")
        L.append("")

    L += [f"## 4. Test cases ({best} @ {bt:.3f})", "", "| Test case | Result |", "|---|---|"]
    if tc01:
        L.append(f"| TC-01 early smoke (≤ {EARLY_SMOKE_MAX_S // 60} min after smoke appears, "
                 f"{int(early.sum())} frames) | recall {pct(tc01['recall'])} vs "
                 f"{pct(results[best]['tuned']['recall'])} overall |")
    if hard is not None:
        hF, hpaths = hard
        singles = [n for n in candidates if is_single(n)] or ["majority-baseline"]
        bs = max(singles, key=lambda n: np.nan_to_num(results[n]["0.5"]["roc_auc"]))
        hp = np.asarray(models[bs].predict_proba_features(hF), dtype=float)
        fp = int((hp >= results[bs]["threshold"]).sum())
        L.append(f"| TC-02 clouds / fog / haze ({len(hpaths)} hand-picked no-smoke images; "
                 f"best single-image model {bs}) | {fp} false alarms ({fp / len(hpaths):.1%}) vs "
                 f"{pct(results[bs]['tuned']['false_positive_rate'])} overall false-alarm rate |")
    else:
        L.append("| TC-02 clouds / fog / haze | not run: pass --hard-negatives FOLDER |")
    L += ["", "TC-03 by camera:", "", "| Camera | Images | Recall | Specificity |", "|---|---|---|---|"]
    L += [f"| {g} | {r['n']} | {pct(r['recall'])} | {pct(r['specificity'])} |" for g, r in by_cam.items()]
    L += ["", "TC-04 by time of day:", "", "| Period | Images | Recall | Specificity |", "|---|---|---|---|"]
    L += [f"| {g} | {r['n']} | {pct(r['recall'])} | {pct(r['specificity'])} |" for g, r in by_time.items()]

    L += ["", "## 5. Time to detection (alert = 2 frames in a row above the model's tuned threshold)", "",
          "| Model | Fires detected | Median minutes after smoke appears "
          "| Alerted before smoke (false alarm) | Never alerted |", "|---|---|---|---|---|"]
    for n in names:
        s = ttd[n]
        med = "n/a" if np.isnan(s["median_min"]) else f"{s['median_min']:.0f} min"
        L.append(f"| {n} | {s['detected']}/{s['fires']} | {med} | {s['false_alarm_fires']} | {s['missed']} |")

    L += ["", "## Charts", "",
          f"In `{cmp_dir}/`: model_comparison[_ref10|_tiles][_tuned].png, roc_all[_ref10|_tiles].png, "
          "best_recall_by_camera.png, best_recall_by_time.png. Each model's confusion matrix is in "
          f"`{out}/<model>_{split}/confusion.png`.", ""]

    report_path = out / ("final_test_report.md" if args.final else "experiments_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L[: L.index(f"**Best model by ROC AUC: {best}** (threshold {bt:.3f})") + 1]))
    print(f"\nFull report: {report_path}")
    if not args.final:
        print(f"Trained models saved in {args.models_dir}/. Try:\n"
              f"  python scripts/predict.py --model {args.models_dir}/{best}.joblib "
              f"--sequence {root}/<a fire folder> --plot timeline.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
