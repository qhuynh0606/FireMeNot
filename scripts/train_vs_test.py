"""Training-set results next to validation / test results, for the final report.

Owner: QA & Evaluation Lead

The report asks for "results of both training and testing sets". A model that scores much
higher on training images than on unseen ones is memorizing (overfitting).

Run after scripts/run_experiments.py has saved models (and, for test numbers, after the
one-time `run_experiments.py --final`):

    python scripts/train_vs_test.py --data data/figlib

Scores every saved model on the TRAINING images at its saved threshold, and reads the
validation / test predictions that run_experiments.py already wrote (it never re-scores
the test set). Writes results/train_vs_test.md and results/train_vs_test.png.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.run_experiments import (  # noqa: E402
    CNN_SUFFIX,
    REF_SUFFIX,
    TILES_SUFFIX,
    cnn_features,
    load_features,
    sequence_positions,
    tile_features,
)
from src.evaluation.metrics import evaluate  # noqa: E402
from src.evaluation.plots import CLEAR_COLOR, SMOKE_COLOR, _save  # noqa: E402
from src.models import PROPOSAL_MODELS  # noqa: E402
from src.models.base import load_model  # noqa: E402
from src.models.features import reference_indices, with_reference  # noqa: E402
from src.preprocessing.index import build_index, load_index  # noqa: E402
from src.preprocessing.pipeline import make_splits  # noqa: E402


def read_predictions(path: Path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r["label"]) for r in rows]), np.array([float(r["prob"]) for r in rows])


def pct(x) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{x:.1%}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--index", default="data/figlib_index.csv")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--results", default="results")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--warmup-frames", type=int, default=10, help="must match run_experiments.py")
    args = ap.parse_args(argv)

    root, res_dir, mdir = Path(args.data), Path(args.results), Path(args.models_dir)
    names = []
    for cls in PROPOSAL_MODELS:
        for name in (cls.name, cls.name + REF_SUFFIX, cls.name + TILES_SUFFIX, cls.name + CNN_SUFFIX):
            if (mdir / f"{name}.joblib").exists():
                names.append(name)
    if not names:
        raise SystemExit(f"No saved models in {mdir}. Run scripts/run_experiments.py first.")

    records = load_index(args.index) if args.index and Path(args.index).exists() else build_index(root)[0]
    train_events = set(make_splits([r.event_id for r in records])["train"])
    train = [r for r in records if r.event_id in train_events]
    pos = sequence_positions(records)
    keep = np.array([pos[r.path] >= args.warmup_frames for r in train])
    print(f"Scoring {len(names)} saved models on {len(train):,} training images")
    F_tr = F_tr_ref = T_tr = None
    C_tr: dict[str, np.ndarray] = {}
    if any(not n.endswith((TILES_SUFFIX, CNN_SUFFIX)) for n in names):
        F_tr, _ = load_features(root, train, args.cache or None, label="train")
        ref_idx = reference_indices([r.event_id for r in train], [r.offset_s for r in train])
        F_tr_ref = with_reference(F_tr, ref_idx)
    if any(n.endswith(TILES_SUFFIX) for n in names):
        T_tr = tile_features(root, train, args.cache or None, "train")[keep]
    if F_tr is not None:
        F_tr, F_tr_ref = F_tr[keep], F_tr_ref[keep]
    for n in names:
        if n.endswith(CNN_SUFFIX):
            bb = getattr(load_model(mdir / f"{n}.joblib"), "cnn_backbone_", "resnet18")
            if bb not in C_tr:
                C_tr[bb] = cnn_features(root, train, args.cache or None, "train", bb)[keep]
    y_tr = np.array([r.label for r, k in zip(train, keep, strict=True) if k])

    rows = {}
    for name in names:
        model = load_model(mdir / f"{name}.joblib")
        t = getattr(model, "threshold_", 0.5)
        if name.endswith(CNN_SUFFIX):
            F = C_tr[getattr(model, "cnn_backbone_", "resnet18")]
        else:
            F = T_tr if name.endswith(TILES_SUFFIX) else F_tr_ref if name.endswith(REF_SUFFIX) else F_tr
        row = {"threshold": t, "train": evaluate(y_tr, y_prob=model.predict_proba_features(F), threshold=t)}
        for split in ("val", "test"):
            p = res_dir / f"{name}_{split}" / "predictions.csv"
            if p.exists():
                y, prob = read_predictions(p)
                row[split] = evaluate(y, y_prob=prob, threshold=t)
        rows[name] = row

    has_test = any("test" in r for r in rows.values())
    held = "test" if has_test else "val"

    L = ["# Training vs. held-out results", "",
         f"Each model at its saved threshold (tuned on validation). Held-out = **{held}** split"
         + ("" if has_test else " (run `run_experiments.py --final` for test numbers)") + ".", "",
         "| Model | Threshold | Train accuracy | Val accuracy | Test accuracy | Train recall | "
         f"{held.capitalize()} recall | Gap (train − {held} accuracy) |",
         "|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        tr = r["train"]
        va, te = r.get("val"), r.get("test")
        ho = r.get(held)
        gap = tr["accuracy"] - ho["accuracy"] if ho else float("nan")
        L.append(f"| {name} | {r['threshold']:.3f} | {pct(tr['accuracy'])} | "
                 f"{pct(va['accuracy']) if va else 'n/a'} | {pct(te['accuracy']) if te else 'n/a'} | "
                 f"{pct(tr['recall'])} | {pct(ho['recall']) if ho else 'n/a'} | "
                 f"{'n/a' if np.isnan(gap) else f'{gap * 100:+.1f} pts'} |")
    gaps = {n: r["train"]["accuracy"] - r[held]["accuracy"] for n, r in rows.items() if held in r}
    if gaps:
        worst = max(gaps, key=gaps.get)
        L += ["", f"Largest train-vs-{held} gap: **{worst}** ({gaps[worst] * 100:+.1f} points). "
              "A large gap means the model memorized the training fires; a small gap with low scores "
              "means it's too simple to separate smoke from no smoke (underfitting).", ""]

    out = res_dir / "train_vs_test.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")

    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(rows) + 2), 4.4))
    train_acc = [r["train"]["accuracy"] for r in rows.values()]
    held_acc = [r[held]["accuracy"] if held in r else np.nan for r in rows.values()]
    b1 = ax.bar(x - 0.2, train_acc, 0.4, color="#6B6B6B", label="Training images")
    b2 = ax.bar(x + 0.2, np.nan_to_num(held_acc), 0.4, color=SMOKE_COLOR if has_test else CLEAR_COLOR,
                label=f"{'Test' if has_test else 'Validation'} images (unseen)")
    ax.bar_label(b1, labels=[f"{v:.0%}" for v in train_acc], fontsize=7, padding=2)
    ax.bar_label(b2, labels=["" if np.isnan(v) else f"{v:.0%}" for v in held_acc], fontsize=7, padding=2)
    ax.set_xticks(x, list(rows), rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy on training vs. {'test' if has_test else 'validation'} images")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    _save(fig, res_dir / "train_vs_test.png")

    print("\n".join(L))
    print(f"Saved {out} and {res_dir / 'train_vs_test.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
