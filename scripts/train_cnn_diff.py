"""Train the CNN on CHANGE images instead of single photos, and save its predictions.

Owner: Machine-Learning / Model Lead

Why: on single photos the CNN memorized each fire's scenery (val ROC AUC ~0.52).
HPWREN cameras never move, so we show the CNN what CHANGED instead. Each input
image has 3 channels:
    channel 0: the current frame (grayscale)
    channel 1: current frame minus the frame 5 minutes earlier
    channel 2: current frame minus the frame 10 minutes earlier
Scenery cancels out in channels 1-2; a new or growing plume stands out.

The first 10 frames of each fire are history only (never trained on or scored), so
every input has the same history (no warm-up leak).

Usage:
    python scripts/train_cnn_diff.py --data data/figlib
    python scripts/evaluate_model.py --data data/figlib --predictions results/cnn-diff_val_predictions.csv \
        --name cnn-diff --split val --tune-recall 0.90
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.cnn_finetune import FineTunedCNN  # noqa: E402
from src.preprocessing.index import build_index, load_index  # noqa: E402
from src.preprocessing.pipeline import load_image, make_splits  # noqa: E402

GAPS_S = (300, 600)     # compare with 5 and 10 minutes earlier
DIFF_GAIN = 4.0         # changes are small (a few % brightness); amplify them
HEADER_FRAC = 1 / 12    # top strip holds the camera's timestamp text, which changes every frame
WARMUP_FRAMES = 10      # first frames of each fire are history only
MAX_SLACK_S = 180       # a reference frame may be up to 3 minutes older than the target gap
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def with_history(records, warmup_frames=WARMUP_FRAMES):
    """Pair each frame with the same camera's frames ~5 and ~10 minutes earlier.

    Uses the latest frame at least `gap` seconds earlier (FIgLib frames are about a minute
    apart, not exactly), and skips each fire's first `warmup_frames` frames, like
    run_experiments.py, so every input has full history (no warm-up leak).
    """
    by_event = {}
    for r in records:
        by_event.setdefault(r.event_id, []).append(r)
    out = []
    for frames in by_event.values():
        frames.sort(key=lambda r: r.offset_s)
        offsets = np.array([r.offset_s for r in frames])
        for k, r in enumerate(frames):
            if k < warmup_frames:
                continue
            refs = []
            for g in GAPS_S:
                older = np.nonzero((offsets <= r.offset_s - g) & (offsets >= r.offset_s - g - MAX_SLACK_S))[0]
                if len(older) == 0:
                    break
                refs.append(frames[older[-1]])
            if len(refs) == len(GAPS_S):
                out.append((r, refs))
    return out


def build_inputs(root, items, size, cache):
    """items: [(record, [ref5, ref10])] -> float32 array (n, H, W, 3) in [0, 1]."""
    gray_cache = {}

    def gray(rec):
        if rec.path not in gray_cache:
            img = load_image(root / rec.path, size=size, cache_dir=cache)
            gray_cache[rec.path] = (img @ LUMA).astype(np.float16)
        return gray_cache[rec.path].astype(np.float32)

    w, h = size
    header = int(h * HEADER_FRAC)
    X = np.empty((len(items), h, w, 3), dtype=np.float32)
    for i, (rec, refs) in enumerate(items):
        cur = gray(rec)
        X[i, :, :, 0] = cur
        for c, ref in enumerate(refs, start=1):
            d = np.clip(0.5 + DIFF_GAIN * (cur - gray(ref)), 0.0, 1.0)
            d[:header] = 0.5            # blank the timestamp text
            X[i, :, :, c] = d
        if (i + 1) % 500 == 0:
            print(f"  built {i + 1}/{len(items)}")
    return X


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="FIgLib folder")
    ap.add_argument("--index", default="data/figlib_index.csv")
    ap.add_argument("--cache", default="data/cache", help="resized-image cache ('' to disable)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required for --split test (QA, once)")
    ap.add_argument("--size", type=int, nargs=2, default=(384, 288), metavar=("W", "H"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("--split test is the one-time final evaluation: add --final")

    root = Path(args.data)
    records = load_index(args.index) if args.index and Path(args.index).exists() else build_index(root)[0]
    splits = make_splits([r.event_id for r in records])
    usable = with_history(records)
    train = [it for it in usable if it[0].event_id in set(splits["train"])]
    evalr = [it for it in usable if it[0].event_id in set(splits[args.split])]
    print(f"{len(usable)} of {len(records)} frames have 5- and 10-minute history. "
          f"Train {len(train)}, {args.split} {len(evalr)}.")

    size, cache = tuple(args.size), (args.cache or None)
    t = time.time()
    print("Building train inputs ...")
    X_tr = build_inputs(root, train, size, cache)
    y_tr = np.array([r.label for r, _ in train])
    print(f"Training cnn-diff ({len(X_tr)} images, {size[0]}x{size[1]}) ...")
    model = FineTunedCNN(backbone=args.backbone, epochs=args.epochs).fit(X_tr, y_tr)

    print(f"Building {args.split} inputs ...")
    X_ev = build_inputs(root, evalr, size, cache)
    probs = model.predict_proba(X_ev)

    out = Path(args.out) / f"cnn-diff_{args.split}_predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "prob"])
        w.writerows((r.path, f"{p:.6f}") for (r, _), p in zip(evalr, probs, strict=True))
    print(f"Done in {(time.time() - t) / 60:.1f} min. Predictions: {out}")
    print(f"Next: python scripts/evaluate_model.py --data {args.data} --predictions {out} "
          f"--name cnn-diff --split {args.split}" + (" --tune-recall 0.90" if args.split == "val" else ""))


if __name__ == "__main__":
    main()