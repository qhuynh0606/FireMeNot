"""Exploratory data analysis (EDA) plots for the final report.

Owner: QA & Evaluation Lead

    python scripts/explore_data.py --data data/figlib

Writes to results/eda/:
  class_balance.png        smoke vs no-smoke images, overall and per split
  frames_per_fire.png      how many frames each fire sequence has
  images_by_camera.png     which cameras the images come from
  time_of_day.png          when the frames were taken (local time), by class
  sample_frames.png        a few fires before and after smoke appears
  color_distributions.png  brightness, greyness and edge strength, smoke vs no smoke
  eda_summary.md           the numbers behind the charts

Reads the original images directly (it doesn't touch the image cache).
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.plots import CLEAR_COLOR, SMOKE_COLOR, _save  # noqa: E402
from src.preprocessing.index import build_index, load_index, time_period  # noqa: E402
from src.preprocessing.pipeline import SEED, load_image, make_splits  # noqa: E402

SHOW_OFFSETS_MIN = (-10, 2, 10, 30)


def plot_class_balance(records, split_of, path):
    splits = ["all", "train", "val", "test"]
    smoke = [sum(r.label for r in records if s == "all" or split_of[r.event_id] == s) for s in splits]
    clear = [sum(1 - r.label for r in records if s == "all" or split_of[r.event_id] == s) for s in splits]
    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    b1 = ax.bar(x - 0.2, clear, 0.4, color=CLEAR_COLOR, label="No smoke (before ignition)")
    b2 = ax.bar(x + 0.2, smoke, 0.4, color=SMOKE_COLOR, label="Smoke (after ignition)")
    ax.bar_label(b1, fontsize=8, padding=2)
    ax.bar_label(b2, fontsize=8, padding=2)
    ax.set_xticks(x, ["All images", "Train", "Validation", "Test"])
    ax.set_ylim(0, max(smoke + clear) * 1.3)
    ax.set_ylabel("Images")
    ax.set_title("Class balance")
    ax.legend(fontsize=8, frameon=False)
    return _save(fig, path)


def plot_frames_per_fire(records, path):
    counts = np.array(list(Counter(r.event_id for r in records).values()))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist(counts, bins=min(20, max(5, len(set(counts)))), color="#6B6B6B", edgecolor="white")
    ax.axvline(np.median(counts), color="black", linestyle="--", linewidth=1,
               label=f"Median {np.median(counts):.0f} frames")
    ax.set_xlabel("Frames in the sequence")
    ax.set_ylabel("Fires")
    ax.set_title(f"Frames per fire ({len(counts)} fires)")
    ax.legend(fontsize=8, frameon=False)
    return _save(fig, path)


def plot_cameras(records, path, top=15):
    fires_per_cam = Counter()
    seen = set()
    for r in records:
        if r.event_id not in seen:
            seen.add(r.event_id)
            fires_per_cam[r.camera] += 1
    items = fires_per_cam.most_common(top)
    fig, ax = plt.subplots(figsize=(6.5, max(2.5, 0.32 * len(items) + 1)))
    ax.barh([c for c, _ in items], [n for _, n in items], color="#6B6B6B")
    ax.invert_yaxis()
    ax.set_xlabel("Fires")
    title = f"Fires per camera ({len(fires_per_cam)} cameras"
    ax.set_title(title + (f", top {top})" if len(fires_per_cam) > top else ")"))
    return _save(fig, path)


def plot_time_of_day(records, path):
    hours = np.array([r.local_hour() for r in records])
    labels = np.array([r.label for r in records])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bins = np.arange(0, 25)
    ax.hist([hours[labels == 0], hours[labels == 1]], bins=bins, stacked=True,
            color=[CLEAR_COLOR, SMOKE_COLOR], label=["No smoke", "Smoke"])
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Local hour (Pacific)")
    ax.set_ylabel("Images")
    ax.set_title("When the frames were taken")
    ax.legend(fontsize=8, frameon=False)
    return _save(fig, path)


def plot_sample_frames(root, records, path, n_fires=3):
    by_fire = {}
    for r in records:
        by_fire.setdefault(r.event_id, []).append(r)
    fires = random.Random(SEED).sample(sorted(by_fire), min(n_fires, len(by_fire)))
    fig, axes = plt.subplots(len(fires), len(SHOW_OFFSETS_MIN),
                             figsize=(3 * len(SHOW_OFFSETS_MIN), 2.2 * len(fires)), squeeze=False)
    for i, fire in enumerate(fires):
        frames = by_fire[fire]
        for j, target in enumerate(SHOW_OFFSETS_MIN):
            r = min(frames, key=lambda f: abs(f.offset_s - target * 60))
            ax = axes[i][j]
            ax.imshow(load_image(root / r.path, size=(320, 214)))
            ax.set_xticks([])
            ax.set_yticks([])
            color = SMOKE_COLOR if r.label else CLEAR_COLOR
            ax.set_title(f"{r.offset_s / 60:+.0f} min ({'smoke' if r.label else 'no smoke'})",
                         fontsize=9, color=color)
            if j == 0:
                ax.set_ylabel(fire[:28], fontsize=7)
    fig.suptitle("Sample frames: the same camera before and after smoke appears", fontsize=11)
    return _save(fig, path)


def image_stats(img):
    vmax, vmin = img.max(axis=-1), img.min(axis=-1)
    sat = np.where(vmax > 1e-6, (vmax - vmin) / np.maximum(vmax, 1e-6), 0)
    gray = img.mean(axis=-1)
    grad = np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()
    return gray.mean(), sat.mean(), grad


def plot_color_distributions(root, records, path, n=400):
    sample = random.Random(SEED).sample(records, min(n, len(records)))
    stats = np.array([image_stats(load_image(root / r.path, size=(160, 107))) for r in sample])
    labels = np.array([r.label for r in sample])
    names = ["Mean brightness", "Mean colour saturation (low = grey)", "Edge strength"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for k, ax in enumerate(axes):
        bins = np.linspace(stats[:, k].min(), stats[:, k].max() + 1e-9, 25)
        ax.hist(stats[labels == 0, k], bins=bins, alpha=0.6, color=CLEAR_COLOR, label="No smoke")
        ax.hist(stats[labels == 1, k], bins=bins, alpha=0.6, color=SMOKE_COLOR, label="Smoke")
        ax.set_title(names[k], fontsize=10)
        ax.set_yticks([])
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Whole-image statistics, {len(sample)} random images", fontsize=11)
    _save(fig, path)
    return {names[k]: (float(stats[labels == 0, k].mean()), float(stats[labels == 1, k].mean()))
            for k in range(3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--index", default="data/figlib_index.csv")
    ap.add_argument("--out", default="results/eda")
    ap.add_argument("--sample", type=int, default=400, help="images to load for the colour statistics")
    args = ap.parse_args(argv)

    root, out = Path(args.data), Path(args.out)
    records = load_index(args.index) if args.index and Path(args.index).exists() else build_index(root)[0]
    if not records:
        raise SystemExit(f"No FIgLib frames found under {root}")
    splits = make_splits([r.event_id for r in records])
    split_of = {e: s for s, events in splits.items() for e in events}

    print("Making EDA charts ...")
    plot_class_balance(records, split_of, out / "class_balance.png")
    plot_frames_per_fire(records, out / "frames_per_fire.png")
    plot_cameras(records, out / "images_by_camera.png")
    plot_time_of_day(records, out / "time_of_day.png")
    plot_sample_frames(root, records, out / "sample_frames.png")
    color = plot_color_distributions(root, records, out / "color_distributions.png", args.sample)

    labels = np.array([r.label for r in records])
    periods = Counter(time_period(r.local_hour()) for r in records)
    per_fire = Counter(r.event_id for r in records)
    lines = [
        "# Exploratory data analysis", "",
        "| Item | Value |", "|---|---|",
        f"| Images | {len(records):,} |",
        f"| Fires | {len(per_fire)} |",
        f"| Cameras | {len({r.camera for r in records})} |",
        f"| Smoke / no smoke | {int(labels.sum()):,} / {int((1 - labels).sum()):,} "
        f"({labels.mean():.1%} smoke) |",
        f"| Frames per fire (min / median / max) | {min(per_fire.values())} / "
        f"{int(np.median(list(per_fire.values())))} / {max(per_fire.values())} |",
        "| Time-of-day split | " + ", ".join(f"{k} {v:,}" for k, v in periods.most_common()) + " |",
        "",
        "| Split | Fires | Images | Smoke share |", "|---|---|---|---|",
    ]
    for s in ("train", "val", "test"):
        lab = [r.label for r in records if split_of[r.event_id] == s]
        lines.append(f"| {s} | {len(splits[s])} | {len(lab):,} | {np.mean(lab) if lab else 0:.1%} |")
    lines += ["", "Average whole-image statistics (no smoke → smoke):", ""]
    lines += [f"- {k}: {a:.3f} → {b:.3f}" for k, (a, b) in color.items()]
    small = all(abs(b - a) <= 0.05 * max(abs(a), 1e-9) for a, b in color.values())
    if small:
        lines += ["", "Whole-image averages change by less than 5% when smoke appears: a young plume "
                  "covers a small part of the frame. That's why the models also use region-by-region "
                  "(4×4 grid) features.", ""]
    lines.append("")
    (out / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Charts saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
