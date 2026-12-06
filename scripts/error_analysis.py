"""Error analysis: which images does a model get wrong, and why?

Owner: QA & Evaluation Lead

Run after scripts/run_experiments.py:
    python scripts/error_analysis.py --data data/figlib                  # the best model
    python scripts/error_analysis.py --data data/figlib --model svm      # a specific model
    python scripts/error_analysis.py --data data/figlib --split test     # after the --final run

Writes to results/errors/<model>_<split>/:
  missed_smoke.png          the smoke images the model was most sure were clear (false negatives)
  false_alarms.png          the clear images the model was most sure had smoke (false positives)
  recall_by_minute.png      share of smoke caught vs. minutes since smoke appeared, and
                            false-alarm rate vs. minutes before
  error_summary.md          counts, when the misses happen, worst fires and cameras
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.plots import CLEAR_COLOR, SMOKE_COLOR, _save  # noqa: E402
from src.preprocessing.index import build_index, load_index  # noqa: E402
from src.preprocessing.pipeline import load_image  # noqa: E402

GRID = 12
BIN_MIN = 5


def best_model_from_report(results: Path) -> str:
    report = results / "experiments_report.md"
    if not report.exists():
        raise SystemExit(f"{report} not found. Run scripts/run_experiments.py first, or pass --model.")
    m = re.search(r"\*\*Best model by ROC AUC: ([^*]+)\*\*", report.read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"Couldn't find the best model in {report}; pass --model.")
    return m.group(1).strip()


def model_threshold(models_dir: Path, name: str) -> float:
    path = models_dir / f"{name}.joblib"
    if path.exists():
        from src.models.base import load_model

        return float(getattr(load_model(path), "threshold_", 0.5))
    return 0.5


def image_grid(root: Path, rows: list[dict], title: str, color: str, path: Path):
    n = len(rows)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 1.2))
        ax.axis("off")
        ax.text(0.5, 0.5, f"{title}: none", ha="center", va="center")
        return _save(fig, path)
    cols = 4
    nrows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 2.5 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), rows, strict=False):
        ax.imshow(load_image(root / r["path"], size=(320, 214)))
        ax.set_title(f"{r['offset_s'] / 60:+.0f} min · P(smoke) {r['prob']:.2f}\n{r['event_id'][:30]}",
                     fontsize=7.5, color=color)
    fig.suptitle(title, fontsize=11)
    return _save(fig, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="best", help="model name, or 'best' (from experiments_report.md)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--threshold", type=float, help="default: the model's saved threshold")
    ap.add_argument("--index", default="data/figlib_index.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--models-dir", default="models")
    args = ap.parse_args(argv)

    root, res = Path(args.data), Path(args.results)
    name = best_model_from_report(res) if args.model == "best" else args.model
    pred_file = res / f"{name}_{args.split}" / "predictions.csv"
    if not pred_file.exists():
        raise SystemExit(f"{pred_file} not found. Run scripts/run_experiments.py"
                         + (" --final" if args.split == "test" else "") + " first.")
    t = args.threshold if args.threshold is not None else model_threshold(Path(args.models_dir), name)

    records = load_index(args.index) if args.index and Path(args.index).exists() else build_index(root)[0]
    by_path = {r.path: r for r in records}
    rows = []
    with pred_file.open(newline="") as f:
        for row in csv.DictReader(f):
            r = by_path[row["path"]]
            rows.append({"path": r.path, "event_id": r.event_id, "camera": r.camera,
                         "offset_s": r.offset_s, "label": r.label, "prob": float(row["prob"])})
    for r in rows:
        r["pred"] = int(r["prob"] >= t)

    fn = sorted((r for r in rows if r["label"] == 1 and r["pred"] == 0), key=lambda r: r["prob"])
    fp = sorted((r for r in rows if r["label"] == 0 and r["pred"] == 1), key=lambda r: -r["prob"])
    out = res / "errors" / f"{name}_{args.split}"
    image_grid(root, fn[:GRID], f"{name}: missed smoke (most confident misses first)", SMOKE_COLOR,
               out / "missed_smoke.png")
    image_grid(root, fp[:GRID], f"{name}: false alarms (most confident first)", CLEAR_COLOR,
               out / "false_alarms.png")

    # recall vs minutes since smoke appeared; false-alarm rate vs minutes before
    offs = np.array([r["offset_s"] for r in rows]) / 60
    lab = np.array([r["label"] for r in rows])
    pred = np.array([r["pred"] for r in rows])
    edges = np.arange(np.floor(offs.min() / BIN_MIN) * BIN_MIN, offs.max() + BIN_MIN, BIN_MIN)
    centers, rates, colors, counts = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (offs > lo) & (offs <= hi) if lo >= 0 else (offs >= lo) & (offs < hi)
        if not m.any():
            continue
        smoke_bin = lab[m].mean() >= 0.5
        rate = pred[m][lab[m] == 1].mean() if smoke_bin else pred[m][lab[m] == 0].mean()
        centers.append((lo + hi) / 2)
        rates.append(rate)
        colors.append(SMOKE_COLOR if smoke_bin else CLEAR_COLOR)
        counts.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(centers, rates, width=BIN_MIN * 0.85, color=colors)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Minutes relative to smoke first appearing")
    ax.set_ylabel("Share flagged as smoke")
    ax.set_title(f"{name}: before 0 = false-alarm rate (lower is better); "
                 "after 0 = smoke caught (higher is better)", fontsize=9)
    _save(fig, out / "recall_by_minute.png")

    # summaries
    n_smoke, n_clear = int(lab.sum()), int((1 - lab).sum())
    early_fn = sum(1 for r in fn if r["offset_s"] <= 300)
    mid_fn = sum(1 for r in fn if 300 < r["offset_s"] <= 900)
    fire_err = {}
    for r in rows:
        e = fire_err.setdefault(r["event_id"], {"fn": 0, "fp": 0, "n": 0, "camera": r["camera"]})
        e["n"] += 1
        e["fn"] += int(r["label"] == 1 and r["pred"] == 0)
        e["fp"] += int(r["label"] == 0 and r["pred"] == 1)
    worst = sorted(fire_err.items(), key=lambda kv: -(kv[1]["fn"] + kv[1]["fp"]))[:8]

    L = [f"# Error analysis: {name} ({args.split}, threshold {t:.3f})", "",
         "| | Count | Share |", "|---|---|---|",
         f"| Missed smoke (false negatives) | {len(fn)} | "
         f"{len(fn) / max(n_smoke, 1):.1%} of smoke images |",
         f"| False alarms (false positives) | {len(fp)} | "
         f"{len(fp) / max(n_clear, 1):.1%} of no-smoke images |",
         "", "**When the misses happen:**", "",
         f"- {early_fn} of {len(fn)} missed-smoke images ({early_fn / max(len(fn), 1):.0%}) "
         "are from the first "
         "5 minutes after smoke appears, when the plume is smallest.",
         f"- {mid_fn} ({mid_fn / max(len(fn), 1):.0%}) are 5–15 minutes in.",
         f"- {len(fn) - early_fn - mid_fn} are later than 15 minutes.",
         "", "**Fires with the most errors:**", "",
         "| Fire | Camera | Frames | Missed smoke | False alarms |", "|---|---|---|---|---|"]
    L += [f"| {e} | {v['camera']} | {v['n']} | {v['fn']} | {v['fp']} |" for e, v in worst]
    L += ["", "Look at `missed_smoke.png` and `false_alarms.png` to see what these images have in common "
          "(faint or distant plumes, haze, clouds, glare, night frames) and describe it in the report.", ""]
    (out / "error_summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"Charts saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
