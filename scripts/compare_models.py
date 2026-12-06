"""Compare every evaluated model side by side: one table, one bar chart, one ROC plot.

Owner: QA & Evaluation Lead

Run evaluate_model.py for each model first, then:
    python scripts/compare_models.py --split val
    python scripts/compare_models.py --split test     # after the final test runs

Reads results/<model>_<split>/predictions.csv and writes results/comparison_<split>/:
comparison.md, model_comparison.png and roc_all.png, ready for the slides.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import evaluate  # noqa: E402
from src.evaluation.plots import plot_model_comparison, plot_roc_curves  # noqa: E402

PASS_MIN = 0.70
ORDER = ["majority-baseline", "logistic-regression", "knn", "svm", "random-forest", "gradient-boosting",
         "ensemble-vote", "cnn-transfer"]


def load_predictions(path: Path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([int(r["label"]) for r in rows]), np.array([float(r["prob"]) for r in rows])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--results", default="results")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args(argv)

    root = Path(args.results)
    found = sorted(root.glob(f"*_{args.split}/predictions.csv"))
    if not found:
        print(f"No predictions found in {root}/*_{args.split}/. Run evaluate_model.py first.")
        return 1

    curves, rows = {}, {}
    for p in found:
        name = p.parent.name[: -len(f"_{args.split}")]
        y, prob = load_predictions(p)
        curves[name] = (y, prob)
        rows[name] = evaluate(y, y_prob=prob, threshold=args.threshold)
    names = sorted(rows, key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n))
    rows = {n: rows[n] for n in names}

    out = root / f"comparison_{args.split}"
    plot_model_comparison(rows, out / "model_comparison.png", PASS_MIN,
                          title=f"Model comparison ({args.split}, threshold {args.threshold})")
    plot_roc_curves({n: curves[n] for n in names}, out / "roc_all.png", title=f"ROC curves ({args.split})")

    def cell(v):
        return "n/a" if np.isnan(v) else f"{v:.1%}"

    lines = [f"# Model comparison: {args.split} (threshold {args.threshold})", "",
             "| Model | Images | Accuracy | Recall | Specificity | False neg. rate | ROC AUC | Passes QA |",
             "|---|---|---|---|---|---|---|---|"]
    for n, r in rows.items():
        passes = all(r[k] >= PASS_MIN for k in ("recall", "specificity", "accuracy"))
        auc = "n/a" if np.isnan(r["roc_auc"]) else f"{r['roc_auc']:.3f}"
        lines.append(f"| {n} | {r['n']:,} | {cell(r['accuracy'])} | {cell(r['recall'])} | "
                     f"{cell(r['specificity'])} | {cell(r['false_negative_rate'])} | {auc} | "
                     f"{'✅' if passes else '❌'} |")
    if "majority-baseline" in rows:
        base = rows["majority-baseline"]["accuracy"]
        lines += ["", f"Majority baseline accuracy: {base:.1%}. Every model must beat it."]
    lines += ["", f"QA minimum for the final model: recall, specificity and accuracy ≥ {PASS_MIN:.0%}.", ""]

    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Charts saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
