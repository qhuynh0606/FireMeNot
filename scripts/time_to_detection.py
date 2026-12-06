"""Time to detection for a model whose predictions were saved to a CSV (e.g. cnn-diff-e3).

Owner: Machine-Learning / Model Lead

Replays each fire minute by minute, like a fixed camera would see it, and reports when the
alert fires: 2 frames in a row at or above the threshold. Uses the SAME functions as
run_experiments.py (time_to_detection, ttd_summary), so the numbers compare directly with
section 5 of results/experiments_report.md.

    python scripts/time_to_detection.py --data data/figlib \
        --predictions results/cnn-diff_val_predictions.csv --name cnn-diff-e3 --threshold 0.045 0.5

Writes results/<name>_<split>/time_to_detection.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiments import time_to_detection, ttd_summary  # noqa: E402
from src.preprocessing.index import build_index, load_index  # noqa: E402


def minutes(offset_s):
    return "never" if offset_s is None else f"{offset_s / 60:+.0f} min"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="FIgLib folder")
    ap.add_argument("--index", default="data/figlib_index.csv")
    ap.add_argument("--predictions", required=True, help="CSV with columns path, prob")
    ap.add_argument("--name", required=True, help="model name, e.g. cnn-diff-e3")
    ap.add_argument("--split", default="val", help="only used to name the output folder")
    ap.add_argument("--threshold", type=float, nargs="+", required=True,
                    help="one or more thresholds; the first should be the tuned (90%%-recall) one")
    ap.add_argument("--consecutive", type=int, default=2, help="frames in a row needed to alert")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    records = (load_index(args.index) if args.index and Path(args.index).exists()
               else build_index(Path(args.data))[0])
    by_path = {r.path: r for r in records}
    recs, probs = [], []
    with open(args.predictions, newline="") as f:
        for row in csv.DictReader(f):
            rel = row["path"].replace("\\", "/")
            if rel not in by_path:
                raise SystemExit(f"'{rel}' is not in the dataset index")
            recs.append(by_path[rel])
            probs.append(float(row["prob"]))
    probs = np.array(probs)
    n_fires = len({r.event_id for r in recs})

    L = [f"# {args.name}: time to detection ({args.split} split)", "",
         f"{len(recs)} frames from {n_fires} fires, replayed in time order. "
         f"Alert = {args.consecutive} frames in a row at or above the threshold. "
         "A fire counts as a false alarm if the alert fired at or before ignition (offset <= 0).", "",
         "| Threshold | Fires detected | Median minutes after smoke appears "
         "| Alerted before smoke (false alarm) | Never alerted |", "|---|---|---|---|---|"]
    per_fire = {}
    for t in args.threshold:
        rows = time_to_detection(recs, probs, t, args.consecutive)
        per_fire[t] = rows
        s = ttd_summary(rows)
        med = "n/a" if np.isnan(s["median_min"]) else f"{s['median_min']:.0f} min"
        L.append(f"| {t:.3f} | {s['detected']}/{s['fires']} | {med} "
                 f"| {s['false_alarm_fires']} | {s['missed']} |")

    heads = " | ".join(f"Alert @ {t:.3f} | False-alarm frames @ {t:.3f}" for t in args.threshold)
    L += ["", "## Per fire", "", f"| Fire | {heads} |", "|---|" + "---|---|" * len(args.threshold)]
    fires = [r["fire"] for r in per_fire[args.threshold[0]]]
    for i, fire in enumerate(fires):
        cells = []
        for t in args.threshold:
            r = per_fire[t][i]
            cells += [minutes(r["alert_offset_s"]), str(r["false_alarm_frames"])]
        L.append(f"| {fire} | " + " | ".join(cells) + " |")
    L += ["", "Alert times are minutes relative to ignition: negative = before smoke was visible "
          "(a false alarm), positive = after."]

    out = Path(args.out) / f"{args.name}_{args.split}" / "time_to_detection.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()