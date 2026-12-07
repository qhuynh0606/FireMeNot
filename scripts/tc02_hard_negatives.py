"""TC-02: do clouds, fog and haze cause false alarms?

Owner: Machine-Learning / Model Lead (with Dataset & Preprocessing)

The hard negatives are real FIgLib frames from BEFORE ignition (so certainly no smoke) that show
clouds, fog, marine layer or haze. They are listed in tc02_hard_negatives.csv (committed), one row
per stretch of time in one fire:

    event_id,from_min,to_min,condition,note
    20200828_BorderFire_om-w-mobo-c,-30,-12,fog,marine layer filling the valley

Every clear frame of that fire between from_min and to_min (minutes from ignition) is included.
Because they are frames of the evaluation fires, every model's predictions already contain them,
including the sequence models (-ref10, -tiles, cnn-diff), which can't score loose images.

    1. Look at the frames:  python scripts/tc02_hard_negatives.py sheets --data data/figlib
       -> results/tc02_sheets/<fire>.jpg, one contact sheet per fire, each frame labeled in minutes
    2. Write tc02_hard_negatives.csv from what you see.
    3. Check the list:      python scripts/tc02_hard_negatives.py list --data data/figlib
    4. Score a model:       python scripts/tc02_hard_negatives.py score --data data/figlib \
                                --predictions results/e3/cnn-diff_val_predictions.csv --name cnn-diff-e3 \
                                --threshold 0.045 0.5
       (works with any predictions CSV, e.g. results/random-forest-tiles_val/predictions.csv)
    5. Optional, for run_experiments.py --hard-negatives (single-image models only):
                            python scripts/tc02_hard_negatives.py export --data data/figlib
                            -> copies the frames to data/tc02_hard_negatives/
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.index import build_index, load_index  # noqa: E402
from src.preprocessing.pipeline import load_image, make_splits  # noqa: E402

LIST_FILE = "tc02_hard_negatives.csv"
WARMUP_FRAMES = 10           # same as run_experiments.py: these frames are never scored
THUMB = (320, 240)
COLS = 6


def load_records(args):
    if args.index and Path(args.index).exists():
        return load_index(args.index)
    return build_index(Path(args.data))[0]


def scored_clear_frames(records, split):
    """Clear (pre-ignition) frames of the split's fires that models are scored on (after warm-up)."""
    splits = make_splits([r.event_id for r in records])
    fires = set(splits[split])
    by_fire = {}
    for r in records:
        if r.event_id in fires:
            by_fire.setdefault(r.event_id, []).append(r)
    out = {}
    for fire, rs in sorted(by_fire.items()):
        rs.sort(key=lambda r: r.offset_s)
        out[fire] = [r for r in rs[WARMUP_FRAMES:] if r.label == 0]
    return out


def read_list(path):
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("event_id", "").strip() or row["event_id"].startswith("#"):
                continue
            rows.append({"event_id": row["event_id"].strip(), "from_min": float(row["from_min"]),
                         "to_min": float(row["to_min"]), "condition": row["condition"].strip().lower(),
                         "note": (row.get("note") or "").strip()})
    return rows


def hard_negatives(records, list_path):
    """path -> condition, for every clear frame inside a listed stretch of time."""
    by_fire = {}
    for r in records:
        by_fire.setdefault(r.event_id, []).append(r)
    train_fires = set(make_splits([r.event_id for r in records])["train"])
    chosen = {}
    for row in read_list(list_path):
        if row["event_id"] not in by_fire:
            raise SystemExit(f"{list_path}: fire '{row['event_id']}' is not in the dataset")
        if row["event_id"] in train_fires:
            raise SystemExit(f"{list_path}: '{row['event_id']}' is a TRAINING fire. Only list val/test "
                             "fires: models have already seen training frames.")
        n = 0
        for r in by_fire[row["event_id"]]:
            if r.label == 0 and row["from_min"] * 60 <= r.offset_s <= row["to_min"] * 60:
                chosen[r.path] = row["condition"]
                n += 1
        if n == 0:
            print(f"warning: no clear frames in {row['event_id']} between {row['from_min']} and "
                  f"{row['to_min']} min")
    return chosen


# ---------------------------------------------------------------- sheets
def cmd_sheets(args):
    from PIL import Image, ImageDraw, ImageFont

    records = load_records(args)
    out = Path(args.out) / "tc02_sheets"
    out.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    cache = args.cache or None
    for fire, frames in scored_clear_frames(records, args.split).items():
        rows = -(-len(frames) // COLS)
        sheet = Image.new("RGB", (COLS * THUMB[0], rows * (THUMB[1] + 30)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(frames):
            img = load_image(Path(args.data) / r.path, size=THUMB, cache_dir=cache)
            x, y = (i % COLS) * THUMB[0], (i // COLS) * (THUMB[1] + 30)
            sheet.paste(Image.fromarray((img * 255).astype(np.uint8)), (x, y + 30))
            draw.text((x + 6, y + 3), f"{r.offset_s / 60:+.0f} min", fill="black", font=font)
        path = out / f"{fire}.jpg"
        sheet.save(path, quality=85)
        print(f"{path}  ({len(frames)} clear frames, {frames[0].offset_s / 60:+.0f} to "
              f"{frames[-1].offset_s / 60:+.0f} min)")
    print(f"\nOpen the sheets in {out}/ and list the cloud/fog/haze stretches in {LIST_FILE}.")


# ---------------------------------------------------------------- list
def cmd_list(args):
    records = load_records(args)
    chosen = hard_negatives(records, args.list)
    clear = scored_clear_frames(records, args.split)
    scored = {r.path for rs in clear.values() for r in rs}
    in_split = {p: c for p, c in chosen.items() if p in scored}
    if len(in_split) < len(chosen):
        print(f"note: {len(chosen) - len(in_split)} listed frames are outside the {args.split} split's "
              "scored frames (other split, or in the first 10 warm-up frames) and are ignored here.")
    by_cond = {}
    for c in in_split.values():
        by_cond[c] = by_cond.get(c, 0) + 1
    fires = {p.split("/")[0] for p in in_split}
    print(f"{len(in_split)} hard-negative frames from {len(fires)} {args.split} fires "
          f"(out of {len(scored)} scored clear frames):")
    for c, n in sorted(by_cond.items()):
        print(f"  {c:10s} {n}")


# ---------------------------------------------------------------- score
def cmd_score(args):
    records = load_records(args)
    by_path = {r.path: r for r in records}
    chosen = hard_negatives(records, args.list)
    probs = {}
    with open(args.predictions, newline="") as f:
        for row in csv.DictReader(f):
            rel = row["path"].replace("\\", "/")
            if rel not in by_path:
                raise SystemExit(f"'{rel}' is not in the dataset index")
            probs[rel] = float(row["prob"])
    hard = {p: c for p, c in chosen.items() if p in probs}
    other_clear = [p for p in probs if by_path[p].label == 0 and p not in hard]
    if not hard:
        raise SystemExit("None of the listed frames are in this predictions file (wrong split?).")

    groups = {"all clouds / fog / haze": list(hard)}
    for c in sorted(set(hard.values())):
        groups[f"  {c}"] = [p for p, cc in hard.items() if cc == c]
    groups["other clear frames"] = other_clear

    L = [f"# TC-02 clouds / fog / haze: {args.name}", "",
         f"{len(hard)} hard-negative frames (no smoke; clouds, fog or haze) from "
         f"{len({by_path[p].event_id for p in hard})} fires, listed in {Path(args.list).name}. "
         "Specificity = share of these frames the model correctly calls 'no smoke'.", "",
         "| Frames | n | " + " | ".join(f"Specificity @ {t:.3f}" for t in args.threshold) + " |",
         "|---|---|" + "---|" * len(args.threshold)]
    for g, paths in groups.items():
        if not paths:
            continue
        p = np.array([probs[x] for x in paths])
        cells = [f"{np.mean(p < t):.1%}" for t in args.threshold]
        L.append(f"| {g} | {len(paths)} | " + " | ".join(cells) + " |")
    L += ["", "If specificity on clouds/fog/haze is much lower than on other clear frames, the model "
          "mistakes weather for smoke."]

    out = Path(args.out) / f"{args.name}_{args.split}" / "tc02_hard_negatives.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nSaved: {out}")


# ---------------------------------------------------------------- export
def cmd_export(args):
    records = load_records(args)
    chosen = hard_negatives(records, args.list)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for p in chosen:
        shutil.copy2(Path(args.data) / p, dest / p.replace("/", "__"))
    print(f"Copied {len(chosen)} frames to {dest}/. Use: python scripts/run_experiments.py "
          f"--data {args.data} --hard-negatives {dest}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", required=True, help="FIgLib folder")
    common.add_argument("--index", default="data/figlib_index.csv")
    common.add_argument("--split", choices=["val", "test"], default="val")
    common.add_argument("--list", default=LIST_FILE)
    common.add_argument("--out", default="results")

    s = sub.add_parser("sheets", parents=[common], help="contact sheets of the clear frames to label")
    s.add_argument("--cache", default="data/cache")
    sub.add_parser("list", parents=[common], help="count the listed hard negatives")
    s = sub.add_parser("score", parents=[common], help="specificity on the hard negatives")
    s.add_argument("--predictions", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--threshold", type=float, nargs="+", default=[0.5])
    s = sub.add_parser("export", parents=[common], help="copy frames for run_experiments --hard-negatives")
    s.add_argument("--dest", default="data/tc02_hard_negatives")

    args = ap.parse_args(argv)
    {"sheets": cmd_sheets, "list": cmd_list, "score": cmd_score, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()