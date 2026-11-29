"""Audit the FIgLib dataset before anyone trains on it.

Owner: QA & Evaluation Lead

Usage (from the repo root):
    python scripts/audit_dataset.py --data data/figlib
    python scripts/audit_dataset.py --data data/figlib --duplicates --check-images 500

Writes a Markdown report (default docs/dataset_audit.md) and an index of every image
(default data/figlib_index.csv) that the evaluate script reuses.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.data_checks import (  # noqa: E402
    check_split_leakage,
    class_balance,
    file_hash,
)
from src.preprocessing.index import ImageRecord, build_index, save_index, time_period  # noqa: E402

EARLY_SMOKE_MAX_S = 300  # TC-01: smoke frames within 5 minutes of ignition


def pct(x: float) -> str:
    return f"{x:.1%}"


def summarize(records: list[ImageRecord]) -> dict:
    labels = [r.label for r in records]
    per_event = Counter(r.event_id for r in records)
    event_classes = defaultdict(set)
    for r in records:
        event_classes[r.event_id].add(r.label)
    counts = sorted(per_event.values())
    return {
        "images": len(records),
        "events": len(per_event),
        "cameras": len({r.camera for r in records}),
        "balance": class_balance(labels),
        "offset_zero": sum(1 for r in records if r.offset_s == 0),
        "early_smoke": sum(1 for r in records if 0 < r.offset_s <= EARLY_SMOKE_MAX_S),
        "frames_min": counts[0] if counts else 0,
        "frames_median": statistics.median(counts) if counts else 0,
        "frames_max": counts[-1] if counts else 0,
        "one_class_events": sorted(e for e, c in event_classes.items() if len(c) < 2),
        "periods": Counter(time_period(r.local_hour()) for r in records),
    }


def find_duplicates(root: Path, records: list[ImageRecord]) -> list[list[str]]:
    by_hash = defaultdict(list)
    for i, r in enumerate(records, 1):
        by_hash[file_hash(root / r.path)].append(r.path)
        if i % 2000 == 0:
            print(f"  hashed {i}/{len(records)}")
    return [sorted(g) for g in by_hash.values() if len(g) > 1]


def check_images(root: Path, records: list[ImageRecord], n: int, seed: int = 450) -> dict:
    from PIL import Image

    sample = random.Random(seed).sample(records, min(n, len(records)))
    sizes, modes, bad = Counter(), Counter(), []
    for r in sample:
        try:
            with Image.open(root / r.path) as im:
                im.load()
                sizes[im.size] += 1
                modes[im.mode] += 1
        except Exception as e:  # noqa: BLE001 - we want to report any failure
            bad.append(f"{r.path}: {e}")
    return {"checked": len(sample), "sizes": sizes, "modes": modes, "unreadable": bad}


def check_splits(records: list[ImageRecord]) -> dict | None:
    """Run the Dataset lead's make_splits if it's implemented yet."""
    from src.preprocessing import pipeline

    events = sorted({r.event_id for r in records})
    try:
        splits = pipeline.make_splits(events)
    except NotImplementedError:
        return None
    event_split = {e: name for name, es in splits.items() for e in es}
    per_split = defaultdict(list)
    for r in records:
        per_split[event_split.get(r.event_id, "(unassigned)")].append(r.label)
    return {
        "event_counts": {k: len(v) for k, v in splits.items()},
        "image_counts": {k: len(v) for k, v in per_split.items()},
        "balance": {k: class_balance(v) for k, v in per_split.items()},
        "leaks": check_split_leakage(splits),
        "unassigned": len(per_split.get("(unassigned)", [])),
    }


def render_report(root: Path, s: dict, skipped: list[str], dups, imgs, splits) -> tuple[str, list[str]]:
    """Return (markdown, list of problems found)."""
    problems = []
    lines = [
        "# FIgLib Dataset Audit",
        "",
        f"Dataset folder: `{root}`",
        "",
        "## Overview",
        "| Item | Value |",
        "|---|---|",
        f"| Images | {s['images']:,} |",
        f"| Fire events | {s['events']} |",
        f"| Cameras | {s['cameras']} |",
        f"| Smoke (label 1) | {pct(s['balance'].get(1, 0))} |",
        f"| No smoke (label 0) | {pct(s['balance'].get(0, 0))} |",
        f"| Frames at exactly ignition (offset 0, labeled no smoke) | {s['offset_zero']} |",
        f"| Early-smoke frames for TC-01 (1–{EARLY_SMOKE_MAX_S} s after ignition) | {s['early_smoke']} |",
        f"| Frames per event (min / median / max) | "
        f"{s['frames_min']} / {s['frames_median']:g} / {s['frames_max']} |",
        "",
        "## Frames by time of day (TC-04)",
        "| Period | Images |",
        "|---|---|",
        *[f"| {p} | {s['periods'].get(p, 0):,} |" for p in ("morning", "midday", "evening", "night")],
        "",
        "## Checks",
    ]

    def check(ok: bool, text: str):
        lines.append(f"- {'✅' if ok else '❌'} {text}")
        if not ok:
            problems.append(text)

    check(not skipped, f"All image files follow the FIgLib naming pattern ({len(skipped)} don't)")
    check(not s["one_class_events"],
          f"Every fire event has both smoke and no-smoke frames ({len(s['one_class_events'])} don't)")
    if dups is None:
        lines.append("- ⏭️ Duplicate check not run (add `--duplicates`)")
    else:
        check(not dups, f"No duplicate images ({sum(len(g) for g in dups)} files in {len(dups)} groups)")
    if imgs is None:
        lines.append("- ⏭️ Image readability not checked (add `--check-images N`)")
    else:
        check(not imgs["unreadable"], f"Sampled {imgs['checked']} images; "
                                      f"{len(imgs['unreadable'])} unreadable")
        sizes = ", ".join(f"{w}×{h} ({n})" for (w, h), n in imgs["sizes"].most_common(5))
        lines.append(f"  - Original sizes: {sizes}")
        lines.append(f"  - Color modes: {dict(imgs['modes'])}")

    lines += ["", "## Splits"]
    if splits is None:
        lines.append("`make_splits` is not implemented yet. Re-run this audit once it is.")
    else:
        lines += [
            "| Split | Fire events | Images | Smoke share |",
            "|---|---|---|---|",
            *[f"| {k} | {splits['event_counts'].get(k, 0)} | {splits['image_counts'].get(k, 0):,} | "
              f"{pct(splits['balance'].get(k, {}).get(1, 0))} |" for k in ("train", "val", "test")],
            "",
        ]
        check(not splits["leaks"], "No fire event appears in more than one split")
        check(splits["unassigned"] == 0, f"Every image is in a split ({splits['unassigned']} aren't)")

    if skipped:
        lines += ["", "## Files with unexpected names (first 20)", *[f"- `{p}`" for p in skipped[:20]]]
    if s["one_class_events"]:
        lines += ["", "## Events missing a class (first 20)",
                  *[f"- `{e}`" for e in s["one_class_events"][:20]]]
    if dups:
        lines += ["", "## Duplicate groups (first 10)",
                  *[f"- {', '.join(f'`{p}`' for p in g)}" for g in dups[:10]]]
    if imgs and imgs["unreadable"]:
        lines += ["", "## Unreadable images", *[f"- {b}" for b in imgs["unreadable"][:20]]]

    lines += ["", f"**Result: {'PASS' if not problems else f'{len(problems)} problem(s) found'}**", ""]
    return "\n".join(lines), problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="FIgLib folder (one subfolder per fire event)")
    ap.add_argument("--report", default="docs/dataset_audit.md")
    ap.add_argument("--index-out", default="data/figlib_index.csv")
    ap.add_argument("--duplicates", action="store_true", help="hash every file to find duplicates (slow)")
    ap.add_argument("--check-images", type=int, default=0, metavar="N",
                    help="open N random images to check they load")
    args = ap.parse_args(argv)

    root = Path(args.data)
    print(f"Indexing {root} ...")
    records, skipped = build_index(root)
    if not records:
        print("No FIgLib frames found. Is --data pointing at the folder of fire events?")
        return 1
    save_index(records, args.index_out)
    print(f"  {len(records):,} images indexed -> {args.index_out}")

    s = summarize(records)
    dups = find_duplicates(root, records) if args.duplicates else None
    imgs = check_images(root, records, args.check_images) if args.check_images else None
    splits = check_splits(records)

    report, problems = render_report(root, s, skipped, dups, imgs, splits)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(report, encoding="utf-8")
    print(f"Report written to {args.report}")
    print("PASS" if not problems else "PROBLEMS:\n  - " + "\n  - ".join(problems))
    return 0 if not problems else 2


if __name__ == "__main__":
    raise SystemExit(main())
