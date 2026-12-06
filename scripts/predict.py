"""Use a trained model: predict smoke for images, or replay a whole fire sequence.

Owner: Software Integration Lead (prototype implementation)

Single images (prints smoke yes/no and the confidence score):
    python scripts/predict.py --model models/ensemble-vote.joblib photo1.jpg photo2.jpg

Replay a fire the way the camera saw it, and report when the alert would have fired:
    python scripts/predict.py --model models/ensemble-vote.joblib \
        --sequence data/figlib/20190610_Pauma_bh-w-mobo-c

Options:
  --threshold 0.5     decision threshold (run_experiments.py prints a tuned one)
  --consecutive 2     frames in a row above the threshold before an alert fires
  --plot out.png      with --sequence: save a timeline chart for the slides
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app.predict import predict_image, predict_sequence  # noqa: E402
from src.models.base import load_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a .joblib file saved by run_experiments.py")
    ap.add_argument("images", nargs="*", help="image files to classify")
    ap.add_argument("--sequence", help="a FIgLib fire folder to replay frame by frame")
    ap.add_argument("--threshold", type=float, default=None,
                    help="decision threshold (default: the one saved with the model, else 0.5)")
    ap.add_argument("--consecutive", type=int, default=2)
    ap.add_argument("--plot", help="with --sequence: save a timeline PNG here")
    ap.add_argument("--cache", default="data/cache", help="resized-image cache folder ('' to disable)")
    args = ap.parse_args(argv)

    if not args.images and not args.sequence:
        ap.error("give one or more image files, or --sequence FOLDER")

    model = load_model(args.model)
    threshold = args.threshold if args.threshold is not None else getattr(model, "threshold_", 0.5)
    cache = args.cache or None
    print(f"Model: {model.name}   threshold: {threshold:.3f}\n")

    if args.images and (getattr(model, "reference_gap_s_", None) or getattr(model, "tile_features_", False)):
        print(f"{model.name} compares frames over time, so it can't score single images. "
              "Use --sequence FOLDER, or a model without '-ref10' or '-tiles' in its name.")
        return 2
    for img in args.images:
        r = predict_image(img, model, threshold, cache_dir=cache)
        verdict = "SMOKE   " if r["smoke"] else "no smoke"
        print(f"{verdict}  confidence {r['confidence']:6.1%}  {img}")

    if args.sequence:
        res = predict_sequence(args.sequence, model, threshold, args.consecutive, cache_dir=cache)
        print(f"{'min':>5}  {'P(smoke)':>8}  flagged")
        for f in res.frames:
            bar = "#" * int(round(f["confidence"] * 20))
            if f.get("warmup"):
                print(f"{f['offset_s'] / 60:+5.0f}  {'warm-up':>8}")
                continue
            print(f"{f['offset_s'] / 60:+5.0f}  {f['confidence']:8.1%}  {'*' if f['smoke'] else ' '}  {bar}")
        print("\n" + res.summary())
        if args.plot:
            from src.evaluation.plots import plot_sequence_timeline

            print(f"Timeline saved to {plot_sequence_timeline(res, args.plot)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
