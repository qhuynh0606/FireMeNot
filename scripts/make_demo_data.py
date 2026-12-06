"""Generate a small SYNTHETIC FIgLib-style dataset for testing the code without the 4 GB download.

These are fake, computer-drawn scenes, NOT real wildfire photos. Never report results on them
as project results. They exist so anyone can check that the pipeline runs end to end:

    python scripts/make_demo_data.py --out data/demo_figlib
    python scripts/run_experiments.py --data data/demo_figlib --index "" --cache "" \
        --out results_demo --models-dir models_demo

Each fake "fire" is a fixed camera view (sky, ridgelines, a black HPWREN-style header bar)
with lighting that depends on time of day. Some fires have clouds or haze (things that look a
bit like smoke). After ignition, a faint grey plume rises from a ridge and grows.
Files follow the real FIgLib naming: <fire folder>/<timestamp>_<offset>.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CAMERAS = ["hp-n-mobo-c", "lp-s-mobo-c", "om-e-mobo-c", "sm-w-mobo-c", "rm-n-mobo-c", "bh-w-mobo-c"]
W, H = 480, 320


def _blob(h, w, cy, cx, ry, rx):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2))


def make_scene(rng: np.random.Generator):
    """Static parts of one camera view."""
    yy = np.linspace(0, 1, H)[:, None]
    sky_top = rng.uniform([0.25, 0.45, 0.75], [0.45, 0.6, 0.95])
    sky_bottom = rng.uniform([0.7, 0.75, 0.8], [0.9, 0.9, 0.95])
    sky = sky_top * (1 - yy[..., None]) + sky_bottom * yy[..., None]
    sky = np.broadcast_to(sky, (H, W, 3)).copy()

    ridges = []
    img = sky
    for k, base in enumerate(sorted(rng.uniform(0.45, 0.8, size=3))):
        x = np.arange(W)
        line = base * H + sum(rng.uniform(5, 25) * np.sin(x / rng.uniform(20, 120) + rng.uniform(0, 6))
                              for _ in range(3))
        mask = (np.arange(H)[:, None] > line[None, :])[..., None]
        color = rng.uniform([0.2, 0.25, 0.1], [0.45, 0.45, 0.25]) * (1 - 0.15 * k)
        texture = rng.normal(0, 0.04, (H, W, 1))
        img = np.where(mask, color + texture, img)
        ridges.append(line)
    return img, ridges[0]


def render_frame(scene, ridge, offset_s, fire_rng_state, has_clouds, haze, hour, frame_rng):
    img = scene.copy()
    rng = np.random.default_rng(fire_rng_state)
    # lighting by time of day
    light = 0.55 + 0.45 * np.sin(np.pi * np.clip((hour - 5) / 15, 0, 1))
    img = img * light

    if has_clouds:
        for _ in range(3):
            cy, cx = rng.uniform(0.08, 0.3) * H, rng.uniform(0, W)
            cx = (cx + offset_s / 60 * 1.5) % W
            a = 0.55 * _blob(H, W, cy, cx, rng.uniform(10, 25), rng.uniform(40, 90))
            img = img * (1 - a[..., None]) + np.array([0.92, 0.92, 0.95]) * light * a[..., None]

    if offset_s > 0:
        ix = int(rng.uniform(0.2, 0.8) * W)
        iy = float(ridge[ix])
        minutes = offset_s / 60
        height = 6 + 7 * np.sqrt(minutes)
        width = 3 + 2.2 * np.sqrt(minutes)
        alpha = min(0.6, 0.12 + 0.03 * minutes)
        plume = np.zeros((H, W))
        for j in range(6):
            t = j / 5
            plume += _blob(H, W, iy - t * height, ix + t * minutes * 0.8,
                           width * (0.6 + t), width * (0.8 + t))
        a = np.clip(plume, 0, 1) * alpha
        smoke_color = np.array([0.78, 0.77, 0.76]) * (0.6 + 0.4 * light)
        img = img * (1 - a[..., None]) + smoke_color * a[..., None]

    if haze:
        img = img * (1 - haze) + np.array([0.75, 0.75, 0.78]) * light * haze

    img = img + frame_rng.normal(0, 0.015, img.shape)
    img[:18] = 0.02  # HPWREN-style black header bar
    img[5:12, 10:200:7] = 0.9
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/demo_figlib")
    ap.add_argument("--fires", type=int, default=40)
    ap.add_argument("--step-min", type=int, default=2, help="minutes between frames")
    ap.add_argument("--seed", type=int, default=450)
    args = ap.parse_args(argv)

    from PIL import Image

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    offsets = range(-2400, 2401, args.step_min * 60)
    for f in range(args.fires):
        cam = CAMERAS[f % len(CAMERAS)]
        hour = float(rng.uniform(6, 19))
        day = 1_560_000_000 + f * 86_400
        ts0 = int(day - (day % 86_400) + (hour + 7) * 3600)  # UTC = Pacific + 7 (summer)
        folder = out / f"2019{(f % 12) + 1:02d}{(f % 27) + 1:02d}_DEMO{f:02d}_{cam}"
        folder.mkdir(parents=True, exist_ok=True)
        scene, ridge = make_scene(rng)
        has_clouds = rng.random() < 0.35
        haze = float(rng.uniform(0.15, 0.35)) if rng.random() < 0.25 else 0.0
        state = int(rng.integers(1 << 30))
        for off in offsets:
            arr = render_frame(scene, ridge, off, state, has_clouds, haze, hour, rng)
            Image.fromarray(arr).save(folder / f"{ts0}_{off:+06d}.jpg", quality=90)
        print(f"\r  {f + 1}/{args.fires} fires", end="", flush=True)
    print(f"\nSynthetic demo data written to {out} (NOT real images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
