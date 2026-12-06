"""High-resolution tile change features: what is NEW in each part of the frame.

Owner: Machine-Learning / Model Lead (prototype v2)

Why: on real FIgLib frames (2048-3072 px wide) a young plume covers a tiny patch of the
image. Shrunk to 224x224 it disappears, and whole-image features end up describing the
scenery of each fire instead of smoke. HPWREN cameras don't move, so instead we:

  1. Work at 1024x768 (about 5x the detail of 224x224).
  2. Compare each frame with the same camera 5 and 10 minutes earlier, pixel by pixel.
  3. Split the frame into a 16 x 12 grid of tiles and measure the change in each tile,
     minus the typical change across the frame (so lighting shifts and noise cancel out).
  4. Keep ~30 numbers per frame: the strongest local changes, where they are (top /
     middle / bottom third of the image), and whether the changed area got greyer
     (smoke) or not.

These features don't describe the scenery at all, so models can't memorize each fire.
They need the frames before each image, so they work on sequences (as a fixed camera
would see them), not on single photos.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

WORK_SIZE = (1024, 768)   # (width, height) frames are resized to
POOL = 2                  # average 2x2 pixels first to reduce sensor noise -> 512x384
TILE_ROWS, TILE_COLS = 12, 16
GAPS_S = (300, 600)       # compare with 5 and 10 minutes earlier
HEADER_ROWS = 1           # skip the top tile row: it holds the HPWREN timestamp text
PIXEL_CHANGE = 0.04       # brightness change (0-1 scale) that counts as "changed"
STEADY_FRAMES = 3         # "steady" change: the same tile changed in each of the last 3 frames

FEATURE_NAMES: list[str] = []


def _names():
    out = []
    for g in GAPS_S:
        p = f"d{g // 60}m_"
        out += [p + n for n in (
            "tile_max", "tile_top3", "tile_p90", "global_mean", "global_std",
            "frac_max", "frac_top3", "grey_max", "grey_top3", "argmax_row",
            "band_top", "band_mid", "band_bot", "frac_band_top", "frac_band_mid", "frac_band_bot",
            "argmax_dbright", "argmax_dsat")]
    out += ["persist_max", "persist_top3", "persist_band_mid", "persist_band_bot"]
    out += ["steady3_max", "steady3_top3", "steady3_band_mid", "steady3_band_bot"]
    return out


FEATURE_NAMES = _names()


def load_work_image(path: str | Path) -> np.ndarray:
    """Decode a frame straight to working size. Returns uint8 (H, W, 3)."""
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few FIgLib JPEGs are cut short; keep what is there

    with Image.open(path) as im:
        im.draft("RGB", WORK_SIZE)
        return np.asarray(im.convert("RGB").resize(WORK_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)


def frame_planes(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """uint8 image -> (brightness, saturation), each pooled 2x2 to (384, 512) float32."""
    x = img.astype(np.float32) / 255.0
    h, w = x.shape[0] // POOL * POOL, x.shape[1] // POOL * POOL
    x = x[:h, :w].reshape(h // POOL, POOL, w // POOL, POOL, 3).mean(axis=(1, 3))
    vmax, vmin = x.max(axis=-1), x.min(axis=-1)
    gray = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    sat = np.where(vmax > 1e-3, (vmax - vmin) / np.maximum(vmax, 1e-3), 0.0).astype(np.float32)
    return gray.astype(np.float32), sat


def _tile_mean(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    th, tw = h // TILE_ROWS, w // TILE_COLS
    return a[:th * TILE_ROWS, :tw * TILE_COLS].reshape(TILE_ROWS, th, TILE_COLS, tw).mean(axis=(1, 3))


def _top(a: np.ndarray, k: int = 3) -> float:
    flat = np.sort(a.ravel())
    return float(flat[-k:].mean())


def _bands(a: np.ndarray) -> list[float]:
    rows = np.array_split(np.arange(a.shape[0]), 3)
    return [float(a[r].max()) for r in rows]


def pair_features(cur, ref) -> tuple[list[float], np.ndarray]:
    """Change features between the current frame and a reference frame (same camera)."""
    g, s = cur
    gr, sr = ref
    diff = np.abs(g - gr)
    tiles = _tile_mean(diff)[HEADER_ROWS:]
    base = float(np.median(tiles))
    rel = tiles - base                                   # change beyond the frame-wide norm
    frac = _tile_mean((diff - base) > PIXEL_CHANGE)[HEADER_ROWS:]
    dbright = (_tile_mean(g) - _tile_mean(gr))[HEADER_ROWS:]
    dsat = (_tile_mean(s) - _tile_mean(sr))[HEADER_ROWS:]
    grey = rel * (dsat < 0)                              # changed AND got greyer: smoke-like
    r, _ = np.unravel_index(int(np.argmax(rel)), rel.shape)
    i = np.unravel_index(int(np.argmax(rel)), rel.shape)
    feats = [
        float(rel.max()), _top(rel), float(np.percentile(rel, 90)), float(tiles.mean()), float(tiles.std()),
        float(frac.max()), _top(frac), float(grey.max()), _top(grey), r / max(rel.shape[0] - 1, 1),
        *_bands(rel), *_bands(frac), float(dbright[i]), float(dsat[i]),
    ]
    return feats, rel


def sequence_features(paths_and_offsets: list[tuple[Path, int]]) -> np.ndarray:
    """Features for every frame of ONE fire sequence. Input sorted or not; output in input order."""
    order = sorted(range(len(paths_and_offsets)), key=lambda i: paths_and_offsets[i][1])
    offsets = np.array([paths_and_offsets[i][1] for i in order])
    planes = [frame_planes(load_work_image(paths_and_offsets[i][0])) for i in order]

    rows, rel10_maps = [], []
    for k in range(len(order)):
        feats, rels = [], []
        for gap in GAPS_S:
            older = np.nonzero(offsets <= offsets[k] - gap)[0]
            j = int(older[-1]) if len(older) else 0
            f, rel = pair_features(planes[k], planes[j])
            feats += f
            rels.append(rel)
        persist = np.minimum(*rels)                      # changed vs BOTH 5 and 10 min ago
        feats += [float(persist.max()), _top(persist), *_bands(persist)[1:]]
        # Changed in the SAME tile for STEADY_FRAMES frames in a row: a plume stays put and
        # grows, while clouds and shadows drift from tile to tile.
        rel10_maps.append(rels[-1])
        steady = np.minimum.reduce(rel10_maps[-STEADY_FRAMES:])
        feats += [float(steady.max()), _top(steady), *_bands(steady)[1:]]
        rows.append(feats)

    out = np.empty((len(order), len(FEATURE_NAMES)), dtype=np.float32)
    for k, i in enumerate(order):
        out[i] = rows[k]
    return out


def cached_sequence_features(fire_dir: Path, files_and_offsets: list[tuple[str, int]],
                             cache_dir: Path | None) -> np.ndarray:
    """sequence_features with an on-disk cache per fire (decoding full-size frames is slow)."""
    paths = [(fire_dir / f, o) for f, o in files_and_offsets]
    if cache_dir is None:
        return sequence_features(paths)
    key = hashlib.sha1(repr((str(fire_dir.resolve()), files_and_offsets, WORK_SIZE, POOL, TILE_ROWS,
                             TILE_COLS, GAPS_S, HEADER_ROWS, PIXEL_CHANGE, STEADY_FRAMES,
                             len(FEATURE_NAMES))).encode())
    cache = Path(cache_dir) / "tiles" / f"{fire_dir.name}_{key.hexdigest()[:12]}.npy"
    if cache.exists():
        return np.load(cache)
    F = sequence_features(paths)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, F)
    return F


# ---------------------------------------------------------------------------
# History normalization. Each camera has its own "normal" amount of change (clouds,
# sun, wind, exposure), so raw change values can't be compared across cameras. Each
# frame is measured against the SAME camera's previous HISTORY_FRAMES frames ("how
# unusual is this change for this camera right now?"). Only past frames are used, so
# this works the same way in a live deployment.
#
# Every frame needs a FULL history window. An early version allowed partial windows,
# and since early frames are all "no smoke", models learned "how far into the sequence"
# instead of smoke: cross-validated ROC AUC looked like ~0.79 but was ~0.62-0.66 once
# fixed. run_experiments.py therefore skips each fire's first frames (--warmup-frames).
# Honest result on the validation fires: ~0.69 AUC (random forest), vs ~0.5-0.6 for the
# single-image features.
# ---------------------------------------------------------------------------

HISTORY_FRAMES = 10   # compare with the previous 10 frames (~10 minutes)
SMOOTH_FRAMES = 3     # also average the last 3 frames: a real plume keeps growing
MIN_HISTORY = HISTORY_FRAMES  # frames before this get 0; experiments skip them (warm-up)
Z_CLIP = 20.0

MODEL_FEATURE_NAMES = [f"z_{n}" for n in FEATURE_NAMES] + [f"z{SMOOTH_FRAMES}_{n}" for n in FEATURE_NAMES]


def history_normalize(raw: np.ndarray, offsets) -> np.ndarray:
    """Raw tile features of ONE sequence -> how unusual each frame is for this camera.

    For each frame: (value - median of the previous HISTORY_FRAMES frames) / their spread,
    plus the average of that over the last SMOOTH_FRAMES frames. Output in input order.
    """
    raw = np.asarray(raw, dtype=np.float32)
    order = np.argsort(np.asarray(offsets), kind="stable")
    R = raw[order]
    Z = np.zeros_like(R)
    for j in range(len(R)):
        past = R[max(0, j - HISTORY_FRAMES):j]
        if len(past) < MIN_HISTORY:
            continue
        med = np.median(past, axis=0)
        spread = past.std(axis=0) + 1e-3 * (np.abs(med) + 1e-3) + 1e-4
        Z[j] = np.clip((R[j] - med) / spread, -Z_CLIP, Z_CLIP)
    S = np.stack([Z[max(0, j - SMOOTH_FRAMES + 1):j + 1].mean(axis=0) for j in range(len(Z))])
    out = np.empty((len(R), 2 * R.shape[1]), dtype=np.float32)
    out[order] = np.hstack([Z, S])
    return out
