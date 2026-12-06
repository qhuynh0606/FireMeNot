"""Image loading, preprocessing, and dataset splits.

Owner: Dataset & Preprocessing Lead (prototype implementation)

Agreed contract (change it only by telling the whole team):
  * IMAGE_SIZE = (224, 224). Matches common pretrained CNNs.
  * load_image() returns float32 array, shape (224, 224, 3), values in [0, 1], RGB.
  * Splits are made BY FIRE EVENT, not by individual frame, so near-identical
    frames from the same fire never land in both train and test.
  * Splits must be reproducible: same seed -> same split.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

IMAGE_SIZE = (224, 224)
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 450


def _cache_file(path: Path, size: tuple[int, int], cache_dir: Path) -> Path:
    st = path.stat()
    key = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{size}"
    return cache_dir / f"{size[0]}x{size[1]}" / (hashlib.sha1(key.encode()).hexdigest() + ".npy")


def load_image(path: str | Path, size: tuple[int, int] = IMAGE_SIZE,
               cache_dir: str | Path | None = None) -> np.ndarray:
    """Load one image -> float32 RGB array of shape (size[1], size[0], 3) in [0, 1].

    FIgLib frames are full-resolution (up to ~3000 px wide), so decoding them is the
    slowest step in the whole project. Pass `cache_dir` (e.g. "data/cache") to keep a
    small resized copy of each image on disk; later loads read the copy instead.
    The cache is keyed on the file's path, size and modified time, so an edited image
    is re-read automatically.
    """
    path = Path(path)
    cached = _cache_file(path, size, Path(cache_dir)) if cache_dir is not None else None
    if cached is not None and cached.exists():
        return np.load(cached).astype(np.float32) / 255.0

    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few FIgLib JPEGs are cut short; keep what is there

    with Image.open(path) as im:
        im.draft("RGB", (size[0] * 2, size[1] * 2))  # JPEGs decode straight to a smaller size: much faster
        arr = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)

    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.save(cached, arr)
    return arr.astype(np.float32) / 255.0


def make_splits(event_ids: list[str], ratios: dict[str, float] = SPLIT_RATIOS,
                seed: int = SEED) -> dict[str, list[str]]:
    """Assign each FIRE EVENT (not each image) to train / val / test.

    Returns {"train": [event ids], "val": [...], "test": [...]}; every event
    appears in exactly one split. Val and test each get at least one event when
    there are 3 or more events.
    """
    events = [str(e) for e in np.random.default_rng(seed).permutation(sorted(set(event_ids)))]
    n = len(events)
    n_val = max(1, round(n * ratios["val"])) if n >= 3 else 0
    n_test = max(1, round(n * ratios["test"])) if n >= 3 else 0
    n_train = n - n_val - n_test
    return {
        "train": events[:n_train],
        "val": events[n_train:n_train + n_val],
        "test": events[n_train + n_val:],
    }


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random augmentation for TRAINING images only. Never augment val/test.

    Applies, each at random: horizontal flip, a crop of 85-100% of the frame resized
    back to full size, and a small brightness/contrast change. Smoke still looks like
    smoke after each of these, so labels stay valid. Same shape out, values in [0, 1].
    """
    out = image
    h, w = image.shape[:2]

    if rng.random() < 0.5:
        out = out[:, ::-1]

    if rng.random() < 0.5:
        scale = rng.uniform(0.85, 1.0)
        ch, cw = max(1, int(h * scale)), max(1, int(w * scale))
        y0 = int(rng.integers(0, h - ch + 1))
        x0 = int(rng.integers(0, w - cw + 1))
        crop = out[y0:y0 + ch, x0:x0 + cw]
        ys = np.linspace(0, ch - 1, h).round().astype(int)
        xs = np.linspace(0, cw - 1, w).round().astype(int)
        out = crop[ys][:, xs]

    if rng.random() < 0.5:
        contrast = rng.uniform(0.85, 1.15)
        brightness = rng.uniform(-0.08, 0.08)
        out = (out - 0.5) * contrast + 0.5 + brightness

    return np.clip(np.ascontiguousarray(out), 0.0, 1.0).astype(np.float32)
