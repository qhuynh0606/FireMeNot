"""Pretrained-CNN tile features (transfer learning).

Owner: Machine-Learning / Model Lead (prototype)

The approach follows SmokeyNet (the FIgLib authors' model), simplified so it runs on a
laptop: a CNN pretrained on ImageNet already knows what haze, cloud, smoke-like texture and
terrain look like, so we use it as a frozen feature extractor instead of training one.

  1. Each frame is resized to 1344x896 and cut into a 6x4 grid of 224x224 tiles
     (about 3x the detail of shrinking the whole frame to 224x224).
  2. A pretrained ResNet18 (or MobileNetV3) turns each tile into a vector describing what
     the tile contains (512 numbers for ResNet18).
  3. Each tile is compared with the SAME tile 10 minutes earlier: HPWREN cameras don't move,
     so a large change in what the CNN sees in one tile is a sign of something new.
  4. Per frame we keep: the strongest tile appearance (max over tiles), the change vector of
     the tile that changed most, and change statistics, which are also measured against
     the camera's own previous 10 frames (see tiles.history_normalize).

Our usual classifiers (logistic regression, KNN, SVM, random forest, boosting, ensemble)
are trained on top. Requires PyTorch: pip install -r requirements-cnn.txt
(Colab already has it). Uses a GPU automatically when one is available.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

WORK_SIZE = (1344, 896)          # (width, height): 6 x 4 tiles of 224 px
TILE = 224
GRID = (WORK_SIZE[1] // TILE, WORK_SIZE[0] // TILE)   # (rows, cols) = (4, 6)
GAP_S = 600                      # compare each tile with 10 minutes earlier
BATCH = 64
BACKBONES = {"resnet18": 512, "mobilenet_v3_small": 576, "efficientnet_b0": 1280}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Set FIREMENOT_RANDOM_WEIGHTS=1 to skip downloading pretrained weights (tests / offline only;
# features from an untrained network are meaningless).
RANDOM_WEIGHTS_ENV = "FIREMENOT_RANDOM_WEIGHTS"

N_STATS = 12


def stat_names() -> list[str]:
    return ["chg_max", "chg_top3", "chg_mean", "chg_std", "chg_argmax_row", "chg_band_top",
            "chg_band_mid", "chg_band_bot", "cos_max", "cos_top3", "cos_mean", "steady3_max"]


def feature_names(backbone: str = "resnet18") -> list[str]:
    d = BACKBONES[backbone]
    return ([f"emb_max_{i}" for i in range(d)] + [f"chg_vec_{i}" for i in range(d)]
            + [f"z_{n}" for n in stat_names()] + [f"z3_{n}" for n in stat_names()])


def require_torch():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as e:
        raise ImportError("The CNN features need PyTorch: pip install -r requirements-cnn.txt "
                          "(already installed on Google Colab).") from e


def pick_device(device: str | None = None):
    import torch

    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


_BACKBONE_CACHE: dict = {}


def load_backbone(name: str = "resnet18", device=None):
    """Pretrained ImageNet CNN with its classification layer removed. Cached per process."""
    require_torch()
    import torch
    from torchvision import models

    if name not in BACKBONES:
        raise ValueError(f"backbone must be one of {sorted(BACKBONES)}")
    device = pick_device(device) if not hasattr(device, "type") else device
    random_weights = os.environ.get(RANDOM_WEIGHTS_ENV) == "1"
    key = (name, str(device), random_weights)
    if key in _BACKBONE_CACHE:
        return _BACKBONE_CACHE[key]

    weights = None if random_weights else "DEFAULT"
    try:
        net = getattr(models, name)(weights=weights)
    except Exception as e:  # noqa: BLE001 - usually a failed weights download
        raise RuntimeError(f"Couldn't load pretrained {name} weights (needs internet the first time; "
                           f"they're cached afterwards): {e}") from e
    if name == "resnet18":
        net.fc = torch.nn.Identity()
    else:
        net.classifier = torch.nn.Identity()
    net.eval().to(device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    _BACKBONE_CACHE[key] = (net, device)
    return net, device


def load_frame(path) -> np.ndarray:
    from PIL import Image, ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as im:
        im.draft("RGB", WORK_SIZE)
        return np.asarray(im.convert("RGB").resize(WORK_SIZE, Image.Resampling.BILINEAR), dtype=np.uint8)


def to_tiles(img: np.ndarray) -> np.ndarray:
    """(896, 1344, 3) uint8 -> (24, 224, 224, 3) tiles, row by row."""
    rows, cols = GRID
    t = img[:rows * TILE, :cols * TILE].reshape(rows, TILE, cols, TILE, 3).swapaxes(1, 2)
    return t.reshape(rows * cols, TILE, TILE, 3)


def embed_tiles(tiles: np.ndarray, backbone: str = "resnet18", device=None) -> np.ndarray:
    """(n, 224, 224, 3) uint8 tiles -> (n, D) float32 CNN embeddings."""
    import torch

    net, device = load_backbone(backbone, device)
    out = []
    with torch.inference_mode():
        for i in range(0, len(tiles), BATCH):
            x = (tiles[i:i + BATCH].astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            xt = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
            out.append(net(xt).float().cpu().numpy())
    return np.vstack(out)


def _top(a, k=3):
    return float(np.sort(a.ravel())[-k:].mean())


def _bands(a):
    return [float(a[r].max()) for r in np.array_split(np.arange(a.shape[0]), 3)]


def sequence_features_from_embeddings(E: np.ndarray, offsets) -> np.ndarray:
    """(frames, tiles, D) embeddings of ONE sequence (any order) -> per-frame features (same order)."""
    from .tiles import history_normalize

    offsets = np.asarray(offsets)
    order = np.argsort(offsets, kind="stable")
    E = E[order].astype(np.float32)
    offs = offsets[order]
    n, t, d = E.shape
    rows, cols = GRID
    unit = E / (np.linalg.norm(E, axis=2, keepdims=True) + 1e-6)

    app = np.empty((n, d), np.float32)
    vec = np.empty((n, d), np.float32)
    stats = np.empty((n, N_STATS), np.float32)
    chg_maps = []
    for k in range(n):
        older = np.nonzero(offs <= offs[k] - GAP_S)[0]
        j = int(older[-1]) if len(older) else 0
        diff = E[k] - E[j]                                   # (tiles, D)
        mag = np.linalg.norm(diff, axis=1)
        mag = (mag - np.median(mag)).reshape(rows, cols)     # change beyond the frame-wide norm
        cos = (1 - (unit[k] * unit[j]).sum(axis=1)).reshape(rows, cols)
        chg_maps.append(mag)
        steady = np.minimum.reduce(chg_maps[-3:])            # same tile changed 3 frames running
        r, c = np.unravel_index(int(np.argmax(mag)), mag.shape)
        app[k] = E[k].max(axis=0)
        vec[k] = diff[r * cols + c]
        stats[k] = [mag.max(), _top(mag), mag.mean(), mag.std(), r / max(rows - 1, 1), *_bands(mag),
                    cos.max(), _top(cos), cos.mean(), steady.max()]

    out = np.empty((n, 2 * d + 2 * N_STATS), np.float32)
    out[order] = np.hstack([app, vec, history_normalize(stats, offs)])
    return out


def sequence_embeddings(paths_and_offsets, backbone: str = "resnet18", device=None) -> np.ndarray:
    """(frames, tiles, D) embeddings for one sequence, in input order."""
    embs = []
    for path, _ in paths_and_offsets:
        embs.append(embed_tiles(to_tiles(load_frame(path)), backbone, device).astype(np.float16))
    return np.stack(embs)


def cached_sequence_features(fire_dir: Path, files_and_offsets: list[tuple[str, int]],
                             cache_dir: Path | None, backbone: str = "resnet18", device=None) -> np.ndarray:
    """Features for one fire. The slow part (CNN embeddings) is cached on disk per fire."""
    paths = [(Path(fire_dir) / f, o) for f, o in files_and_offsets]
    offsets = [o for _, o in files_and_offsets]
    if cache_dir is None:
        return sequence_features_from_embeddings(sequence_embeddings(paths, backbone, device), offsets)
    random_w = os.environ.get(RANDOM_WEIGHTS_ENV) == "1"
    key = hashlib.sha1(repr((str(Path(fire_dir).resolve()), files_and_offsets, WORK_SIZE, TILE, backbone,
                             random_w)).encode()).hexdigest()[:12]
    cache = Path(cache_dir) / "cnn" / f"{Path(fire_dir).name}_{backbone}_{key}.npy"
    if cache.exists():
        E = np.load(cache)
    else:
        E = sequence_embeddings(paths, backbone, device)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, E)
    return sequence_features_from_embeddings(E, offsets)
