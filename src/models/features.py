"""Turn images into numbers the classic ML models can use.

Owner: Machine-Learning / Model Lead (prototype implementation)

Logistic regression, KNN, SVM and tree ensembles can't use raw 224x224x3 images
well (150,528 numbers per image, most of them irrelevant), so every model in this
project uses the same ~360 hand-designed features per image:

  1. A 16x16 grayscale thumbnail (256): the overall layout of the scene.
  2. Brightness and saturation histograms (16): smoke is grey-white and low-saturation.
  3. A 4x4 grid of local statistics (80): per cell, mean and spread of brightness,
     mean saturation, edge strength, and the share of "smoke-coloured" pixels
     (low saturation, mid-to-high brightness). Smoke shows up in one region first.
  4. Whole-image summaries (9): mean/std of each colour channel, edge strength,
     edge density, and the smoke-coloured share.

Works for any image size, so the tests can use tiny images.
"""

from __future__ import annotations

import numpy as np

THUMB = 16
GRID = 4
HIST_BINS = 8
CHUNK = 256

# "Smoke-coloured": greyish (low saturation) and not dark, not blown-out white.
SMOKE_MAX_SAT = 0.18
SMOKE_VALUE_RANGE = (0.35, 0.92)
EDGE_THRESHOLD = 0.08


def _block_mean(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Average a (n, H, W) batch down to (n, rows, cols) using block means."""
    n, h, w = a.shape
    rows, cols = min(rows, h), min(cols, w)
    r_edges = np.linspace(0, h, rows + 1).astype(int)
    c_edges = np.linspace(0, w, cols + 1).astype(int)
    out = np.add.reduceat(np.add.reduceat(a, r_edges[:-1], axis=1), c_edges[:-1], axis=2)
    counts = np.outer(np.diff(r_edges), np.diff(c_edges))
    return out / counts


def _pad_to(a: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Pad a (n, r, c) grid with edge values up to (n, rows, cols) for very small images."""
    n, r, c = a.shape
    if (r, c) == (rows, cols):
        return a
    return np.pad(a, ((0, 0), (0, rows - r), (0, cols - c)), mode="edge")


def _features_chunk(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32, copy=False)
    n = X.shape[0]
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    vmax = X.max(axis=-1)
    vmin = X.min(axis=-1)
    sat = np.where(vmax > 1e-6, (vmax - vmin) / np.maximum(vmax, 1e-6), 0.0)

    gy = np.zeros_like(gray)
    gx = np.zeros_like(gray)
    gy[:, 1:, :] = np.abs(np.diff(gray, axis=1))
    gx[:, :, 1:] = np.abs(np.diff(gray, axis=2))
    grad = gx + gy

    smoke_like = ((sat < SMOKE_MAX_SAT) & (vmax > SMOKE_VALUE_RANGE[0])
                  & (vmax < SMOKE_VALUE_RANGE[1])).astype(np.float32)

    # 1. thumbnail
    thumb = _pad_to(_block_mean(gray, THUMB, THUMB), THUMB, THUMB).reshape(n, -1)

    # 2. histograms
    edges = np.linspace(0, 1, HIST_BINS + 1)
    def hist(a):
        idx = np.clip(np.digitize(a.reshape(n, -1), edges[1:-1]), 0, HIST_BINS - 1)
        return np.stack([np.bincount(row, minlength=HIST_BINS) for row in idx]) / idx.shape[1]
    hists = np.hstack([hist(gray), hist(sat)])

    # 3. grid statistics
    def grid(a):
        return _pad_to(_block_mean(a, GRID, GRID), GRID, GRID).reshape(n, -1)
    g_mean = grid(gray)
    g_std = np.sqrt(np.maximum(grid(gray ** 2) - g_mean ** 2, 0))
    grid_feats = np.hstack([g_mean, g_std, grid(sat), grid(grad), grid(smoke_like)])

    # 4. global summaries
    flat = X.reshape(n, -1, 3)
    glob = np.hstack([
        flat.mean(axis=1), flat.std(axis=1),
        grad.reshape(n, -1).mean(axis=1, keepdims=True),
        (grad > EDGE_THRESHOLD).reshape(n, -1).mean(axis=1, keepdims=True),
        smoke_like.reshape(n, -1).mean(axis=1, keepdims=True),
    ])
    return np.hstack([thumb, hists, grid_feats, glob]).astype(np.float32)


def extract_features(X: np.ndarray) -> np.ndarray:
    """(n, H, W, 3) images in [0, 1] -> (n, n_features) float32 feature matrix."""
    X = np.asarray(X)
    if X.ndim == 3:
        X = X[None]
    if X.ndim != 4 or X.shape[-1] != 3:
        raise ValueError(f"Expected images shaped (n, H, W, 3), got {X.shape}")
    return np.vstack([_features_chunk(X[i:i + CHUNK]) for i in range(0, len(X), CHUNK)])


def n_features() -> int:
    return THUMB * THUMB + 2 * HIST_BINS + 5 * GRID * GRID + 9


# ---------------------------------------------------------------------------
# "With reference frame" features (experiment): HPWREN cameras don't move, so
# comparing a frame to the same view from REFERENCE_GAP_S earlier shows what is
# NEW in the scene, like a smoke plume, instead of what the scene always looks like.
# ---------------------------------------------------------------------------

REFERENCE_GAP_S = 600  # compare with the frame from 10 minutes earlier


def reference_indices(event_ids, offsets, gap_s: int = REFERENCE_GAP_S) -> np.ndarray:
    """For each frame, the index of the same camera's frame from about `gap_s` earlier.

    Uses the latest frame at least `gap_s` older; frames too early in their sequence use
    the sequence's first frame (for the very first frame, itself).
    """
    event_ids = list(event_ids)
    offsets = np.asarray(offsets)
    ref = np.empty(len(offsets), dtype=int)
    by_event: dict[str, list[int]] = {}
    for i, e in enumerate(event_ids):
        by_event.setdefault(e, []).append(i)
    for idxs in by_event.values():
        idxs = sorted(idxs, key=lambda i: offsets[i])
        for i in idxs:
            older = [j for j in idxs if offsets[j] <= offsets[i] - gap_s]
            ref[i] = older[-1] if older else idxs[0]
    return ref


def with_reference(F: np.ndarray, ref_idx: np.ndarray) -> np.ndarray:
    """Append (frame features - reference frame features) to each frame's features."""
    F = np.asarray(F, dtype=np.float32)
    return np.hstack([F, F - F[ref_idx]])
