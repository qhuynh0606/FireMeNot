import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _no_weight_downloads(monkeypatch):
    """Tests never download pretrained CNN weights (CI has no PyTorch; offline machines can't)."""
    monkeypatch.setenv("FIREMENOT_RANDOM_WEIGHTS", "1")


@pytest.fixture
def fake_figlib(tmp_path):
    """A tiny dataset laid out like FIgLib: 10 fire events, 8 frames each.

    Frames before ignition are dark; frames after are brighter on top (the "smoke").
    Returns the dataset root.
    """
    from PIL import Image

    root = tmp_path / "figlib"
    rng = np.random.default_rng(0)
    cameras = ["hp-n-mobo-c", "lp-s-iqeye", "sm-e-mobo-c"]
    for e in range(10):
        event = root / f"2019{e + 1:02d}15_FIRE_{cameras[e % 3]}"
        event.mkdir(parents=True)
        base_ts = 1_560_000_000 + e * 86_400 + (e % 4) * 4 * 3600
        for offset in (-240, -180, -120, -60, 60, 120, 240, 600):
            arr = (rng.random((48, 64, 3)) * 90).astype(np.uint8)
            if offset > 0:
                arr[:24] += 120
            Image.fromarray(arr).save(event / f"{base_ts + offset}_{offset:+06d}.jpg")
    return root
