"""Turn a trained model into a usable prediction / alert.

Owner: Software Integration Lead (prototype implementation)

predict_image(path, model, threshold) -> {
    "smoke": bool,          # True if P(smoke) >= threshold
    "confidence": float,    # P(smoke), in [0, 1]
    "threshold": float,
    "image": str,           # the input path
}

predict_sequence(folder, model, ...) replays a FIgLib fire sequence frame by frame,
the way a fixed camera would see it, and reports when an alert would have fired.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.evaluation.data_checks import FIGLIB_NAME
from src.models.base import SmokeClassifier
from src.preprocessing.pipeline import load_image


def needs_sequence(model) -> bool:
    """True for models that compare frames over time (they can't score a lone photo)."""
    return bool(getattr(model, "reference_gap_s_", None) or getattr(model, "tile_features_", False)
                or getattr(model, "cnn_backbone_", None))


def predict_image(path: str | Path, model: SmokeClassifier, threshold: float = 0.5,
                  cache_dir: str | Path | None = None) -> dict:
    """Load + preprocess one image, run the model, and return the prediction."""
    if needs_sequence(model):
        raise ValueError(f"{model.name} compares each frame with an earlier one from the same camera, "
                         "so it needs a whole sequence: use predict_sequence / --sequence.")
    image = load_image(path, cache_dir=cache_dir)
    confidence = float(np.asarray(model.predict_proba(image[None])).ravel()[0])
    return {
        "smoke": bool(confidence >= threshold),
        "confidence": confidence,
        "threshold": float(threshold),
        "image": str(path),
    }


@dataclass
class SequenceResult:
    fire: str
    threshold: float
    consecutive: int
    frames: list[dict] = field(default_factory=list)   # {"file", "offset_s", "confidence", "smoke"}
    alert_offset_s: int | None = None                   # first frame of the alert run
    false_alarm_frames: int = 0                         # frames before the fire flagged as smoke

    @property
    def detected(self) -> bool:
        return self.alert_offset_s is not None and self.alert_offset_s > 0

    @property
    def minutes_to_detection(self) -> float | None:
        return self.alert_offset_s / 60 if self.detected else None

    def summary(self) -> str:
        if self.alert_offset_s is None:
            return f"{self.fire}: no alert (smoke never flagged {self.consecutive} frames in a row)"
        if self.alert_offset_s <= 0:
            return (f"{self.fire}: FALSE ALARM {abs(self.alert_offset_s) / 60:.0f} min before smoke "
                    f"appeared ({self.false_alarm_frames} pre-fire frames flagged)")
        return (f"{self.fire}: ALERT {self.alert_offset_s / 60:.0f} min after smoke appeared "
                f"({self.false_alarm_frames} pre-fire frames flagged)")


def predict_sequence(folder: str | Path, model: SmokeClassifier, threshold: float = 0.5,
                     consecutive: int = 2, cache_dir: str | Path | None = None) -> SequenceResult:
    """Score every frame of one fire sequence in time order.

    An alert fires on the first run of `consecutive` frames at or above the threshold.
    Requiring 2 frames in a row filters out one-frame flukes (a passing cloud, glare)
    at the cost of at most one extra minute of delay.
    """
    folder = Path(folder)
    frames = []
    for p in folder.iterdir():
        m = FIGLIB_NAME.match(p.name)
        if m:
            frames.append((int(m.group("offset")), p))
    if not frames:
        raise ValueError(f"No FIgLib frames found in {folder}")
    frames.sort()

    gap = getattr(model, "reference_gap_s_", None)
    backbone = getattr(model, "cnn_backbone_", None)
    if backbone:
        from src.models import cnn_tiles

        emb = cnn_tiles.sequence_embeddings([(p, o) for o, p in frames], backbone)
        feats = cnn_tiles.sequence_features_from_embeddings(emb, [o for o, _ in frames])
        probs = np.asarray(model.predict_proba_features(feats))
    elif getattr(model, "tile_features_", False):
        from src.models.tiles import history_normalize, sequence_features

        raw = sequence_features([(p, o) for o, p in frames])
        probs = np.asarray(model.predict_proba_features(history_normalize(raw, [o for o, _ in frames])))
    elif gap:
        from src.models.features import extract_features, reference_indices, with_reference

        images = np.stack([load_image(p, cache_dir=cache_dir) for _, p in frames])
        ref = reference_indices([folder.name] * len(frames), [o for o, _ in frames], gap)
        probs = np.asarray(model.predict_proba_features(with_reference(extract_features(images), ref)))
    else:
        images = np.stack([load_image(p, cache_dir=cache_dir) for _, p in frames])
        probs = np.asarray(model.predict_proba(images), dtype=float)
    probs = probs.astype(float).ravel()

    # Time-based models need history: like a camera that just switched on, the first
    # frames are used to learn what's normal and are never flagged.
    warmup = 0
    if needs_sequence(model):
        from src.models.tiles import HISTORY_FRAMES

        warmup = HISTORY_FRAMES

    result = SequenceResult(fire=folder.name, threshold=threshold, consecutive=consecutive)
    run = 0
    for k, ((offset, p), prob) in enumerate(zip(frames, probs, strict=True)):
        warming = k < warmup
        flagged = bool(prob >= threshold) and not warming
        result.frames.append({"file": p.name, "offset_s": offset, "warmup": warming,
                              "confidence": float(prob), "smoke": flagged})
        if flagged and offset <= 0:
            result.false_alarm_frames += 1
        run = run + 1 if flagged else 0
        if run == consecutive and result.alert_offset_s is None:
            result.alert_offset_s = result.frames[-consecutive]["offset_s"]
    return result
