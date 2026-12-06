"""Single-image CNN / transfer-learning model.

Owner: Machine-Learning / Model Lead (prototype)

A pretrained ImageNet ResNet18 (frozen) describes the whole 224x224 image with 512 numbers,
and logistic regression is trained on that. It works on a single photo, unlike the
stronger sequence models in src/models/cnn_tiles.py (`--feature-sets cnn`), which look at
high-resolution tiles and how they changed.

Needs PyTorch (pip install -r requirements-cnn.txt). Without it, fit() raises
NotImplementedError so the rest of the project (and CI) runs without PyTorch.
"""

from __future__ import annotations

import numpy as np

from .base import SmokeClassifier


class CNNModel(SmokeClassifier):
    name = "cnn-transfer"

    def __init__(self, backbone: str = "resnet18", C: float = 0.1):
        self.backbone = backbone
        self.C = C

    def _embed(self, X: np.ndarray) -> np.ndarray:
        try:
            from .cnn_tiles import embed_tiles, require_torch

            require_torch()
        except ImportError as e:
            raise NotImplementedError(f"cnn-transfer needs PyTorch: {e}") from e
        X = np.asarray(X)
        if X.shape[1:3] != (224, 224):
            from PIL import Image

            X = np.stack([np.asarray(Image.fromarray((x * 255).astype(np.uint8)).resize((224, 224)))
                          for x in X]).astype(np.float32) / 255.0
        return embed_tiles((np.clip(X, 0, 1) * 255).astype(np.uint8), self.backbone)

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        E = self._embed(X)
        y = np.asarray(y).astype(int)
        self.single_class_ = int(y[0]) if len(np.unique(y)) < 2 else None
        if self.single_class_ is None:
            self.clf_ = make_pipeline(StandardScaler(), LogisticRegression(
                C=self.C, class_weight="balanced", max_iter=3000)).fit(E, y)
        return self

    def predict_proba(self, X):
        E = self._embed(X)
        if getattr(self, "single_class_", None) is not None:
            return np.full(len(E), float(self.single_class_))
        p = self.clf_.predict_proba(E)
        return p[:, list(self.clf_.classes_).index(1)].astype(float)
