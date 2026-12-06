"""Fine-tuned CNN (transfer learning with fine-tuning).

Owner: Machine-Learning / Model Lead

Unlike cnn.py / cnn_tiles.py (frozen pretrained CNN + classic classifiers), this model
RETRAINS the network: a pretrained ResNet18 (or MobileNetV3-Small) gets a new 1-output head,
  1. `freeze_epochs` epochs training only the new head (backbone frozen),
  2. the remaining epochs fine-tuning the whole network at a lower learning rate.

Used by scripts/train_cnn_diff.py on change images (now vs. 5 and 10 minutes earlier).

torch is imported inside the methods, so the rest of the project runs without it.
Install with: pip install -r requirements-cnn.txt
"""

from __future__ import annotations

import os

import numpy as np

from .base import SmokeClassifier

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TorchMissing(NotImplementedError):
    """Raised when torch isn't installed."""


def _import_torch():
    try:
        import torch
        import torchvision
    except ImportError as e:
        raise TorchMissing("torch/torchvision not installed: pip install -r requirements-cnn.txt") from e
    return torch, torchvision


class FineTunedCNN(SmokeClassifier):
    name = "cnn-finetune"
    defaults = {
        "backbone": "resnet18",     # or "mobilenet_v3_small" (smaller, faster)
        "pretrained": True,
        "epochs": 3,
        "freeze_epochs": 1,
        "batch_size": 32,
        "lr_head": 1e-3,
        "lr_finetune": 1e-4,
        "augment": True,            # random flips + brightness changes while training
        "seed": 450,
        "device": None,             # auto: cuda > mps (Mac GPU) > cpu
        "verbose": True,
    }

    def __init__(self, **kwargs):
        self.params = {**self.defaults, **kwargs}

    def _device(self, torch):
        if self.params["device"]:
            return torch.device(self.params["device"])
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _build_net(self, torch, torchvision):
        models = torchvision.models
        # Tests set FIREMENOT_RANDOM_WEIGHTS=1 so they never download weights
        pre = self.params["pretrained"] and not os.environ.get("FIREMENOT_RANDOM_WEIGHTS")
        if self.params["backbone"] == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pre else None)
            net.fc = torch.nn.Linear(net.fc.in_features, 1)
            head = net.fc
        elif self.params["backbone"] == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pre else None
            net = models.mobilenet_v3_small(weights=weights)
            net.classifier[-1] = torch.nn.Linear(net.classifier[-1].in_features, 1)
            head = net.classifier
        else:
            raise ValueError(f"unknown backbone {self.params['backbone']!r}")
        return net, head

    def _to_tensor(self, torch, X_batch):
        """numpy (b, H, W, 3) in [0, 1] -> normalized tensor (b, 3, H, W) on the device."""
        t = torch.from_numpy(np.ascontiguousarray(X_batch, dtype=np.float32)).permute(0, 3, 1, 2)
        t = t.to(self.device_)
        return (t - self.mean_) / self.std_

    def fit(self, X, y):
        torch, torchvision = _import_torch()
        p = self.params
        torch.manual_seed(p["seed"])
        rng = np.random.default_rng(p["seed"])

        self.device_ = self._device(torch)
        self.mean_ = torch.tensor(IMAGENET_MEAN, device=self.device_).view(1, 3, 1, 1)
        self.std_ = torch.tensor(IMAGENET_STD, device=self.device_).view(1, 3, 1, 1)
        self.net_, head = self._build_net(torch, torchvision)
        self.net_.to(self.device_)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        n_pos, n_neg = float(y.sum()), float(len(y) - y.sum())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=self.device_)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        self.history_ = []
        for epoch in range(p["epochs"]):
            frozen = epoch < p["freeze_epochs"]
            if epoch == 0 or epoch == p["freeze_epochs"]:
                for prm in self.net_.parameters():
                    prm.requires_grad = not frozen
                for prm in head.parameters():
                    prm.requires_grad = True
                trainable = [q for q in self.net_.parameters() if q.requires_grad]
                opt = torch.optim.AdamW(trainable, lr=p["lr_head"] if frozen else p["lr_finetune"])

            self.net_.train()
            order = rng.permutation(len(X))
            total = 0.0
            for i in range(0, len(X), p["batch_size"]):
                idx = order[i:i + p["batch_size"]]
                xb = X[idx]
                if p["augment"]:
                    flip = rng.random(len(xb)) < 0.5
                    xb = xb.copy()
                    xb[flip] = xb[flip, :, ::-1]
                    xb = np.clip(xb * rng.uniform(0.85, 1.15, (len(xb), 1, 1, 1)), 0, 1)
                xt = self._to_tensor(torch, xb)
                yt = torch.from_numpy(y[idx]).to(self.device_)
                opt.zero_grad()
                loss = loss_fn(self.net_(xt).squeeze(1), yt)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            self.history_.append(total / len(X))
            if p["verbose"]:
                stage = "head only" if frozen else "fine-tune"
                print(f"  epoch {epoch + 1}/{p['epochs']} ({stage}) loss {self.history_[-1]:.4f}")
        return self

    def predict_proba(self, X):
        torch, _ = _import_torch()
        self.net_.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                logits = self.net_(self._to_tensor(torch, X[i:i + 64])).squeeze(1)
                out.append(torch.sigmoid(logits).float().cpu().numpy())
        return np.concatenate(out).astype(float)