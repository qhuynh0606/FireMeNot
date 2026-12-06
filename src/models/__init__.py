"""Model registry. Add new models here so the tests, scripts and app pick them up."""

from .base import MajorityBaseline, SmokeClassifier, load_model
from .classical import (
    EnsembleModel,
    GradientBoostingModel,
    KNNModel,
    LogisticRegressionModel,
    RandomForestModel,
    SVMModel,
)
from .cnn import CNNModel

ALL_MODELS: list[type[SmokeClassifier]] = [
    MajorityBaseline,
    LogisticRegressionModel,
    KNNModel,
    SVMModel,
    RandomForestModel,
    GradientBoostingModel,
    EnsembleModel,
    CNNModel,
]

# The proposal's models, in the order they're reported
PROPOSAL_MODELS: list[type[SmokeClassifier]] = ALL_MODELS[:7]

MODELS_BY_NAME = {cls.name: cls for cls in ALL_MODELS}

__all__ = ["ALL_MODELS", "PROPOSAL_MODELS", "MODELS_BY_NAME", "SmokeClassifier", "MajorityBaseline",
           "LogisticRegressionModel", "KNNModel", "SVMModel", "RandomForestModel",
           "GradientBoostingModel", "EnsembleModel", "CNNModel", "load_model"]
