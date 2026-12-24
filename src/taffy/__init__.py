"""Taffy, a tabular foundation model for in-context classification and regression."""

from .model.inference_config import InferenceConfig
from .model.network import Taffy
from .estimators.classifier import TaffyClassifier
from .estimators.regressor import TaffyRegressor

__all__ = ["Taffy", "TaffyClassifier", "TaffyRegressor", "InferenceConfig"]
__version__ = "1.0.0"
