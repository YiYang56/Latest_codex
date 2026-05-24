"""YOLOv8 uncertainty extension for BDD bounding-box experiments."""

from .config import UncertaintyConfig, get_uncertainty_config, set_uncertainty_config
from .patches import patch_ultralytics
from .predictor import UncertaintyDetectionPredictor
from .trainer import UncertaintyDetectionModel, UncertaintyDetectionTrainer
from .validator import UncertaintyDetectionValidator

__all__ = [
    "UncertaintyConfig",
    "UncertaintyDetectionModel",
    "UncertaintyDetectionPredictor",
    "UncertaintyDetectionTrainer",
    "UncertaintyDetectionValidator",
    "get_uncertainty_config",
    "patch_ultralytics",
    "set_uncertainty_config",
]

