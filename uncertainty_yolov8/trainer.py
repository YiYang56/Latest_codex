"""Custom YOLOv8 trainer/model wiring for uncertainty-aware training."""

from __future__ import annotations

from copy import copy
from typing import Any

from ultralytics.models import yolo
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

from .loss import UncertaintyDetectionLoss
from .validator import UncertaintyDetectionValidator


class UncertaintyDetectionModel(DetectionModel):
    """DetectionModel that initializes the uncertainty-aware criterion."""

    def init_criterion(self):
        return UncertaintyDetectionLoss(self)


class UncertaintyDetectionTrainer(DetectionTrainer):
    """Detection trainer using UncertaintyDetectionModel and validator."""

    def get_model(self, cfg: str | None = None, weights: str | None = None, verbose: bool = True):
        model = UncertaintyDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return UncertaintyDetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )


class BaselineUncertaintyTrainer(DetectionTrainer):
    """Baseline detection trainer that reuses the uncertainty validator."""

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return UncertaintyDetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )

