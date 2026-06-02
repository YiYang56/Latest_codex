"""NMS helpers for uncertainty-aware confidence scoring."""

from __future__ import annotations

from typing import Any

import torch

from ultralytics.utils import nms as ultralytics_nms

from .config import get_uncertainty_config
from .metrics import aleatoric_quality


def uncertainty_weighted_prediction(prediction: torch.Tensor, nc: int = 0) -> torch.Tensor:
    """Multiply class scores by aleatoric quality before Ultralytics NMS."""

    cfg = get_uncertainty_config()
    if not cfg.uncertainty_nms or not cfg.append_uncertainty or not cfg.aleatoric_enabled or prediction.ndim != 3:
        return prediction

    nc = int(nc) or (prediction.shape[1] - 4)
    extra = prediction.shape[1] - nc - 4
    if nc <= 0 or extra < 4:
        return prediction

    mi = 4 + nc
    uncertainty = prediction[:, mi : mi + 4, :].mean(dim=1, keepdim=True)
    quality = aleatoric_quality(uncertainty.to(prediction.dtype), cfg.aleatoric_lambda, gamma=1.0)

    weighted = prediction.clone()
    weighted[:, 4:mi, :] = weighted[:, 4:mi, :] * quality
    return weighted


def uncertainty_non_max_suppression(prediction: Any, *args: Any, nc: int = 0, **kwargs: Any):
    """Run Ultralytics NMS after applying uncertainty quality to class scores."""

    pred = prediction[0] if isinstance(prediction, (tuple, list)) else prediction
    if isinstance(pred, torch.Tensor):
        pred = uncertainty_weighted_prediction(pred, nc=nc)
    return ultralytics_nms.non_max_suppression(pred, *args, nc=nc, **kwargs)
