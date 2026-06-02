"""Uncertainty utilities for DFL distributions and MC-dropout predictions."""

from __future__ import annotations

import torch


def _as_side_bin_anchor_logits(pred_dist: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Return logits as (batch, 4 sides, reg_max bins, anchors)."""

    if pred_dist.ndim != 3:
        raise ValueError(f"Expected a 3D tensor, got shape={tuple(pred_dist.shape)}")
    b = pred_dist.shape[0]
    if pred_dist.shape[1] == 4 * reg_max:  # (B, 4R, A), inference head layout
        return pred_dist.view(b, 4, reg_max, pred_dist.shape[2])
    if pred_dist.shape[2] == 4 * reg_max:  # (B, A, 4R), loss layout
        return pred_dist.view(b, pred_dist.shape[1], 4, reg_max).permute(0, 2, 3, 1)
    raise ValueError(
        f"Cannot infer DFL layout from shape={tuple(pred_dist.shape)} and reg_max={reg_max}"
    )


def dfl_side_variance(pred_dist: torch.Tensor, reg_max: int, eps: float = 1e-9) -> torch.Tensor:
    """Compute normalized DFL variance for each l/t/r/b side.

    YOLO detection heads represent each box side as a categorical distribution over bins
    0..reg_max-1. The maximum possible variance on that bounded support is
    ((reg_max - 1) ** 2) / 4, so the returned value is in [0, 1].

    Returns:
        Tensor of shape (batch, 4, anchors).
    """

    logits = _as_side_bin_anchor_logits(pred_dist, reg_max).float()
    prob = logits.softmax(dim=2)
    bins = torch.arange(reg_max, device=pred_dist.device, dtype=prob.dtype).view(1, 1, reg_max, 1)
    mean = (prob * bins).sum(dim=2, keepdim=True)
    variance = (prob * (bins - mean).square()).sum(dim=2)
    max_variance = ((reg_max - 1) ** 2) / 4
    return (variance / (max_variance + eps)).clamp_(0.0, 1.0).to(dtype=pred_dist.dtype)


def dfl_aleatoric_uncertainty(pred_dist: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Average normalized DFL side variance into one aleatoric score per anchor."""

    return dfl_side_variance(pred_dist, reg_max).mean(dim=1).clamp_(0.0, 1.0)


def aleatoric_quality(uncertainty: torch.Tensor, lam: float = 1.0, gamma: float = 1.0) -> torch.Tensor:
    """Map uncertainty in [0, 1] to a reliability/quality weight in (0, 1]."""

    quality = torch.exp(-float(lam) * uncertainty.clamp(0.0, 1.0))
    return quality.pow(float(gamma)).clamp_(0.0, 1.0)


def normalized_box_epistemic_variance(
    pred_stack: torch.Tensor,
    image_hw: tuple[int, int],
    normalize: bool = True,
) -> torch.Tensor:
    """Return per-anchor epistemic variance from a stack of decoded predictions.

    Args:
        pred_stack: Tensor shaped (T, B, C, A), where channels 0:4 are xywh boxes.
        image_hw: Input image size as (height, width).
        normalize: Whether to divide xywh by image width/height before variance.

    Returns:
        Tensor shaped (B, A), mean variance over xywh coordinates.
    """

    boxes = pred_stack[:, :, :4, :].float()
    if normalize:
        h, w = image_hw
        scale = boxes.new_tensor([w, h, w, h]).view(1, 1, 4, 1).clamp_min_(1.0)
        boxes = boxes / scale
    return boxes.var(dim=0, unbiased=False).mean(dim=1).clamp_min_(0.0).to(dtype=pred_stack.dtype)
