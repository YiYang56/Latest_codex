"""YOLOv8 detection loss with aleatoric assignment weighting."""

from __future__ import annotations

from typing import Any

import torch

from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import dist2bbox, make_anchors

from .assigner import UncertaintyTaskAlignedAssigner
from .config import get_uncertainty_config
from .metrics import dfl_aleatoric_uncertainty


class UncertaintyDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss variant that feeds DFL aleatoric uncertainty into TAL."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        cfg = get_uncertainty_config()
        self.assigner = UncertaintyTaskAlignedAssigner(
            topk=tal_topk,
            num_classes=self.nc,
            alpha=0.5,
            beta=6.0,
            stride=self.stride.tolist(),
            topk2=tal_topk2,
            uncertainty_config=cfg,
        )
        self.bbox_loss = BboxLoss(self.reg_max).to(self.device)
        self.last_aleatoric_stats: dict[str, float] = {}

    def bbox_decode(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        """Decode bbox coordinates from DFL distributions."""

        if self.use_dfl:
            b, a, c = pred_dist.shape
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        """Calculate assigned targets and standard YOLOv8 detection losses."""

        loss = torch.zeros(3, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        pred_aleatoric = (
            dfl_aleatoric_uncertainty(pred_distri, self.reg_max).detach() if self.use_dfl else None
        )

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            pd_aleatoric=pred_aleatoric,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        loss[1] = bce_loss.sum() / target_scores_sum

        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
                imgsz,
                stride_tensor,
            )

        if pred_aleatoric is not None and pred_aleatoric.numel():
            fg_unc = pred_aleatoric[fg_mask] if fg_mask.any() else pred_aleatoric.new_zeros(0)
            self.last_aleatoric_stats = {
                "all_mean": float(pred_aleatoric.mean().detach().cpu()),
                "fg_mean": float(fg_unc.mean().detach().cpu()) if fg_unc.numel() else 0.0,
                **self.assigner.last_stats,
            }

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            loss.detach(),
        )
