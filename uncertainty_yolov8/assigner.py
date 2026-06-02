"""Task-aligned assigner with aleatoric localization quality weighting."""

from __future__ import annotations

import torch

from ultralytics.utils import LOGGER
from ultralytics.utils.tal import TaskAlignedAssigner

from .config import UncertaintyConfig, get_uncertainty_config
from .metrics import aleatoric_quality


class UncertaintyTaskAlignedAssigner(TaskAlignedAssigner):
    """TaskAlignedAssigner with an optional DFL aleatoric quality term.

    Base YOLO detection uses:
        align = cls_score ** alpha * IoU ** beta

    This extension computes uncertainty u from DFL variance and converts it to
    q = exp(-lambda * u). The default score is:
        align = cls_score ** alpha * IoU ** beta * q ** gamma

    If aleatoric_mode == "localization", q is applied inside the localization
    term:
        align = cls_score ** alpha * (IoU * q) ** beta
    """

    def __init__(self, *args, uncertainty_config: UncertaintyConfig | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.uncertainty_config = uncertainty_config or get_uncertainty_config()
        self.last_stats: dict[str, float] = {}

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, pd_aleatoric=None):
        self.bs = pd_scores.shape[0]
        self.n_max_boxes = gt_bboxes.shape[1]
        device = gt_bboxes.device

        if self.n_max_boxes == 0:
            return (
                torch.full_like(pd_scores[..., 0], self.num_classes),
                torch.zeros_like(pd_bboxes),
                torch.zeros_like(pd_scores),
                torch.zeros_like(pd_scores[..., 0]),
                torch.zeros_like(pd_scores[..., 0]),
            )

        try:
            return self._forward(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, pd_aleatoric)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                LOGGER.warning("CUDA OutOfMemoryError in UncertaintyTaskAlignedAssigner, using CPU")
                tensors = [pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt]
                if pd_aleatoric is not None:
                    tensors.append(pd_aleatoric)
                cpu_tensors = [t.cpu() for t in tensors]
                result = self._forward(*cpu_tensors)
                return tuple(t.to(device) for t in result)
            raise

    def _forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, pd_aleatoric=None):
        mask_pos, align_metric, overlaps = self.get_pos_mask(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt, pd_aleatoric
        )

        target_gt_idx, fg_mask, mask_pos = self.select_highest_overlaps(
            mask_pos, overlaps, self.n_max_boxes, align_metric
        )

        target_labels, target_bboxes, target_scores = self.get_targets(gt_labels, gt_bboxes, target_gt_idx, fg_mask)

        align_metric *= mask_pos
        pos_align_metrics = align_metric.amax(dim=-1, keepdim=True)
        pos_overlaps = (overlaps * mask_pos).amax(dim=-1, keepdim=True)
        norm_align_metric = (align_metric * pos_overlaps / (pos_align_metrics + self.eps)).amax(-2).unsqueeze(-1)
        target_scores = target_scores * norm_align_metric

        return target_labels, target_bboxes, target_scores, fg_mask.bool(), target_gt_idx

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt, pd_aleatoric=None):
        mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes, mask_gt)
        align_metric, overlaps = self.get_box_metrics(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_in_gts * mask_gt, pd_aleatoric
        )
        mask_topk = self.select_topk_candidates(align_metric, topk_mask=mask_gt.expand(-1, -1, self.topk).bool())
        mask_pos = mask_topk * mask_in_gts * mask_gt
        return mask_pos, align_metric, overlaps

    def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt, pd_aleatoric=None):
        na = pd_bboxes.shape[-2]
        mask_gt = mask_gt.bool()
        overlaps = torch.zeros([self.bs, self.n_max_boxes, na], dtype=pd_bboxes.dtype, device=pd_bboxes.device)
        bbox_scores = torch.zeros([self.bs, self.n_max_boxes, na], dtype=pd_scores.dtype, device=pd_scores.device)

        ind = torch.zeros([2, self.bs, self.n_max_boxes], dtype=torch.long, device=pd_scores.device)
        ind[0] = torch.arange(end=self.bs, device=pd_scores.device).view(-1, 1).expand(-1, self.n_max_boxes)
        ind[1] = gt_labels.squeeze(-1)
        bbox_scores[mask_gt] = pd_scores[ind[0], :, ind[1]][mask_gt]

        pd_boxes = pd_bboxes.unsqueeze(1).expand(-1, self.n_max_boxes, -1, -1)[mask_gt]
        gt_boxes = gt_bboxes.unsqueeze(2).expand(-1, -1, na, -1)[mask_gt]
        overlaps[mask_gt] = self.iou_calculation(gt_boxes, pd_boxes)

        cfg = self.uncertainty_config
        if cfg.aleatoric_in_assigner and pd_aleatoric is not None:
            quality = aleatoric_quality(pd_aleatoric.to(overlaps.dtype), cfg.aleatoric_lambda, cfg.aleatoric_gamma)
            quality_for_gt = quality.unsqueeze(1).expand(-1, self.n_max_boxes, -1)
            quality_masked = torch.zeros_like(overlaps)
            quality_masked[mask_gt] = quality_for_gt[mask_gt]
            if cfg.aleatoric_mode == "localization":
                align_metric = bbox_scores.pow(self.alpha) * (overlaps * quality_masked).pow(self.beta)
            else:
                align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta) * quality_masked
            if quality.numel():
                self.last_stats = {
                    "aleatoric_mean": float(pd_aleatoric.mean().detach().cpu()),
                    "quality_mean": float(quality.mean().detach().cpu()),
                }
        else:
            align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
            self.last_stats = {}
        return align_metric, overlaps
