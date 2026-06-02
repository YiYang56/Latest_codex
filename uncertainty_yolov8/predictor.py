"""Prediction helper that keeps uncertainty channels after NMS."""

from __future__ import annotations

import torch

from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect.predict import DetectionPredictor
from ultralytics.utils import ops

from .nms import uncertainty_non_max_suppression


class UncertaintyDetectionPredictor(DetectionPredictor):
    """Detection predictor that attaches uncertainty tensors to Results."""

    def postprocess(self, preds, img, orig_imgs, **kwargs):
        preds = uncertainty_non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            self.args.classes,
            self.args.agnostic_nms,
            max_det=self.args.max_det,
            nc=len(self.model.names),
            end2end=getattr(self.model, "end2end", False),
            rotated=self.args.task == "obb",
        )

        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]

        return self.construct_results(preds, img, orig_imgs, **kwargs)

    def construct_result(self, pred, img, orig_img, img_path):
        pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
        result = Results(orig_img, path=img_path, names=self.model.names, boxes=pred[:, :6])
        extra = pred[:, 6:].detach().cpu() if pred.shape[1] > 6 else torch.zeros((pred.shape[0], 0))
        uncertainty = {}
        if extra.shape[1] >= 4:
            uncertainty["aleatoric"] = extra[:, :4].mean(dim=1)
            uncertainty["aleatoric_sides"] = extra[:, :4]  # (N, 4): l/t/r/b
        if extra.shape[1] > 4:
            uncertainty["epistemic"] = extra[:, 4]
        result.uncertainty = uncertainty
        result.box_uncertainty = extra
        return result
