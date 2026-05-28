"""Detection validator that reports aleatoric and epistemic uncertainty."""

from __future__ import annotations

from typing import Any

import torch

from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import LOGGER

from .nms import uncertainty_non_max_suppression


class UncertaintyDetectionValidator(DetectionValidator):
    """Detection validator that preserves NMS extra channels as uncertainty."""

    def init_metrics(self, model: torch.nn.Module) -> None:
        super().init_metrics(model)
        self._unc_sums = {
            "aleatoric": 0.0,
            "aleatoric_conf": 0.0,
            "aleatoric_min": float("inf"),
            "aleatoric_max": float("-inf"),
            "epistemic": 0.0,
            "epistemic_conf": 0.0,
            "epistemic_min": float("inf"),
            "epistemic_max": float("-inf"),
            "conf": 0.0,
            "count": 0,
        }

    def postprocess(self, preds: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        outputs = uncertainty_non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            nc=self.nc,
            multi_label=True,
            agnostic=self.args.single_cls or self.args.agnostic_nms,
            max_det=self.args.max_det,
            end2end=self.end2end,
            rotated=self.args.task == "obb",
        )
        return [{"bboxes": x[:, :4], "conf": x[:, 4], "cls": x[:, 5], "extra": x[:, 6:]} for x in outputs]

    def update_metrics(self, preds: list[dict[str, torch.Tensor]], batch: dict[str, Any]) -> None:
        for pred in preds:
            extra = pred.get("extra")
            if extra is None or extra.numel() == 0:
                continue
            conf = pred["conf"].detach().float()
            count = int(extra.shape[0])
            if count == 0:
                continue
            aleatoric = extra[:, 0].detach().float()
            self._unc_sums["aleatoric"] += float(aleatoric.sum().cpu())
            self._unc_sums["aleatoric_conf"] += float((aleatoric * conf).sum().cpu())
            self._unc_sums["aleatoric_min"] = min(self._unc_sums["aleatoric_min"], float(aleatoric.min().cpu()))
            self._unc_sums["aleatoric_max"] = max(self._unc_sums["aleatoric_max"], float(aleatoric.max().cpu()))
            if extra.shape[1] > 1:
                epistemic = extra[:, 1].detach().float()
                self._unc_sums["epistemic"] += float(epistemic.sum().cpu())
                self._unc_sums["epistemic_conf"] += float((epistemic * conf).sum().cpu())
                self._unc_sums["epistemic_min"] = min(self._unc_sums["epistemic_min"], float(epistemic.min().cpu()))
                self._unc_sums["epistemic_max"] = max(self._unc_sums["epistemic_max"], float(epistemic.max().cpu()))
            self._unc_sums["conf"] += float(conf.sum().cpu())
            self._unc_sums["count"] += count
        super().update_metrics(preds, batch)

    def get_stats(self) -> dict[str, Any]:
        stats = super().get_stats()
        count = max(int(self._unc_sums["count"]), 1)
        conf_sum = max(float(self._unc_sums["conf"]), 1e-12)
        stats["uncertainty/aleatoric_mean"] = self._unc_sums["aleatoric"] / count
        stats["uncertainty/aleatoric_conf_weighted"] = self._unc_sums["aleatoric_conf"] / conf_sum
        stats["uncertainty/aleatoric_min"] = self._unc_sums["aleatoric_min"] if self._unc_sums["count"] else 0.0
        stats["uncertainty/aleatoric_max"] = self._unc_sums["aleatoric_max"] if self._unc_sums["count"] else 0.0
        stats["uncertainty/epistemic_mean"] = self._unc_sums["epistemic"] / count
        stats["uncertainty/epistemic_conf_weighted"] = self._unc_sums["epistemic_conf"] / conf_sum
        stats["uncertainty/epistemic_min"] = self._unc_sums["epistemic_min"] if self._unc_sums["count"] else 0.0
        stats["uncertainty/epistemic_max"] = self._unc_sums["epistemic_max"] if self._unc_sums["count"] else 0.0
        stats["uncertainty/detections"] = float(self._unc_sums["count"])
        return stats

    def print_results(self) -> None:
        super().print_results()
        count = int(self._unc_sums["count"])
        if count:
            conf_sum = max(float(self._unc_sums["conf"]), 1e-12)
            LOGGER.info(
                "Uncertainty: aleatoric_mean=%.5f aleatoric_min=%.5f aleatoric_max=%.5f "
                "aleatoric_conf_weighted=%.5f epistemic_mean=%.5f epistemic_min=%.5f "
                "epistemic_max=%.5f epistemic_conf_weighted=%.5f detections=%d"
                % (
                    self._unc_sums["aleatoric"] / count,
                    self._unc_sums["aleatoric_min"],
                    self._unc_sums["aleatoric_max"],
                    self._unc_sums["aleatoric_conf"] / conf_sum,
                    self._unc_sums["epistemic"] / count,
                    self._unc_sums["epistemic_min"],
                    self._unc_sums["epistemic_max"],
                    self._unc_sums["epistemic_conf"] / conf_sum,
                    count,
                )
            )
        else:
            LOGGER.info("Uncertainty: no detections above the validation confidence threshold.")
