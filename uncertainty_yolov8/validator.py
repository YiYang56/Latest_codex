"""Detection validator that reports aleatoric and epistemic uncertainty."""

from __future__ import annotations

from typing import Any

import torch

from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import LOGGER

from .nms import uncertainty_non_max_suppression

# DFL side indices: 0=left, 1=top, 2=right, 3=bottom
_SIDE_NAMES = ("left", "top", "right", "bottom")
_HORIZONTAL = (0, 2)  # left, right  -> cx / width
_VERTICAL = (1, 3)    # top, bottom  -> cy / height


class UncertaintyDetectionValidator(DetectionValidator):
    """Detection validator that preserves NMS extra channels as uncertainty."""

    def init_metrics(self, model: torch.nn.Module) -> None:
        super().init_metrics(model)
        self._unc_sums: dict[str, Any] = {
            # --- overall aleatoric (mean of 4 sides) ---
            "aleatoric": 0.0,
            "aleatoric_conf": 0.0,
            "aleatoric_min": float("inf"),
            "aleatoric_max": float("-inf"),
            # --- per-coordinate aleatoric (4 sides: l/t/r/b) ---
            "aleatoric_sides_sum": [0.0, 0.0, 0.0, 0.0],
            "aleatoric_sides_max": [float("-inf")] * 4,
            # --- per-direction aleatoric ---
            "aleatoric_horiz_sum": 0.0,
            "aleatoric_horiz_max": float("-inf"),
            "aleatoric_vert_sum": 0.0,
            "aleatoric_vert_max": float("-inf"),
            # --- epistemic ---
            "epistemic": 0.0,
            "epistemic_conf": 0.0,
            "epistemic_min": float("inf"),
            "epistemic_max": float("-inf"),
            # --- shared ---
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

            # --- Per-side aleatoric (4 channels: l, t, r, b) ---
            if extra.shape[1] >= 4:
                sides = extra[:, :4].detach().float()  # (N, 4)
                aleatoric_mean = sides.mean(dim=1)     # (N,) overall per-detection

                # Overall aleatoric stats (mean of 4 sides, same semantics as before)
                self._unc_sums["aleatoric"] += float(aleatoric_mean.sum().cpu())
                self._unc_sums["aleatoric_conf"] += float((aleatoric_mean * conf).sum().cpu())
                self._unc_sums["aleatoric_min"] = min(self._unc_sums["aleatoric_min"], float(aleatoric_mean.min().cpu()))
                self._unc_sums["aleatoric_max"] = max(self._unc_sums["aleatoric_max"], float(aleatoric_mean.max().cpu()))

                # Per-coordinate stats
                for i in range(4):
                    side_vals = sides[:, i]
                    self._unc_sums["aleatoric_sides_sum"][i] += float(side_vals.sum().cpu())
                    self._unc_sums["aleatoric_sides_max"][i] = max(
                        self._unc_sums["aleatoric_sides_max"][i], float(side_vals.max().cpu())
                    )

                # Horizontal (left + right) / Vertical (top + bottom) per-detection
                horiz = sides[:, [0, 2]].mean(dim=1)  # mean of left & right
                vert = sides[:, [1, 3]].mean(dim=1)   # mean of top & bottom
                self._unc_sums["aleatoric_horiz_sum"] += float(horiz.sum().cpu())
                self._unc_sums["aleatoric_horiz_max"] = max(
                    self._unc_sums["aleatoric_horiz_max"], float(horiz.max().cpu())
                )
                self._unc_sums["aleatoric_vert_sum"] += float(vert.sum().cpu())
                self._unc_sums["aleatoric_vert_max"] = max(
                    self._unc_sums["aleatoric_vert_max"], float(vert.max().cpu())
                )

            # --- Epistemic (channel index 4, after the 4 aleatoric side channels) ---
            if extra.shape[1] > 4:
                epistemic = extra[:, 4].detach().float()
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

        # Overall aleatoric
        stats["uncertainty/aleatoric_mean"] = self._unc_sums["aleatoric"] / count
        stats["uncertainty/aleatoric_conf_weighted"] = self._unc_sums["aleatoric_conf"] / conf_sum
        stats["uncertainty/aleatoric_min"] = self._unc_sums["aleatoric_min"] if self._unc_sums["count"] else 0.0
        stats["uncertainty/aleatoric_max"] = self._unc_sums["aleatoric_max"] if self._unc_sums["count"] else 0.0

        # Per-coordinate aleatoric
        for i, name in enumerate(_SIDE_NAMES):
            stats[f"uncertainty/aleatoric_{name}_mean"] = self._unc_sums["aleatoric_sides_sum"][i] / count
            stats[f"uncertainty/aleatoric_{name}_max"] = (
                self._unc_sums["aleatoric_sides_max"][i] if self._unc_sums["count"] else 0.0
            )

        # Per-direction aleatoric
        stats["uncertainty/aleatoric_horiz_mean"] = self._unc_sums["aleatoric_horiz_sum"] / count
        stats["uncertainty/aleatoric_horiz_max"] = (
            self._unc_sums["aleatoric_horiz_max"] if self._unc_sums["count"] else 0.0
        )
        stats["uncertainty/aleatoric_vert_mean"] = self._unc_sums["aleatoric_vert_sum"] / count
        stats["uncertainty/aleatoric_vert_max"] = (
            self._unc_sums["aleatoric_vert_max"] if self._unc_sums["count"] else 0.0
        )

        # Epistemic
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
            side_means = [self._unc_sums["aleatoric_sides_sum"][i] / count for i in range(4)]
            side_maxs = self._unc_sums["aleatoric_sides_max"]
            horiz_mean = self._unc_sums["aleatoric_horiz_sum"] / count
            horiz_max = self._unc_sums["aleatoric_horiz_max"]
            vert_mean = self._unc_sums["aleatoric_vert_sum"] / count
            vert_max = self._unc_sums["aleatoric_vert_max"]

            LOGGER.info(
                "Uncertainty: aleatoric_mean=%.5f aleatoric_max=%.5f "
                "aleatoric_conf_weighted=%.5f "
                "epistemic_mean=%.5f epistemic_max=%.5f "
                "epistemic_conf_weighted=%.5f detections=%d"
                % (
                    self._unc_sums["aleatoric"] / count,
                    self._unc_sums["aleatoric_max"],
                    self._unc_sums["aleatoric_conf"] / conf_sum,
                    self._unc_sums["epistemic"] / count,
                    self._unc_sums["epistemic_max"],
                    self._unc_sums["epistemic_conf"] / conf_sum,
                    count,
                )
            )
            LOGGER.info(
                "  Per-coordinate aleatoric:  "
                "left(mean=%.5f, max=%.5f)  top(mean=%.5f, max=%.5f)  "
                "right(mean=%.5f, max=%.5f)  bottom(mean=%.5f, max=%.5f)"
                % (
                    side_means[0], side_maxs[0],
                    side_means[1], side_maxs[1],
                    side_means[2], side_maxs[2],
                    side_means[3], side_maxs[3],
                )
            )
            LOGGER.info(
                "  Per-direction aleatoric:  "
                "horizontal/cx+w(mean=%.5f, max=%.5f)  "
                "vertical/cy+h(mean=%.5f, max=%.5f)"
                % (horiz_mean, horiz_max, vert_mean, vert_max)
            )
        else:
            LOGGER.info("Uncertainty: no detections above the validation confidence threshold.")
