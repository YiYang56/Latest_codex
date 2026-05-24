"""Runtime patches that expose uncertainty without editing site-packages."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F

from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.modules.head import Detect

from .config import get_uncertainty_config
from .metrics import dfl_aleatoric_uncertainty, normalized_box_epistemic_variance


def iter_detect_heads(model: torch.nn.Module):
    """Yield Detect heads from a YOLO model or backend wrapper."""

    module = getattr(model, "model", model)
    if hasattr(module, "modules"):
        for m in module.modules():
            if isinstance(m, Detect):
                yield m


def set_head_mc_dropout(model: torch.nn.Module, active: bool, p: float) -> None:
    """Toggle MC dropout flags on Detect heads only."""

    for head in iter_detect_heads(model):
        head.mc_dropout_active = bool(active)
        head.mc_dropout_p = float(p)


@contextmanager
def head_mc_dropout(model: torch.nn.Module, p: float):
    """Temporarily enable dropout in Detect heads while leaving the backbone in eval mode."""

    previous: list[tuple[Detect, bool, float]] = []
    for head in iter_detect_heads(model):
        previous.append(
            (
                head,
                bool(getattr(head, "mc_dropout_active", False)),
                float(getattr(head, "mc_dropout_p", p)),
            )
        )
        head.mc_dropout_active = True
        head.mc_dropout_p = float(p)
    try:
        yield
    finally:
        for head, active, old_p in previous:
            head.mc_dropout_active = active
            head.mc_dropout_p = old_p


def _extract_prediction_tensor(output: Any) -> torch.Tensor:
    """Extract the NMS prediction tensor from a PyTorch YOLO output."""

    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def mc_model_forward(
    model: torch.nn.Module,
    im: torch.Tensor,
    samples: int,
    dropout_p: float,
    normalize_epistemic: bool = True,
    **forward_kwargs: Any,
) -> torch.Tensor:
    """Run T head-dropout passes and return mean predictions plus epistemic extra channel."""

    samples = max(1, int(samples))
    if samples == 1:
        return _extract_prediction_tensor(model(im, **forward_kwargs))

    preds = []
    was_training = model.training
    model.eval()
    with head_mc_dropout(model, dropout_p):
        for _ in range(samples):
            preds.append(_extract_prediction_tensor(model(im, **forward_kwargs)))
    if was_training:
        model.train()

    pred_stack = torch.stack(preds, dim=0)
    mean_pred = pred_stack.mean(dim=0)
    epistemic = normalized_box_epistemic_variance(
        pred_stack,
        image_hw=(int(im.shape[-2]), int(im.shape[-1])),
        normalize=normalize_epistemic,
    )
    return torch.cat((mean_pred, epistemic.unsqueeze(1)), dim=1)


def patch_ultralytics() -> None:
    """Patch Detect and AutoBackend once for this process."""

    if not getattr(Detect, "_uncertainty_patch_applied", False):
        Detect._uncertainty_original_forward_head = Detect.forward_head
        Detect._uncertainty_original_inference = Detect._inference

        def forward_head(self, x, box_head=None, cls_head=None):
            if box_head is None or cls_head is None:
                return {}
            bs = x[0].shape[0]
            use_dropout = bool(getattr(self, "mc_dropout_active", False)) and not self.training
            p = float(getattr(self, "mc_dropout_p", 0.0))
            boxes, scores = [], []
            for i in range(self.nl):
                xi = x[i]
                if use_dropout and p > 0.0:
                    xi = F.dropout2d(xi, p=p, training=True)
                boxes.append(box_head[i](xi).view(bs, 4 * self.reg_max, -1))
                scores.append(cls_head[i](xi).view(bs, self.nc, -1))
            return dict(boxes=torch.cat(boxes, dim=-1), scores=torch.cat(scores, dim=-1), feats=x)

        def _inference(self, x):
            dbox = self._get_decode_boxes(x)
            y = torch.cat((dbox, x["scores"].sigmoid()), dim=1)
            cfg = get_uncertainty_config()
            if (
                cfg.append_uncertainty
                and cfg.aleatoric_enabled
                and self.reg_max > 1
                and not bool(getattr(self, "export", False))
            ):
                aleatoric = dfl_aleatoric_uncertainty(x["boxes"], self.reg_max).to(dtype=y.dtype)
                y = torch.cat((y, aleatoric.unsqueeze(1)), dim=1)
            return y

        Detect.forward_head = forward_head
        Detect._inference = _inference
        Detect._uncertainty_patch_applied = True

    if not getattr(AutoBackend, "_uncertainty_patch_applied", False):
        AutoBackend._uncertainty_original_forward = AutoBackend.forward

        def forward(self, im, augment=False, visualize=False, embed=None, **kwargs):
            cfg = get_uncertainty_config()
            if self.format != "pt" or int(cfg.mc_samples) <= 1:
                return AutoBackend._uncertainty_original_forward(
                    self, im, augment=augment, visualize=visualize, embed=embed, **kwargs
                )
            if self.nhwc:
                im = im.permute(0, 2, 3, 1)
            if self.backend.fp16 and im.dtype != torch.float16:
                im = im.half()
            forward_kwargs = {"augment": augment, "visualize": visualize, "embed": embed, **kwargs}
            return mc_model_forward(
                self.backend.model,
                im,
                samples=cfg.mc_samples,
                dropout_p=cfg.mc_dropout_p,
                normalize_epistemic=cfg.normalize_epistemic,
                **forward_kwargs,
            )

        AutoBackend.forward = forward
        AutoBackend._uncertainty_patch_applied = True

