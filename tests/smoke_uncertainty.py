"""Smoke test for the uncertainty-aware YOLO11 components."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uncertainty_yolov8 import patch_ultralytics, set_uncertainty_config
from uncertainty_yolov8.nms import uncertainty_non_max_suppression
from uncertainty_yolov8.patches import mc_model_forward
from uncertainty_yolov8.trainer import UncertaintyDetectionModel
from uncertainty_yolov8.validator import UncertaintyDetectionValidator


MODEL_CFG = ROOT / "configs/models/yolo11n-bdd-uncertainty.yaml"
BASELINE_MODEL_CFG = ROOT / "configs/models/yolo11n-bdd-baseline.yaml"


def main() -> None:
    patch_ultralytics()
    set_uncertainty_config(mc_samples=1, mc_dropout_p=0.1)

    for scale in "nsmlx":
        assert (ROOT / f"configs/models/yolo11{scale}-bdd-uncertainty.yaml").exists()
        assert (ROOT / f"configs/models/yolo11{scale}-bdd-baseline.yaml").exists()

    model = UncertaintyDetectionModel(str(MODEL_CFG), nc=10, ch=3, verbose=False)
    model.names = {i: str(i) for i in range(10)}
    model.args = DEFAULT_CFG

    img = torch.rand(1, 3, 64, 64)
    model.eval()
    with torch.no_grad():
        pred, raw = model(img)
    assert pred.ndim == 3, pred.shape
    assert pred.shape[1] == 4 + 10 + 4, pred.shape
    assert raw["boxes"].shape[1] == 64

    mc_pred = mc_model_forward(model, img, samples=2, dropout_p=0.1, normalize_epistemic=True)
    assert mc_pred.shape[1] == 4 + 10 + 4 + 1, mc_pred.shape
    assert torch.isfinite(mc_pred).all()

    set_uncertainty_config(aleatoric_lambda=2.0, uncertainty_nms=True)
    # 4 bbox + 1 cls + 4 aleatoric side channels = 9 total
    toy = torch.tensor([
        [
            [10.0, 30.0], [10.0, 30.0], [4.0, 4.0], [4.0, 4.0],  # bbox
            [0.8, 0.5],                                             # cls
            [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],       # 4 aleatoric sides
        ]
    ])
    nms_out = uncertainty_non_max_suppression(toy, conf_thres=0.001, iou_thres=0.7, nc=1)
    assert torch.allclose(nms_out[0][:, 4], torch.tensor([0.5, 0.8 * torch.exp(torch.tensor(-2.0))]))
    set_uncertainty_config(uncertainty_nms=False)
    original_nms_out = uncertainty_non_max_suppression(toy, conf_thres=0.001, iou_thres=0.7, nc=1)
    assert torch.allclose(original_nms_out[0][:, 4], torch.tensor([0.8, 0.5]))
    set_uncertainty_config(uncertainty_nms=True)

    set_uncertainty_config(append_uncertainty=False, uncertainty_nms=False)
    baseline = DetectionModel(str(BASELINE_MODEL_CFG), nc=10, ch=3, verbose=False)
    baseline.eval()
    with torch.no_grad():
        baseline_pred, _ = baseline(img)
    assert baseline_pred.shape[1] == 4 + 10, baseline_pred.shape
    set_uncertainty_config(append_uncertainty=True, uncertainty_nms=True)

    model.train()
    batch = {
        "img": img,
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[2.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]),
    }
    loss, items = model.loss(batch)
    assert loss.shape == (3,), loss
    assert items.shape == (3,), items
    assert torch.isfinite(loss).all(), loss

    validator = UncertaintyDetectionValidator(args=SimpleNamespace(task="detect", conf=0.001, iou=0.7, max_det=20, single_cls=False, agnostic_nms=False))
    validator.nc = 10
    validator.end2end = False
    outputs = validator.postprocess(pred)
    assert isinstance(outputs, list) and "extra" in outputs[0]
    print("smoke_uncertainty: ok")


if __name__ == "__main__":
    main()
