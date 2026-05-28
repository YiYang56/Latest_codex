#!/usr/bin/env python
"""Train YOLOv8 on BDD with aleatoric task-aligned assignment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uncertainty_yolov8 import patch_ultralytics, set_uncertainty_config
from uncertainty_yolov8.cli_utils import (
    DEFAULT_MODEL_N,
    add_common_yolo_args,
    add_uncertainty_nms_arg,
    base_overrides,
    parse_key_value_overrides,
)
from uncertainty_yolov8.trainer import UncertaintyDetectionTrainer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_yolo_args(parser, default_model=DEFAULT_MODEL_N)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--pretrained", default=None, help="Optional pretrained .pt path, e.g. yolov8n.pt.")
    parser.add_argument("--aleatoric-lambda", type=float, default=1.0)
    parser.add_argument("--aleatoric-gamma", type=float, default=1.0)
    parser.add_argument("--aleatoric-mode", choices=["quality", "localization"], default="quality")
    parser.add_argument("--disable-aleatoric-assigner", action="store_true")
    add_uncertainty_nms_arg(parser)
    args, unknown = parser.parse_known_args()
    return args, parse_key_value_overrides(unknown)


def main():
    args, extra = parse_args()
    patch_ultralytics()
    set_uncertainty_config(
        aleatoric_in_assigner=not args.disable_aleatoric_assigner,
        aleatoric_lambda=args.aleatoric_lambda,
        aleatoric_gamma=args.aleatoric_gamma,
        aleatoric_mode=args.aleatoric_mode,
        uncertainty_nms=args.nms_mode == "uncertainty",
        mc_samples=1,
    )
    overrides = {**base_overrides(args), "epochs": args.epochs, **extra}
    if args.pretrained is not None:
        overrides["pretrained"] = args.pretrained
    model = YOLO(args.model)
    model.train(trainer=UncertaintyDetectionTrainer, **overrides)


if __name__ == "__main__":
    main()
