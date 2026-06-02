#!/usr/bin/env python
"""Validate/test YOLO11 with aleatoric and optional MC-dropout epistemic metrics."""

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
from uncertainty_yolov8.validator import UncertaintyDetectionValidator


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_yolo_args(parser, default_model=DEFAULT_MODEL_N)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--mc-samples", type=int, default=1, help="T for MC dropout. T=1 disables MC dropout.")
    parser.add_argument("--mc-dropout-p", type=float, default=0.10)
    add_uncertainty_nms_arg(parser)
    args, unknown = parser.parse_known_args()
    return args, parse_key_value_overrides(unknown)


def main():
    args, extra = parse_args()
    patch_ultralytics()
    set_uncertainty_config(
        mc_samples=args.mc_samples,
        mc_dropout_p=args.mc_dropout_p,
        uncertainty_nms=args.nms_mode == "uncertainty",
    )
    overrides = {
        **base_overrides(args),
        "split": args.split,
        "iou": args.iou,
        **extra,
    }
    if args.conf is not None:
        overrides["conf"] = args.conf
    model = YOLO(args.model)
    model.val(validator=UncertaintyDetectionValidator, **overrides)


if __name__ == "__main__":
    main()
