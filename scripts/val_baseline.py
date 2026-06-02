#!/usr/bin/env python
"""Validate/test the unmodified Ultralytics YOLO11 baseline on BDD."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uncertainty_yolov8.cli_utils import (
    DEFAULT_BASELINE_MODEL_N,
    add_common_yolo_args,
    base_overrides,
    parse_key_value_overrides,
)
from uncertainty_yolov8.patches import patch_ultralytics
from uncertainty_yolov8.validator import UncertaintyDetectionValidator


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_yolo_args(parser, default_model=DEFAULT_BASELINE_MODEL_N)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=0.7)
    args, unknown = parser.parse_known_args()
    return args, parse_key_value_overrides(unknown)


def main():
    args, extra = parse_args()
    patch_ultralytics()
    overrides = {**base_overrides(args), "split": args.split, "iou": args.iou, **extra}
    if args.conf is not None:
        overrides["conf"] = args.conf
    model = YOLO(args.model)
    model.val(validator=UncertaintyDetectionValidator, **overrides)


if __name__ == "__main__":
    main()
