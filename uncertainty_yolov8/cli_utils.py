"""Shared CLI helpers for project scripts."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "configs/data/bdd100k.yaml"
DEFAULT_MODEL_N = ROOT / "configs/models/yolov8n-bdd-uncertainty.yaml"
DEFAULT_BASELINE_MODEL_N = ROOT / "configs/models/yolov8n-bdd-baseline.yaml"


def yaml_value(value: str) -> Any:
    """Parse a CLI value with YAML semantics."""

    if not isinstance(value, str):
        return value
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        return ast.literal_eval(value)
    except Exception:
        return value


def parse_key_value_overrides(tokens: list[str]) -> dict[str, Any]:
    """Parse Ultralytics-style key=value tokens."""

    overrides: dict[str, Any] = {}
    for token in tokens:
        if "=" not in token:
            raise SystemExit(f"Unknown argument '{token}'. Use key=value for extra Ultralytics overrides.")
        key, value = token.split("=", 1)
        overrides[key.lstrip("-")] = yaml_value(value)
    return overrides


def add_common_yolo_args(parser: argparse.ArgumentParser, *, default_model: Path) -> None:
    """Add common train/val/predict arguments."""

    parser.add_argument("--model", default=str(default_model), help="Model YAML or .pt weights path.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="BDD data YAML.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default=str(ROOT / "runs"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--exist-ok", action="store_true")


def add_uncertainty_nms_arg(parser: argparse.ArgumentParser) -> None:
    """Add the uncertainty-aware NMS mode switch."""

    parser.add_argument(
        "--nms-mode",
        choices=["uncertainty", "original"],
        default="uncertainty",
        help="Use score*exp(-lambda*uncertainty) NMS scoring or original Ultralytics NMS scoring.",
    )


def base_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Build a dict accepted by Ultralytics' strict config parser."""

    overrides = {
        "data": args.data,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": args.project,
        "exist_ok": args.exist_ok,
    }
    if args.device is not None:
        overrides["device"] = args.device
    if args.name is not None:
        overrides["name"] = args.name
    return overrides
