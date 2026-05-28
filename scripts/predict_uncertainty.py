#!/usr/bin/env python
"""Run inference and save per-detection uncertainty values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uncertainty_yolov8 import patch_ultralytics, set_uncertainty_config
from uncertainty_yolov8.cli_utils import add_uncertainty_nms_arg, parse_key_value_overrides
from uncertainty_yolov8.predictor import UncertaintyDetectionPredictor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trained .pt weights path.")
    parser.add_argument("--source", required=True, help="Image/video/folder source.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default=str(ROOT / "runs"))
    parser.add_argument("--name", default="predict_uncertainty")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--mc-samples", type=int, default=1)
    parser.add_argument("--mc-dropout-p", type=float, default=0.10)
    add_uncertainty_nms_arg(parser)
    parser.add_argument("--json-out", default=None, help="Optional path for uncertainty JSON output.")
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
        "source": args.source,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
        "save": args.save,
        **extra,
    }
    if args.device is not None:
        overrides["device"] = args.device
    model = YOLO(args.model)
    results = model.predict(predictor=UncertaintyDetectionPredictor, **overrides)

    rows = []
    for result in results:
        boxes = result.boxes
        uncertainty = getattr(result, "uncertainty", {})
        aleatoric = uncertainty.get("aleatoric", [])
        epistemic = uncertainty.get("epistemic", [])
        for i in range(len(boxes) if boxes is not None else 0):
            rows.append(
                {
                    "image": result.path,
                    "xyxy": [round(float(x), 4) for x in boxes.xyxy[i].tolist()],
                    "conf": round(float(boxes.conf[i]), 6),
                    "cls": int(boxes.cls[i]),
                    "name": result.names[int(boxes.cls[i])],
                    "aleatoric": round(float(aleatoric[i]), 8) if len(aleatoric) else None,
                    "epistemic": round(float(epistemic[i]), 8) if len(epistemic) else None,
                }
            )

    if rows:
        ale_mean = sum(r["aleatoric"] or 0.0 for r in rows) / len(rows)
        epi_values = [r["epistemic"] for r in rows if r["epistemic"] is not None]
        epi_mean = sum(epi_values) / len(epi_values) if epi_values else 0.0
        print(f"Uncertainty summary: detections={len(rows)} aleatoric_mean={ale_mean:.6f} epistemic_mean={epi_mean:.6f}")
    else:
        print("Uncertainty summary: no detections above threshold.")

    json_out = Path(args.json_out) if args.json_out else Path(args.project) / args.name / "uncertainty_predictions.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved uncertainty predictions to {json_out}")


if __name__ == "__main__":
    main()
