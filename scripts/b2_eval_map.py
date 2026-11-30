#!/usr/bin/env python3
"""Evaluate mAP of a YOLO model (ONNX or .pt) on a split and save JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(ROOT / "dataset" / "billetes_det_v1" / "data.yaml"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="eval")
    args = ap.parse_args()

    model = YOLO(args.model)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device="cpu",
        plots=False,
        project=str(ROOT / "experiments" / "opt" / "b2" / "val"),
        name=args.name,
        exist_ok=True,
        verbose=False,
    )
    names = metrics.names
    per_class = {}
    for i, class_index in enumerate(metrics.box.ap_class_index):
        precision, recall, ap50, ap = metrics.box.class_result(i)
        per_class[names[int(class_index)]] = {
            "map50_95": float(ap),
            "ap50": float(ap50),
            "precision": float(precision),
            "recall": float(recall),
        }
    out = {
        "model": args.model,
        "split": args.split,
        "imgsz": args.imgsz,
        "map50_95": float(metrics.box.map),
        "map50": float(metrics.box.map50),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class": per_class,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
