#!/usr/bin/env python3
"""Static PTQ INT8 (QDQ) of a YOLO ONNX model with ONNX Runtime.

Calibrates on images from the derived banknote dataset. This is a toolchain
validation on the COCO-pretrained model, not the final banknote model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from PIL import Image

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path(__file__).resolve().parents[1]


def letterbox(im: Image.Image, size=640):
    im = im.convert("RGB")
    w, h = im.size
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    im = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.transpose(a, (2, 0, 1))[None, ...]


class Reader(CalibrationDataReader):
    def __init__(self, files, input_name, limit):
        self.files = files[:limit]
        self.input_name = input_name
        self.i = 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        x = letterbox(Image.open(self.files[self.i]))
        self.i += 1
        return {self.input_name: x}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", type=int, default=200)
    args = ap.parse_args()

    model = onnx.load(args.model)
    input_name = model.graph.input[0].name
    files = sorted((ROOT / "dataset" / "billetes_det_v1" / "images" / "train").glob("*.jpg"))
    if not files:
        raise SystemExit("no calibration images")

    pre = Path(args.out).with_name(Path(args.out).stem + "_pre.onnx")
    try:
        quant_pre_process(args.model, str(pre), skip_symbolic_shape=False)
        src = str(pre)
        pre_ok = True
    except Exception as exc:  # noqa: BLE001
        print("quant_pre_process failed:", repr(exc))
        src = args.model
        pre_ok = False

    m = onnx.load(src)
    exclude = [n.name for n in m.graph.node if n.op_type not in {"Conv", "Gemm", "MatMul"}]
    quantize_static(
        src,
        args.out,
        Reader(files, input_name, args.calib),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        nodes_to_exclude=exclude,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )
    q = onnx.load(args.out)
    ops = {}
    for n in q.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    info = {
        "source": args.model,
        "output": args.out,
        "preprocess_ok": pre_ok,
        "calib_images": min(args.calib, len(files)),
        "size_mb": round(Path(args.out).stat().st_size / 1e6, 2),
        "nodes": len(q.graph.node),
        "op_types_top": dict(sorted(ops.items(), key=lambda kv: -kv[1])[:15]),
        "quantize_linear": ops.get("QuantizeLinear", 0),
        "dequantize_linear": ops.get("DequantizeLinear", 0),
        "qlinearconv": ops.get("QLinearConv", 0),
    }
    Path(args.out).with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
