#!/usr/bin/env python3
"""Common utilities for the B2 mixed-precision quantization search."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference
from PIL import Image

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

ROOT = Path(__file__).resolve().parents[1]

BLOCKS = [
    "B1_stem",
    "B2_p2",
    "B3_p3",
    "B4_sppf",
    "B5_neck_td",
    "B6_neck_p4",
    "B7_neck_p5",
    "B8_box",
    "B9_cls",
]
ALWAYS_FP32 = {"B10_dfl"}


def block_of_conv(name: str) -> str | None:
    """Map an ONNX Conv node name to a B2 block."""
    mm = re.match(r"/model\.(\d+)(?:/([^/]+))?", name)
    if not mm:
        return None
    idx = int(mm.group(1))
    sub = mm.group(2) or ""
    if idx == 22:
        if sub.startswith("cv2"):
            return "B8_box"
        if sub.startswith("cv3"):
            return "B9_cls"
        if sub.startswith("dfl"):
            return "B10_dfl"
        return "B8_box"
    if idx <= 1:
        return "B1_stem"
    if idx <= 4:
        return "B2_p2"
    if idx <= 8:
        return "B3_p3"
    if idx == 9:
        return "B4_sppf"
    if idx <= 15:
        return "B5_neck_td"
    if idx <= 18:
        return "B6_neck_p4"
    return "B7_neck_p5"


def block_stats(model_path: str | Path) -> dict:
    """Return per-block parameters and MACs for the static 640x640 graph."""
    m = onnx.load(str(model_path))
    m = shape_inference.infer_shapes(m)
    g = m.graph
    shapes = {}
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if dims:
            shapes[vi.name] = dims
    init = {i.name: i for i in g.initializer}

    macs = {b: 0 for b in BLOCKS + list(ALWAYS_FP32)}
    params = {b: 0 for b in BLOCKS + list(ALWAYS_FP32)}
    convs = {b: 0 for b in BLOCKS + list(ALWAYS_FP32)}
    unknown = []

    for n in g.node:
        if n.op_type != "Conv":
            continue
        w = init.get(n.input[1])
        if w is None:
            unknown.append(n.name)
            continue
        cout, cin, kh, kw = w.dims
        groups = 1
        for a in n.attribute:
            if a.name == "group":
                groups = a.i
        out = shapes.get(n.output[0])
        if not out:
            unknown.append(n.name)
            continue
        h, wd = out[2], out[3]
        n_macs = h * wd * cout * (cin // groups) * kh * kw
        n_params = cout * (cin // groups) * kh * kw + cout
        b = block_of_conv(n.name)
        if b is None or b not in macs:
            b = "B10_dfl" if "dfl" in n.name else "B8_box"
        macs[b] += n_macs
        params[b] += n_params
        convs[b] += 1

    total_macs = sum(macs.values())
    total_params = sum(params.values())
    return {
        "model": str(model_path),
        "blocks": BLOCKS,
        "always_fp32": sorted(ALWAYS_FP32),
        "macs": macs,
        "params": params,
        "convs": convs,
        "total_macs": total_macs,
        "total_params": total_params,
        "unknown_conv": unknown,
    }


def bits_to_int(bits) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def int_to_bits(value: int, n: int = len(BLOCKS)) -> list[int]:
    return [(value >> (n - 1 - i)) & 1 for i in range(n)]


def proxy(bits, stats: dict, t_fp32: float = 376.26, t_int8: float = 220.44,
          size_fp32: float = 12.78, size_int8: float = 3.58) -> dict:
    """Linear latency/size proxy. 1 = INT8, 0 = FP32."""
    macs_fp32 = stats["macs"]["B10_dfl"]
    params_fp32 = stats["params"]["B10_dfl"]
    for b, bit in zip(BLOCKS, bits):
        if not int(bit):
            macs_fp32 += stats["macs"][b]
            params_fp32 += stats["params"][b]
    mac_frac = macs_fp32 / stats["total_macs"]
    param_frac = params_fp32 / stats["total_params"]
    return {
        "latency_ms": t_int8 + (t_fp32 - t_int8) * mac_frac,
        "size_mb": size_int8 + (size_fp32 - size_int8) * param_frac,
        "macs_fp32_frac": mac_frac,
        "params_fp32_frac": param_frac,
    }


def pareto_front(points):
    """points: list of dicts with latency_ms, size_mb, bits. Minimize both."""
    ordered = sorted(points, key=lambda p: (p["latency_ms"], p["size_mb"]))
    front = []
    best_size = float("inf")
    for p in ordered:
        if p["size_mb"] < best_size - 1e-9:
            front.append(p)
            best_size = p["size_mb"]
    return front


def exclude_nodes(model: onnx.ModelProto, bits) -> list[str]:
    """Exclude all non-quantizable nodes, DFL, and Conv nodes in FP32 blocks."""
    quantizable = {"Conv", "Gemm", "MatMul"}
    exclude = []
    for n in model.graph.node:
        if n.op_type not in quantizable:
            exclude.append(n.name)
            continue
        if n.op_type != "Conv":
            continue
        b = block_of_conv(n.name)
        if b is None or b in ALWAYS_FP32:
            exclude.append(n.name)
            continue
        if b in BLOCKS and not int(bits[BLOCKS.index(b)]):
            exclude.append(n.name)
    return exclude


def letterbox(im: Image.Image, size: int = 640):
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
    def __init__(self, files, input_name, limit, size=640):
        self.files = [Path(f) for f in files[:limit]]
        self.input_name = input_name
        self.size = size
        self.i = 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        x = letterbox(Image.open(self.files[self.i]), self.size)
        self.i += 1
        return {self.input_name: x}


def quantize_policy(pre_path: str | Path, out_path: str | Path, bits,
                    calib_files, calib_n: int = 300, size: int = 640) -> dict:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src = onnx.load(str(pre_path))
    input_name = src.graph.input[0].name
    exclude = exclude_nodes(src, bits)
    quantize_static(
        str(pre_path),
        str(out_path),
        Reader(calib_files, input_name, calib_n, size=size),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        nodes_to_exclude=exclude,
        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
    )
    q = onnx.load(str(out_path))
    ops = {}
    for n in q.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    info = {
        "bits": [int(b) for b in bits],
        "policy_int": bits_to_int(bits),
        "path": str(out_path),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "nodes": len(q.graph.node),
        "conv": ops.get("Conv", 0),
        "quantize_linear": ops.get("QuantizeLinear", 0),
        "dequantize_linear": ops.get("DequantizeLinear", 0),
        "qlinearconv": ops.get("QLinearConv", 0),
        "excluded": len(exclude),
    }
    out_path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    return info


def select_candidates(front, k: int = 14) -> list[list[int]]:
    """Deterministic diverse selection: named policies + Pareto extremes + quantiles."""
    n = len(BLOCKS)
    chosen = []

    def add(bits):
        bits = [int(b) for b in bits]
        if bits not in chosen:
            chosen.append(bits)

    add([1] * n)  # all INT8
    add([0] * n)  # all FP32
    # Head branches and high-impact blocks in FP32, one at a time.
    for idx in [7, 8, 2, 6, 1, 0, 3, 4, 5]:
        bits = [1] * n
        bits[idx] = 0
        add(bits)
    # Head both branches FP32.
    bits = [1] * n
    bits[7] = bits[8] = 0
    add(bits)
    # High-resolution stem/P2 FP32.
    bits = [1] * n
    bits[0] = bits[1] = 0
    add(bits)
    # Neck FP32.
    bits = [1] * n
    bits[4] = bits[5] = bits[6] = 0
    add(bits)
    # Backbone P3/P4/P5 FP32.
    bits = [1] * n
    bits[2] = bits[3] = 0
    add(bits)

    # Pareto extremes and quantiles.
    if front:
        add(front[0]["bits"])  # min latency
        add(front[-1]["bits"])  # min size
        for q in np.linspace(0, len(front) - 1, min(6, len(front))):
            add(front[int(round(q))]["bits"])

    # Fill with deterministic diverse points from the front (stride).
    if front:
        stride = max(1, len(front) // max(1, k))
        for i in range(0, len(front), stride):
            add(front[i]["bits"])
            if len(chosen) >= k:
                break
    return chosen[:k]
