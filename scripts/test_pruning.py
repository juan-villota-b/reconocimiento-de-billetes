#!/usr/bin/env python3
"""Test structured pruning of YOLOv8n with Torch-Pruning on the current stack.

Adapts the official C2f_v2 replacement (Torch-Pruning examples/yolov8) to
Ultralytics 8.4.x, then prunes 10% of channels in backbone/neck, verifies the
forward pass and exports ONNX.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "toolchain"
OUT.mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO
from ultralytics.nn.modules import Bottleneck, C2f, Conv, Detect

import torch_pruning as tp


class C2f_v2(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv0 = Conv(c1, self.c, 1, 1)
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


def transfer_weights(c2f: C2f, c2f_v2: C2f_v2):
    c2f_v2.cv2 = c2f.cv2
    c2f_v2.m = c2f.m
    sd = c2f.state_dict()
    sd2 = c2f_v2.state_dict()
    old = sd["cv1.conv.weight"]
    half = old.shape[0] // 2
    sd2["cv0.conv.weight"] = old[:half]
    sd2["cv1.conv.weight"] = old[half:]
    for k in ["weight", "bias", "running_mean", "running_var"]:
        b = sd[f"cv1.bn.{k}"]
        sd2[f"cv0.bn.{k}"] = b[:half]
        sd2[f"cv1.bn.{k}"] = b[half:]
    # preserve BatchNorm hyperparameters of the parent model (Ultralytics uses eps=1e-3)
    for dst in (c2f_v2.cv0.bn, c2f_v2.cv1.bn):
        dst.eps = c2f.cv1.bn.eps
        dst.momentum = c2f.cv1.bn.momentum
        dst.num_batches_tracked = c2f.cv1.bn.num_batches_tracked.clone()
    for k in sd:
        if not k.startswith("cv1."):
            sd2[k] = sd[k]
    c2f_v2.load_state_dict(sd2)
    # Ultralytics stores graph metadata (f, i, type, np) as plain attributes
    for attr in dir(c2f):
        try:
            val = getattr(c2f, attr)
        except Exception:
            continue
        if not callable(val) and "_" not in attr:
            setattr(c2f_v2, attr, val)


def replace_c2f(module):
    for name, child in module.named_children():
        if isinstance(child, C2f):
            shortcut = child.m[0].cv1.conv.in_channels == child.m[0].cv2.conv.out_channels and hasattr(child.m[0], "add") and child.m[0].add
            v2 = C2f_v2(child.cv1.conv.in_channels, child.cv2.conv.out_channels,
                        n=len(child.m), shortcut=shortcut,
                        g=child.m[0].cv2.conv.groups,
                        e=child.c / child.cv2.conv.out_channels)
            transfer_weights(child, v2)
            setattr(module, name, v2)
        else:
            replace_c2f(child)


def bench(session, name, x, warmup=20, runs=100):
    for _ in range(warmup):
        session.run(None, {name: x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        session.run(None, {name: x})
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"median_ms": round(statistics.median(ts), 2),
            "p95_ms": round(ts[int(0.95 * len(ts)) - 1], 2),
            "min_ms": round(ts[0], 2), "max_ms": round(ts[-1], 2)}


def main():
    ap = argparse.ArgumentParser(description="Structured pruning smoke test (Torch-Pruning).")
    ap.add_argument("--model", default=str(ROOT / "models" / "pretrained" / "yolov8n.pt"),
                    help="Ultralytics .pt checkpoint (any class count).")
    ap.add_argument("--ratio", type=float, default=0.1, help="Channel pruning ratio.")
    ap.add_argument("--out", default=str(OUT / "yolov8n_pruned10.pt"))
    ap.add_argument("--json", default=str(OUT / "pruning_test.json"))
    args = ap.parse_args()
    out_pt = Path(args.out)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    res = {"source_model": args.model, "pruning_ratio": args.ratio}
    MODEL = Path(args.model)
    model = YOLO(str(MODEL) if MODEL.exists() else args.model)
    base = model.model
    base.eval()
    example = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out0 = base(example)
    out0_flat = out0[0] if isinstance(out0, (tuple, list)) else out0
    macs0, params0 = tp.utils.count_ops_and_params(base, example)
    res["before"] = {"macs": int(macs0), "params": int(params0)}

    replace_c2f(base)
    base.eval()
    with torch.no_grad():
        out1 = base(example)
    out1_flat = out1[0] if isinstance(out1, (tuple, list)) else out1
    res["c2f_v2_ok"] = True
    res["c2f_v2_max_abs_diff"] = float((out0_flat - out1_flat).abs().max())
    macs1, params1 = tp.utils.count_ops_and_params(base, example)
    res["after_c2f_v2"] = {"macs": int(macs1), "params": int(params1)}

    ignored = [m for m in base.modules() if isinstance(m, Detect)]
    pruner = tp.pruner.GroupNormPruner(
        base, example,
        importance=tp.importance.GroupMagnitudeImportance(p=2),
        iterative_steps=1,
        pruning_ratio=args.ratio,
        ignored_layers=ignored,
        round_to=8,
    )
    res["num_groups"] = len(getattr(pruner, "_groups", []))
    pruner.step()
    base.eval()
    with torch.no_grad():
        out2 = base(example)
    out2_flat = out2[0] if isinstance(out2, (tuple, list)) else out2
    res["forward_ok"] = bool(torch.isfinite(out2_flat).all())
    macs2, params2 = tp.utils.count_ops_and_params(base, example)
    res["after_prune"] = {"macs": int(macs2), "params": int(params2),
                          "param_ratio": round(params2 / params0, 4),
                          "mac_ratio": round(macs2 / macs0, 4)}

    torch.save(base, out_pt)
    res["pruned_pt_mb"] = round(out_pt.stat().st_size / 1e6, 2)

    try:
        p = out_pt.with_suffix(".onnx")
        torch.onnx.export(base, example, p, input_names=["images"], output_names=["output0"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
        res["onnx_ok"] = True
        res["onnx_mb"] = round(p.stat().st_size / 1e6, 2)
        import onnx
        onnx.checker.check_model(onnx.load(p))
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        s = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        x = np.random.rand(1, 3, 640, 640).astype(np.float32)
        res["ort_pc"] = bench(s, s.get_inputs()[0].name, x)
    except Exception as exc:  # noqa: BLE001
        res["onnx_ok"] = False
        res["onnx_error"] = repr(exc)

    (out_json).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
