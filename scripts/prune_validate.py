#!/usr/bin/env python3
"""Prune a YOLOv8 checkpoint, validate it, and export a single-output ONNX.

Phase 0.2-0.3 of the optimization plan: materialize a structured prune from the
corrected banknote baseline, measure inherited-weight mAP on a split, and export
an ONNX with one decoded output ``[1, 4+nc, 8400]`` instead of the intermediate
feature maps that the smoke test captured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]

from ultralytics import YOLO
from ultralytics.nn.modules import Detect

import torch_pruning as tp

from test_pruning import replace_c2f


class ExportWrapper(nn.Module):
    """Return only the decoded detection tensor, not the intermediate maps."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        y = self.model(x)
        return y[0] if isinstance(y, (tuple, list)) else y


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bench(session, name, x, warmup=20, runs=100):
    for _ in range(warmup):
        session.run(None, {name: x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        session.run(None, {name: x})
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {
        "median_ms": round(statistics.median(ts), 2),
        "p95_ms": round(ts[int(0.95 * len(ts)) - 1], 2),
        "min_ms": round(ts[0], 2),
        "max_ms": round(ts[-1], 2),
    }


def tensor_dims(value_info):
    return [int(d.dim_value) for d in value_info.type.tensor_type.shape.dim]


def main():
    ap = argparse.ArgumentParser(description="Prune, validate and export a YOLOv8 checkpoint.")
    ap.add_argument("--model", default=str(ROOT / "models" / "baseline" / "billetes_yolov8n_best.pt"))
    ap.add_argument("--ratio", type=float, default=0.10)
    ap.add_argument(
        "--round-to",
        type=int,
        default=1,
        help="Round pruned channels to this multiple. Keep 1 for C2f_v2: 8 corrupts its concat layout.",
    )
    ap.add_argument(
        "--ignore-c2f",
        action="store_true",
        help="Do not prune C2f_v2 blocks (diagnostic / conservative route).",
    )
    ap.add_argument("--data", default=str(ROOT / "dataset" / "billetes_det_v1" / "data.yaml"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default=str(ROOT / "experiments" / "opt" / "pruned10"))
    args = ap.parse_args()

    model_path = Path(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "billetes_yolov8n_pruned10.onnx"
    json_path = out_dir / "pruned10_val.json"

    res = {
        "source_model": str(model_path),
        "source_sha256": sha256(model_path),
        "pruning_ratio": args.ratio,
        "round_to": args.round_to,
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
    }

    model = YOLO(str(model_path))
    base = model.model
    base.eval()
    example = torch.randn(1, 3, args.imgsz, args.imgsz)

    with torch.no_grad():
        out0 = base(example)
    out0 = out0[0] if isinstance(out0, (tuple, list)) else out0
    macs0, params0 = tp.utils.count_ops_and_params(base, example)
    res["before"] = {"macs": int(macs0), "params": int(params0)}

    replace_c2f(base)
    base.eval()
    with torch.no_grad():
        out1 = base(example)
    out1 = out1[0] if isinstance(out1, (tuple, list)) else out1
    res["c2f_v2_max_abs_diff"] = float((out0 - out1).abs().max())

    ignored = [m for m in base.modules() if isinstance(m, Detect)]
    if args.ignore_c2f:
        from test_pruning import C2f_v2

        ignored += [m for m in base.modules() if isinstance(m, C2f_v2)]
    pruner = tp.pruner.GroupNormPruner(
        base,
        example,
        importance=tp.importance.GroupMagnitudeImportance(p=2),
        iterative_steps=1,
        pruning_ratio=args.ratio,
        ignored_layers=ignored,
        round_to=args.round_to,
    )
    res["num_groups"] = len(getattr(pruner, "_groups", []))
    pruner.step()
    base.eval()
    with torch.no_grad():
        out2 = base(example)
    out2 = out2[0] if isinstance(out2, (tuple, list)) else out2
    res["forward_ok"] = bool(torch.isfinite(out2).all())

    macs1, params1 = tp.utils.count_ops_and_params(base, example)
    res["after_prune"] = {
        "macs": int(macs1),
        "params": int(params1),
        "param_ratio": round(params1 / params0, 4),
        "mac_ratio": round(macs1 / macs0, 4),
    }

    model.model = base
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        plots=False,
        project=str(out_dir),
        name=f"{args.split}_val",
        exist_ok=True,
        verbose=True,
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

    res["metrics"] = {
        "map50_95": float(metrics.box.map),
        "map50": float(metrics.box.map50),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "per_class": per_class,
    }

    wrapper = ExportWrapper(base).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            example,
            onnx_path,
            input_names=["images"],
            output_names=["output0"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    import onnx

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    res["onnx"] = {
        "path": str(onnx_path),
        "mb": round(onnx_path.stat().st_size / 1e6, 2),
        "inputs": [(i.name, tensor_dims(i)) for i in onnx_model.graph.input],
        "outputs": [(o.name, tensor_dims(o)) for o in onnx_model.graph.output],
    }
    assert len(onnx_model.graph.output) == 1, "ONNX must have exactly one output"

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    x = example.numpy()
    with torch.no_grad():
        y_torch = base(example)
    y_torch = y_torch[0] if isinstance(y_torch, (tuple, list)) else y_torch
    y_onnx = session.run(None, {session.get_inputs()[0].name: x})[0]
    res["onnx_parity_max_abs"] = float(np.abs(y_torch.numpy() - y_onnx).max())
    res["ort_pc"] = bench(session, session.get_inputs()[0].name, x)

    json_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
