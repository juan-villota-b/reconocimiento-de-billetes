#!/usr/bin/env python3
"""Validate the PC toolchain: YOLOv8n -> ONNX -> ORT -> Torch-Pruning -> ONNX.

This is a preparation-phase sanity check, not a project experiment. It uses the
COCO-pretrained yolov8n.pt so it can run before the banknote model is trained.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "toolchain"
OUT.mkdir(parents=True, exist_ok=True)


def bench(session, input_name, x, warmup=20, runs=100):
    for _ in range(warmup):
        session.run(None, {input_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: x})
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "median_ms": round(statistics.median(times), 2),
        "mean_ms": round(statistics.mean(times), 2),
        "p95_ms": round(times[int(0.95 * len(times)) - 1], 2),
        "min_ms": round(times[0], 2),
        "max_ms": round(times[-1], 2),
        "stdev_ms": round(statistics.pstdev(times), 2),
    }


def main():
    import torch
    from ultralytics import YOLO

    result = {"torch": torch.__version__, "threads": torch.get_num_threads()}
    MODEL = ROOT / "models" / "pretrained" / "yolov8n.pt"
    model_path = MODEL if MODEL.exists() else Path("yolov8n.pt")
    model = YOLO(str(model_path))
    result["model"] = "yolov8n.pt (COCO)"
    result["params"] = sum(p.numel() for p in model.model.parameters())
    result["size_pt_mb"] = round(model_path.stat().st_size / 1e6, 2)

    # export next to the model, then keep a canonical copy in results/toolchain
    exported = Path(model.export(format="onnx", imgsz=640, opset=17, dynamic=False,
                                 simplify=True, nms=False, batch=1, device="cpu"))
    onnx_path = OUT / "yolov8n.onnx"
    if exported.resolve() != onnx_path.resolve():
        import shutil
        shutil.copy2(exported, onnx_path)
    result["onnx_size_mb"] = round(onnx_path.stat().st_size / 1e6, 2)
    result["onnx_path"] = str(onnx_path)

    import onnx
    import onnxruntime as ort
    m = onnx.load(onnx_path)
    onnx.checker.check_model(m)
    result["onnx_ok"] = True
    result["onnx_ops"] = len(m.graph.node)
    result["ort_providers"] = ort.get_available_providers()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    result["input"] = {"name": inp.name, "shape": inp.shape, "type": inp.type}
    result["outputs"] = [{"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()]
    x = np.random.rand(1, 3, 640, 640).astype(np.float32)
    result["ort_fp32_pc"] = bench(sess, inp.name, x)

    # torch-p pruning
    import torch_pruning as tp
    result["torch_pruning"] = tp.__version__
    example = torch.randn(1, 3, 640, 640)
    dg = tp.DependencyGraph().build_dependency(model.model, example_inputs=example)
    result["depgraph_ok"] = True
    # count ops before
    macs, params = tp.utils.count_ops_and_params(model.model, example)
    result["before"] = {"macs": int(macs), "params": int(params)}

    ignored = [model.model.model[-1]]
    pruner = tp.pruner.GroupNormPruner(
        model.model,
        example_inputs=example,
        importance=tp.importance.GroupMagnitudeImportance(p=2),
        pruning_ratio=0.1,
        ignored_layers=ignored,
        round_to=8,
    )
    pruner.step()
    with torch.no_grad():
        out = model.model(example)
    result["pruned_forward_ok"] = True
    macs2, params2 = tp.utils.count_ops_and_params(model.model, example)
    result["after"] = {"macs": int(macs2), "params": int(params2),
                       "param_ratio": round(params2 / params, 4),
                       "mac_ratio": round(macs2 / macs, 4)}

    torch.save(model.model, OUT / "yolov8n_pruned10.pt")
    result["pruned_pt_mb"] = round((OUT / "yolov8n_pruned10.pt").stat().st_size / 1e6, 2)

    # export pruned model via torch.onnx (Ultralytics export may reject the new structure)
    try:
        pruned_onnx = OUT / "yolov8n_pruned10.onnx"
        torch.onnx.export(
            model.model, example, pruned_onnx,
            input_names=["images"], output_names=["output0"],
            opset_version=17, do_constant_folding=True,
        )
        onnx.checker.check_model(onnx.load(pruned_onnx))
        result["pruned_onnx_ok"] = True
        result["pruned_onnx_mb"] = round(pruned_onnx.stat().st_size / 1e6, 2)
        s2 = ort.InferenceSession(str(pruned_onnx), so, providers=["CPUExecutionProvider"])
        result["pruned_ort_fp32_pc"] = bench(s2, s2.get_inputs()[0].name, x)
    except Exception as exc:  # noqa: BLE001
        result["pruned_onnx_ok"] = False
        result["pruned_onnx_error"] = repr(exc)

    (OUT / "pc_toolchain.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
