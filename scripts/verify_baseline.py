#!/usr/bin/env python3
"""Independent verification of the trained banknote baseline.

1. Validates a .pt checkpoint on val and test with Ultralytics and dumps metrics.
2. Checks the exported ONNX (checker, IO shapes), compares PyTorch vs ONNX Runtime
   outputs on the same input, and benchmarks ORT CPU latency.

Example:
    .venv/bin/python scripts/verify_baseline.py \
        --weights models/baseline/billetes_yolov8n_best.pt \
        --onnx models/baseline/billetes_yolov8n.onnx \
        --out experiments/baseline/local_verification.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics_dict(r) -> dict:
    box = r.box
    names = r.names
    return {
        "class_names": [names[i] for i in range(len(names))],
        "map50_95": float(box.map),
        "map50": float(box.map50),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class_map50_95": {
            names[i]: float(v) for i, v in enumerate(box.maps)
        },
        "per_class_ap50": (
            {names[i]: float(v) for i, v in enumerate(box.ap50)}
            if hasattr(box, "ap50") else {}
        ),
        "speed_ms_per_image": {k: float(v) for k, v in r.speed.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--onnx", default="")
    ap.add_argument("--data", default=str(ROOT / "dataset" / "billetes_det_v1" / "data.yaml"))
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    weights = Path(args.weights)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res: dict = {
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "weights_bytes": weights.stat().st_size,
        "torch": torch.__version__,
        "splits": {},
    }

    model = YOLO(str(weights))
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        r = model.val(
            data=args.data, split=split, imgsz=args.imgsz, batch=args.batch,
            device="cpu", workers=args.workers, plots=False, verbose=False,
        )
        res["splits"][split] = metrics_dict(r)

    if args.onnx:
        onnx_path = Path(args.onnx)
        import onnx
        import onnxruntime as ort

        m = onnx.load(str(onnx_path))
        onnx.checker.check_model(m)
        res["onnx"] = {
            "path": str(onnx_path),
            "bytes": onnx_path.stat().st_size,
            "sha256": sha256(onnx_path),
            "opset": [(o.domain or "ai.onnx", o.version) for o in m.opset_import],
            "inputs": [[d.name, [x.dim_value for x in d.type.tensor_type.shape.dim]]
                       for d in m.graph.input],
            "outputs": [[d.name, [x.dim_value for x in d.type.tensor_type.shape.dim]]
                        for d in m.graph.output],
            "nodes": len(m.graph.node),
        }

        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        x = np.random.rand(1, 3, args.imgsz, args.imgsz).astype(np.float32)
        for _ in range(10):
            sess.run(None, {input_name: x})
        ts = []
        for _ in range(50):
            t = time.perf_counter()
            sess.run(None, {input_name: x})
            ts.append((time.perf_counter() - t) * 1000)
        ts.sort()

        pt_model = model.model.eval()
        with torch.no_grad():
            pt_out = pt_model(torch.from_numpy(x))
        pt_arr = (pt_out[0] if isinstance(pt_out, (tuple, list)) else pt_out).numpy()
        ort_arr = sess.run(None, {input_name: x})[0]
        res["onnx"]["max_abs_diff_vs_torch"] = float(np.abs(pt_arr - ort_arr).max())
        res["onnx"]["output_shape"] = list(ort_arr.shape)
        res["onnx"]["ort_cpu_ms"] = {
            "threads": 8,
            "runs": 50,
            "median": round(statistics.median(ts), 2),
            "p95": round(ts[int(0.95 * len(ts)) - 1], 2),
            "min": round(ts[0], 2),
            "max": round(ts[-1], 2),
        }

    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
