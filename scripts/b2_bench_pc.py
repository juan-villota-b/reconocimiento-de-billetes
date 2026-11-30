#!/usr/bin/env python3
"""Benchmark an ONNX model on the PC: latency, p95, peak RSS, size."""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def vm_hwm_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    x = np.random.rand(*shape).astype(np.float32)

    for _ in range(args.warmup):
        sess.run(None, {inp.name: x})
    ts = []
    for _ in range(args.runs):
        t = time.perf_counter()
        sess.run(None, {inp.name: x})
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    out = {
        "model": args.model,
        "size_mb": round(Path(args.model).stat().st_size / 1e6, 2),
        "input_shape": shape,
        "threads": args.threads,
        "warmup": args.warmup,
        "runs": args.runs,
        "load_ms": round(load_ms, 1),
        "median_ms": round(statistics.median(ts), 2),
        "p95_ms": round(ts[int(0.95 * len(ts)) - 1], 2),
        "min_ms": round(ts[0], 2),
        "max_ms": round(ts[-1], 2),
        "rss_peak_mb": vm_hwm_mb(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
