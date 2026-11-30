#!/usr/bin/env python3
"""Benchmark an ONNX model on the Orange Pi without touching other services."""
from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def read_temp() -> dict:
    temps = {}
    for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            name = (p / "type").read_text().strip()
            val = int((p / "temp").read_text().strip()) / 1000.0
            temps[name] = round(val, 1)
        except Exception:
            pass
    return temps


def read_freq() -> dict:
    freqs = {}
    for cpu in (0, 4):
        p = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
        try:
            freqs[f"cpu{cpu}_mhz"] = round(int(p.read_text().strip()) / 1000, 0)
        except Exception:
            pass
    return freqs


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

    before = {"load": list(os.getloadavg()), "temp": read_temp(), "freq": read_freq()}
    for _ in range(args.warmup):
        sess.run(None, {inp.name: x})
    ts = []
    for _ in range(args.runs):
        t = time.perf_counter()
        sess.run(None, {inp.name: x})
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    after = {"load": list(os.getloadavg()), "temp": read_temp(), "freq": read_freq()}

    out = {
        "model": str(Path(args.model).name),
        "model_path": str(args.model),
        "size_mb": round(Path(args.model).stat().st_size / 1e6, 2),
        "input_shape": shape,
        "threads": args.threads,
        "warmup": args.warmup,
        "runs": args.runs,
        "load_ms": round(load_ms, 1),
        "median_ms": round(statistics.median(ts), 2),
        "p95_ms": round(ts[int(0.95 * len(ts)) - 1], 2),
        "p99_ms": round(ts[int(0.99 * len(ts)) - 1], 2),
        "min_ms": round(ts[0], 2),
        "max_ms": round(ts[-1], 2),
        "fps_median": round(1000.0 / statistics.median(ts), 2),
        "rss_peak_mb": vm_hwm_mb(),
        "before": before,
        "after": after,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
