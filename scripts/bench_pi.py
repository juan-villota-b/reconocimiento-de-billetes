#!/usr/bin/env python3
"""Benchmark an ONNX model on the Orange Pi 4A CPU.

Measures model-only latency (no pre/post), peak RSS, temperature and cpufreq.
Run with:  python bench_pi.py --model m.onnx --threads 8 --cpus 0-7 --runs 100
"""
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
import psutil


def read_int(path):
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return None


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except Exception:
        return None


def temps():
    out = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        t = read_int(z / "temp")
        n = read_text(z / "type")
        if t is not None:
            out[n or z.name] = round(t / 1000.0, 2)
    return out


def freqs():
    out = {}
    for p in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*")):
        out[p.name] = {
            "cur_khz": read_int(p / "scaling_cur_freq"),
            "max_khz": read_int(p / "cpuinfo_max_freq"),
            "governor": read_text(p / "scaling_governor"),
        }
    return out


def parse_cpus(s: str):
    cpus = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            cpus.update(range(int(a), int(b) + 1))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cpus", default="0-7")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cpus = parse_cpus(args.cpus)
    try:
        os.sched_setaffinity(0, cpus)
        affinity = sorted(os.sched_getaffinity(0))
    except Exception as exc:  # noqa: BLE001
        affinity = f"error: {exc}"

    load0 = os.getloadavg()
    t0 = temps()
    f0 = freqs()

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    t_load0 = time.perf_counter()
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t_load0) * 1000
    inp = sess.get_inputs()[0]
    rng = np.random.default_rng(0)
    x = rng.random((1, 3, 640, 640), dtype=np.float32)

    for _ in range(args.warmup):
        sess.run(None, {inp.name: x})
    rss_after_warmup = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    times = []
    for _ in range(args.runs):
        t = time.perf_counter()
        sess.run(None, {inp.name: x})
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    proc = psutil.Process()
    t1 = temps()
    f1 = freqs()

    def q(p):
        return round(times[min(len(times) - 1, int(p * len(times)))], 2)

    res = {
        "model": str(Path(args.model).name),
        "model_bytes": Path(args.model).stat().st_size,
        "ort": ort.__version__,
        "providers": ort.get_available_providers(),
        "threads": args.threads,
        "cpus_requested": args.cpus,
        "affinity": affinity,
        "input": {"name": inp.name, "shape": inp.shape, "type": inp.type},
        "outputs": [{"name": o.name, "shape": o.shape} for o in sess.get_outputs()],
        "load_ms": round(load_ms, 1),
        "warmup": args.warmup,
        "runs": args.runs,
        "median_ms": q(0.50),
        "mean_ms": round(statistics.mean(times), 2),
        "p95_ms": q(0.95),
        "p99_ms": q(0.99),
        "min_ms": round(times[0], 2),
        "max_ms": round(times[-1], 2),
        "stdev_ms": round(statistics.pstdev(times), 2),
        "fps_median": round(1000 / q(0.50), 2),
        "rss_after_warmup_kb": rss_after_warmup,
        "rss_peak_kb": rss,
        "rss_peak_mb": round(rss / 1024, 1),
        "rss_current_mb": round(proc.memory_info().rss / 1024 / 1024, 1),
        "temp_before": t0,
        "temp_after": t1,
        "freq_before": f0,
        "freq_after": f1,
        "load_before": [round(v, 2) for v in load0],
        "load_after": [round(v, 2) for v in os.getloadavg()],
    }
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()
