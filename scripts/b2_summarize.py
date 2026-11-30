#!/usr/bin/env python3
"""Summarize B2 measured points and compute the 3D Pareto front (latency, size, mAP)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B2 = ROOT / "experiments" / "opt" / "b2"


def load_point(name, model_path, map_path, bench_path, bits, resolution):
    m = json.loads(Path(map_path).read_text())
    b = json.loads(Path(bench_path).read_text())
    return {
        "name": name,
        "bits": bits,
        "resolution": resolution,
        "map50_95": m["map50_95"],
        "map50": m["map50"],
        "per_class": m["per_class"],
        "pc_median_ms": b["median_ms"],
        "pc_p95_ms": b["p95_ms"],
        "rss_peak_mb": b["rss_peak_mb"],
        "size_mb": b["size_mb"],
        "model": str(model_path),
    }


def dominates(a, b):
    # minimize latency and size, maximize mAP
    return (
        a["pc_median_ms"] <= b["pc_median_ms"]
        and a["size_mb"] <= b["size_mb"]
        and a["map50_95"] >= b["map50_95"]
        and (
            a["pc_median_ms"] < b["pc_median_ms"]
            or a["size_mb"] < b["size_mb"]
            or a["map50_95"] > b["map50_95"]
        )
    )


def main():
    points = []
    points.append(load_point(
        "int8_384", B2 / "res384" / "billetes_yolov8n_int8_384.onnx",
        B2 / "res384" / "int8_val.json", B2 / "bench_pc" / "int8_384.json",
        [1] * 9, 384,
    ))
    points.append(load_point(
        "fp32_384", B2 / "res384" / "billetes_yolov8n_best.onnx",
        B2 / "res384" / "fp32_val.json", B2 / "bench_pc" / "fp32_384.json",
        [0] * 9, 384,
    ))
    spec = {
        "head_fp32": [1, 1, 1, 1, 1, 1, 1, 0, 0],
        "cls_fp32": [1, 1, 1, 1, 1, 1, 1, 1, 0],
        "box_fp32": [1, 1, 1, 1, 1, 1, 1, 0, 1],
        "b3_fp32": [1, 1, 0, 1, 1, 1, 1, 1, 1],
        "b7_fp32": [1, 1, 1, 1, 1, 1, 0, 1, 1],
    }
    for name, bits in spec.items():
        points.append(load_point(
            name, B2 / "res384" / "mixed" / f"{name}.onnx",
            B2 / "res384" / "mixed" / "val" / f"{name}.json",
            B2 / "res384" / "mixed" / "bench" / f"{name}.json",
            bits, 384,
        ))

    # Other resolutions (all INT8) for context.
    for res in (320, 416, 512):
        points.append(load_point(
            f"int8_{res}", B2 / f"res{res}" / f"billetes_yolov8n_int8_{res}.onnx",
            B2 / f"res{res}" / "int8_val.json" if (B2 / f"res{res}" / "int8_val.json").exists() else B2 / "res" / f"int8_{res}_val" / "results.json",
            B2 / "bench_pc" / f"int8_{res}.json",
            [1] * 9, res,
        ))

    front = [p for p in points if not any(dominates(q, p) for q in points if q is not p)]
    out = {"points": points, "pareto_3d": front}
    (B2 / "results_384.json").write_text(json.dumps(out, indent=2))

    print(f"{'name':12s} {'res':>4s} {'mAP':>7s} {'5k':>7s} {'2k':>7s} {'PC ms':>7s} {'RSS':>6s} {'size':>6s}")
    for p in sorted(points, key=lambda x: (x["resolution"], x["pc_median_ms"])):
        print(f"{p['name']:12s} {p['resolution']:4d} {p['map50_95']:7.4f} "
              f"{p['per_class']['5000']['map50_95']:7.4f} {p['per_class']['2000']['map50_95']:7.4f} "
              f"{p['pc_median_ms']:7.2f} {p['rss_peak_mb']:6.1f} {p['size_mb']:6.2f}")
    print("\nPareto 3D (latency, size, mAP):")
    for p in sorted(front, key=lambda x: x["pc_median_ms"]):
        print(f"  {p['name']:12s} res={p['resolution']} mAP={p['map50_95']:.4f} "
              f"PC={p['pc_median_ms']:.2f}ms size={p['size_mb']:.2f}MB")


if __name__ == "__main__":
    main()
