#!/usr/bin/env python3
"""Build assets/model_card.json from the frozen training and benchmark artifacts.

Everything the model page shows comes from this file, so the numbers have one
source of truth and the runtime never hardcodes metrics. Run from the project
root:

    pagina-web/.venv/bin/python pagina-web/tools/build_model_card.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "pagina-web"
OUT = WEB / "assets" / "model_card.json"

MODELS = {
    "fp32": {
        "label": "FP32",
        "file": "billetes_yolov8n.onnx",
        "source": ROOT / "models" / "baseline" / "billetes_yolov8n.onnx",
        "precision": "float32",
        "opset": 17,
        "nodes": 233,
        "parameters": 3_139_218,
        "gflops": 8.76,
        "calibration_images": None,
    },
    "int8": {
        "label": "INT8",
        "file": "billetes_yolov8n_int8.onnx",
        "source": ROOT / "results" / "quant" / "billetes_yolov8n_int8.onnx",
        "precision": "int8 (QDQ)",
        "opset": 17,
        "nodes": 606,
        "parameters": 3_139_218,
        "gflops": 8.76,
        "calibration_images": 100,
    },
}

# One categorical colour per denomination, taken from the TAM Labs palette so
# boxes, chips and tables share the same visual language.
CLASSES = [
    {"id": 0, "name": "100000", "value_cop": 100_000, "label": "100.000", "color": "#145f79"},
    {"id": 1, "name": "5000", "value_cop": 5_000, "label": "5.000", "color": "#8a6a12"},
    {"id": 2, "name": "50000", "value_cop": 50_000, "label": "50.000", "color": "#763a63"},
    {"id": 3, "name": "10000", "value_cop": 10_000, "label": "10.000", "color": "#55603f"},
    {"id": 4, "name": "2000", "value_cop": 2_000, "label": "2.000", "color": "#a8432a"},
    {"id": 5, "name": "20000", "value_cop": 20_000, "label": "20.000", "color": "#1f45c8"},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def pi_bench(summary: dict) -> dict:
    rows = {}
    for run in summary["runs"]:
        # The pruned10 smoke test is not the deliverable and keeps a different
        # graph; it must not overwrite the baseline FP32 row.
        if "pruned" in run["file"] or "pruned" in run["model"]:
            continue
        model = "int8" if "int8" in run["model"] else "fp32"
        key = f"t{run['threads']}"
        rows.setdefault(model, {})[key] = {
            "threads": run["threads"],
            "cpus": run["cpus"],
            "median_ms": run["median_ms"],
            "p95_ms": run["p95_ms"],
            "p99_ms": run["p99_ms"],
            "fps": run["fps_median"],
            "rss_mb": run["rss_mb"],
            "temp_max_c": run["temp_max_c"],
            "file": Path(run["file"]).name,
        }
    return rows


def main() -> None:
    metrics = load(ROOT / "experiments" / "baseline" / "metrics_corrected.json")
    summary = load(ROOT / "results" / "pi_bench" / "billetes_summary.json")
    quant = load(ROOT / "results" / "quant" / "billetes_yolov8n_int8.json")

    models = {}
    for model_id, spec in MODELS.items():
        path = WEB / "assets" / "models" / spec["file"]
        if not path.exists():
            raise SystemExit(f"missing model: {path}")
        entry = {
            "id": model_id,
            "label": spec["label"],
            "file": spec["file"],
            "precision": spec["precision"],
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
            "opset": spec["opset"],
            "nodes": spec["nodes"],
            "parameters": spec["parameters"],
            "gflops": spec["gflops"],
            "input": {
                "name": "images",
                "shape": [1, 3, 640, 640],
                "dtype": "float32",
                "bytes": 1 * 3 * 640 * 640 * 4,
            },
            "output": {
                "name": "output0",
                "shape": [1, 10, 8400],
                "dtype": "float32",
                "bytes": 1 * 10 * 8400 * 4,
            },
            "accuracy": {
                "map50_95": None,
                "note": "Sin evaluar en val/test; solo comparación cualitativa en vivo.",
            },
        }
        if model_id == "int8":
            entry["calibration_images"] = spec["calibration_images"]
            entry["op_types"] = quant["op_types_top"]
            entry["quantize_linear"] = quant["quantize_linear"]
            entry["dequantize_linear"] = quant["dequantize_linear"]
            entry["qlinearconv"] = quant["qlinearconv"]
        models[model_id] = entry

    payload = {
        "meta": {
            "generated": date.today().isoformat(),
            "source": "dataset/billetes_det_v1",
            "training": {
                "architecture": "YOLOv8n",
                "framework": "Ultralytics 8.4.220",
                "epochs": 50,
                "best_epoch": 49,
                "imgsz": 640,
                "batch": 32,
                "optimizer": "SGD (auto)",
                "cos_lr": True,
                "close_mosaic": 10,
                "cache": "ram",
                "seed": 42,
                "deterministic": True,
                "patience": 50,
                "gpu": "1x Tesla T4",
                "duration_s": 3489.7,
                "dataset_images": 14_261,
                "dataset_instances": 14_499,
                "splits": {"train": 9832, "val": 2198, "test": 2231},
            },
        },
        "classes": CLASSES,
        "models": models,
        "metrics": {
            "val": metrics["val"],
            "test": metrics["test"],
            "mapping_note": metrics["class_mapping_correction"],
        },
        "bench_pi": {
            "device": summary["device"],
            "runtime": summary["runtime"],
            "protocol": summary["protocol"],
            "models": pi_bench(summary),
        },
        "bench_dev_pc": {
            "device": "PC de desarrollo · x86_64 · 12 hilos",
            "note": "Medición ilustrativa; no es la placa. En x86 el INT8 resultó más lento.",
            "models": {
                "fp32": {"median_ms": 33.8},
                "int8": {"median_ms": 64.2},
            },
        },
        "limitations": [
            "Entrada fija de 640×640: un billete que ocupa ~6 % del área puede confundirse (20.000 predicho como 5.000).",
            "No hay un segundo clasificador: la clase sale de las mismas 8400 filas del detector.",
            "El modelo no verifica autenticidad ni lee números de serie.",
            "INT8 no tiene mAP medido en val/test; la página solo compara detecciones en vivo.",
        ],
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes)")
    for model_id, entry in models.items():
        print(model_id, entry["size_bytes"], entry["sha256"][:12])


if __name__ == "__main__":
    main()
