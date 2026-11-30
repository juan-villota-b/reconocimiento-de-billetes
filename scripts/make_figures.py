#!/usr/bin/env python3
"""Generate evidence figures from the audit/benchmark results."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "evidence" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NAMES = {0: "100000", 1: "5000", 2: "50000", 3: "10000", 4: "20000", 5: "2000"}

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})


def latency():
    data = {
        "FP32": (396.45, 521.92, 12.85),
        "Podado 10%": (330.16, 440.61, 10.35),
        "INT8": (228.99, 272.57, 3.60),
        "Podado+INT8": (210.02, 246.87, 2.97),
    }
    labels = list(data)
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2))
    a = [data[k][0] for k in labels]
    b = [data[k][1] for k in labels]
    ax.bar(x - w / 2, a, w, label="8 hilos, 0-7", color="#1f77b4")
    ax.bar(x + w / 2, b, w, label="4 hilos, clúster 1.8 GHz", color="#ff7f0e")
    for i, (v, v2) in enumerate(zip(a, b)):
        ax.text(i - w / 2, v + 6, f"{v:.0f}", ha="center", fontsize=9)
        ax.text(i + w / 2, v2 + 6, f"{v2:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Latencia mediana (ms)")
    ax.set_title("YOLOv8n 640×640 en Orange Pi 4A (ONNX Runtime, batch 1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "latencia_pi.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for k, (a, b, s) in data.items():
        ax.scatter(s, a, s=70, label=k)
        ax.annotate(k, (s, a), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Tamaño del archivo ONNX (MB)")
    ax.set_ylabel("Latencia mediana, 8 hilos (ms)")
    ax.set_title("Tamaño vs latencia")
    ax.set_xlim(0, 14.5)
    fig.tight_layout()
    fig.savefig(FIG / "tamano_vs_latencia.png")
    plt.close(fig)


def dataset():
    s = json.load(open(ROOT / "results" / "dataset_audit" / "summary.json"))
    splits = ["train", "valid"]
    classes = list(range(6))
    x = np.arange(len(classes))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, sp in enumerate(splits):
        vals = [s["per_split"][sp]["per_class_instances"].get(str(c), 0) for c in classes]
        ax.bar(x + (i - 0.5) * w, vals, w, label=sp)
    ax.set_xticks(x, [NAMES[c] for c in classes])
    ax.set_xlabel("Denominación (COP)")
    ax.set_ylabel("Instancias")
    ax.set_title("Distribución de clases en el dataset original")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "distribucion_clases.png")
    plt.close(fig)

    # area distribution per class from raw labels
    raw = ROOT / "Deteccion de Billetes Colombianos.v3i.yolov8"
    areas = defaultdict(list)
    for split in ["train", "valid"]:
        for lp in (raw / split / "labels").glob("*.txt"):
            for line in lp.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                c = int(parts[0])
                v = list(map(float, parts[1:]))
                if len(v) == 4:
                    a = v[2] * v[3]
                elif len(v) >= 6:
                    xs, ys = v[0::2], v[1::2]
                    a = (max(xs) - min(xs)) * (max(ys) - min(ys))
                else:
                    continue
                areas[c].append(a)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bp = ax.boxplot([areas[c] for c in classes], tick_labels=[NAMES[c] for c in classes],
                    showfliers=False, patch_artist=True)
    for p in bp["boxes"]:
        p.set_facecolor("#9ecae1")
    ax.set_xlabel("Denominación (COP)")
    ax.set_ylabel("Área de la caja / área de la imagen")
    ax.set_title("Tamaño relativo de los billetes anotados")
    fig.tight_layout()
    fig.savefig(FIG / "area_bounding_boxes.png")
    plt.close(fig)


def temperatures():
    rows = list(csv.DictReader(open(ROOT / "results" / "pi_bench" / "all_runs.csv")))
    # pick clean runs only
    clean = [r for r in rows if r["file"].startswith("results/pi_bench/clean_")]
    labels = [f"{r['model'].replace('.onnx','')}\n{r['threads']}h {r['cpus']}" for r in clean]
    before = []
    after = []
    for r in clean:
        d = json.load(open(ROOT / r["file"]))
        before.append(max(d["temp_before"].values()))
        after.append(max(d["temp_after"].values()))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - 0.2, before, 0.4, label="inicio", color="#74c476")
    ax.bar(x + 0.2, after, 0.4, label="fin (100 inferencias)", color="#de2d26")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Temperatura máxima (°C)")
    ax.set_title("Temperatura durante el benchmark limpio (contenedores detenidos)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "temperatura_benchmark.png")
    plt.close(fig)


if __name__ == "__main__":
    latency()
    dataset()
    temperatures()
    print("figuras en", FIG)
