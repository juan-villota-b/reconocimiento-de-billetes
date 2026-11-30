#!/usr/bin/env python3
"""Render key text outputs as PNG evidence (terminal-style)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def render(title: str, lines: list[str], path: Path, width: int = 1180):
    font = ImageFont.truetype(FONT, 15)
    bold = ImageFont.truetype(BOLD, 17)
    line_h = 21
    pad = 22
    text_lines = []
    for line in lines:
        while len(line) > 108:
            text_lines.append(line[:108])
            line = "    " + line[108:]
        text_lines.append(line)
    h = pad * 2 + 42 + line_h * len(text_lines)
    img = Image.new("RGB", (width, h), (30, 30, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 38], fill=(45, 45, 45))
    d.text((pad, 10), title, font=bold, fill=(78, 201, 176))
    y = 38 + pad
    for line in text_lines:
        color = (212, 212, 212)
        if line.startswith("+"):
            color = (86, 156, 214)
        elif line.startswith("---") or line.startswith("==="):
            color = (206, 145, 120)
        d.text((pad, y), line, font=font, fill=color)
        y += line_h
    img.save(path)
    print("saved", path)


def tree():
    skip = {".venv", "repos", "__pycache__", ".git"}
    lines = ["Proyecto Optimizacion/"]
    for p in sorted(ROOT.iterdir(), key=lambda x: (x.is_file(), x.name)):
        if p.name in skip:
            continue
        if p.is_dir():
            lines.append(f"├── {p.name}/")
            if p.name not in {"dataset", "runs", "results", "evidence", "docs", "models", "scripts"}:
                continue
            for q in sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name))[:9]:
                if q.name in skip:
                    continue
                n = len(list(q.iterdir())) if q.is_dir() else 0
                suffix = f"/  ({n} items)" if q.is_dir() else f"  ({q.stat().st_size/1e6:.1f} MB)"
                lines.append(f"│   ├── {q.name}{suffix}")
        else:
            lines.append(f"├── {p.name}  ({p.stat().st_size/1e6:.1f} MB)")
    lines += ["", "Nota: .venv/ (1.9 GB) y repos/Torch-Pruning/ se omiten.",
              "Dataset derivado: 14.269 imágenes, 608 MB."]
    render("Estructura del proyecto", lines, OUT / "estructura_proyecto.png")


def bench():
    rows = list(csv.DictReader((ROOT / "results" / "pi_bench" / "all_runs.csv").open()))
    keep = [r for r in rows if r["file"].startswith(("results/pi_bench/clean_", "results/pi_bench/int8_"))]
    lines = ["Modelo                         Hilos  CPUs   Mediana   p95     RSS     Temp",
             "-----------------------------------------------------------------------------"]
    for r in sorted(keep, key=lambda x: (x["model"], int(x["threads"]))):
        lines.append(f"{r['model']:<30} {r['threads']:>4}  {r['cpus']:<5} {r['median_ms']:>7}  {r['p95_ms']:>6}  {r['rss_mb']:>6}  {r['temp_max_c']:>5}")
    lines += ["", "Protocolo: 640x640, batch 1, ORT 1.32.0, 20 warmup + 100 runs.",
              "Contenedores detenidos; temperatura inicial ~50 C.",
              "Fuente: results/pi_bench/all_runs.csv"]
    render("Benchmark en Orange Pi 4A (YOLOv8n COCO)", lines, OUT / "benchmark_table.png")


def verify():
    d = json.load((ROOT / "results" / "dataset_audit" / "derived_verification.json").open())
    lines = [f"dataset: {d['dataset']}",
             f"ok: {d['ok']}   errors: {d['n_errors']}   cross_split_md5: {d['cross_split_md5']}   cross_split_groups: {d['cross_split_groups']}",
             "",
             "split     images   labels   instances   groups",
             "-----------------------------------------------"]
    for s, v in d["splits"].items():
        lines.append(f"{s:<8} {v['images']:>7} {v['labels']:>8} {v['instances']:>10} {v['groups']:>8}")
    lines += ["", "Todas las imágenes 640x640; 0 labels sin imagen; 0 imágenes sin label.",
              "Fuente: scripts/verify_dataset.py"]
    render("Verificación del dataset derivado", lines, OUT / "verificacion_dataset.png")


if __name__ == "__main__":
    tree()
    bench()
    verify()
