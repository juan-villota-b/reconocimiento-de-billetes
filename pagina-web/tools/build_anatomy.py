#!/usr/bin/env python3
"""Build the static anatomy assets: filters, weight matrices, INT8 comparison,
activation examples and the probe ONNX.

Run from the project root after the models are frozen:

    pagina-web/.venv/bin/python pagina-web/tools/build_anatomy.py

Requires the dev-only `onnx` package. The runtime container never imports it.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper, shape_inference
from onnx.utils import extract_model
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "pagina-web"
sys.path.insert(0, str(WEB))

from app import artifacts  # noqa: E402
from app.pipeline import decode, letterbox  # noqa: E402

FP32 = WEB / "assets" / "models" / "billetes_yolov8n.onnx"
INT8 = WEB / "assets" / "models" / "billetes_yolov8n_int8.onnx"
PROBE = WEB / "assets" / "models" / "billetes_probe.onnx"
CARD = WEB / "assets" / "model_card.json"
SAMPLE = WEB / "assets" / "samples" / "dos-billetes.jpg"
OUT = WEB / "app" / "static" / "anatomia"
ACT = OUT / "activations"

PAPER = (240, 239, 235)
PANEL = (250, 249, 245)
INK = (21, 23, 27)
MUTED = (96, 101, 92)
RULE = (189, 182, 166)
ACCENT = (31, 69, 200)
PETROL = (20, 95, 121)
RUST = (168, 67, 42)
WHITE = (255, 255, 255)

STAGES = [
    {
        "id": "conv0",
        "label": "Primera convolución",
        "detail": "Conv 3×3, stride 2 · 16 canales · 320×320",
        "tensor": "/model.0/act/Mul_output_0",
    },
    {
        "id": "c2f2",
        "label": "Bloque C2f 2",
        "detail": "32 canales · 160×160",
        "tensor": "/model.2/cv2/act/Mul_output_0",
    },
    {
        "id": "c2f4",
        "label": "Bloque C2f 4",
        "detail": "64 canales · 80×80",
        "tensor": "/model.4/cv2/act/Mul_output_0",
    },
    {
        "id": "c2f6",
        "label": "Bloque C2f 6",
        "detail": "128 canales · 40×40",
        "tensor": "/model.6/cv2/act/Mul_output_0",
    },
]

LAYERS = [
    ("model.0", "Conv 3×3 · 3→16", "/model.0/act/Mul_output_0", "stride 2, SiLU"),
    ("model.1", "Conv 3×3 · 16→32", "/model.1/act/Mul_output_0", "stride 2, SiLU"),
    ("model.2", "C2f · 32→32", "/model.2/cv2/act/Mul_output_0", "dos CSP + concat"),
    ("model.3", "Conv 3×3 · 32→64", "/model.3/act/Mul_output_0", "stride 2, SiLU"),
    ("model.4", "C2f · 64→64", "/model.4/cv2/act/Mul_output_0", "dos CSP + concat"),
    ("model.6", "C2f · 128→128", "/model.6/cv2/act/Mul_output_0", "dos CSP + concat"),
    ("model.9", "SPPF · 128→256", "/model.9/cv2/act/Mul_output_0", "max-pool 5/9/13"),
    ("model.22", "Cabeza · 3 escalas", "output0", "6 clases + 4×16 DFL"),
]


def load(path: Path) -> onnx.ModelProto:
    return onnx.load(str(path))


def array(model: onnx.ModelProto, name: str) -> np.ndarray:
    for initializer in model.graph.initializer:
        if initializer.name == name:
            return numpy_helper.to_array(initializer)
    raise KeyError(name)


def save(image: Image.Image, name: str) -> None:
    image.save(OUT / name, optimize=False)


def lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def diverging(value: float, vmax: float) -> tuple[int, int, int]:
    t = float(value) / vmax if vmax else 0.0
    t = max(-1.0, min(1.0, t))
    if t < 0:
        return lerp(PANEL, ACCENT, -t)
    return lerp(PANEL, RUST, t)


def sequential(value: float, vmax: float) -> tuple[int, int, int]:
    return lerp(PANEL, RUST, float(value) / vmax if vmax else 0.0)


def filters_png(weights: np.ndarray, path: str) -> None:
    tile, gap, group_gap = 30, 3, 16
    label_h, row_gap, margin = 14, 10, 12
    group_w = tile * 3 + gap * 2
    width = margin * 2 + group_w * 4 + group_gap * 3
    height = margin * 2 + (label_h + tile) * 4 + row_gap * 3
    image = Image.new("RGB", (width, height), PANEL)
    draw = ImageDraw.Draw(image)
    vmax = float(np.abs(weights).max()) or 1.0
    small = artifacts.font(9)
    for index in range(weights.shape[0]):
        row, col = divmod(index, 4)
        x0 = margin + col * (group_w + group_gap)
        y0 = margin + row * (label_h + tile + row_gap)
        draw.text((x0, y0 - 1), f"f{index:02d}", font=small, fill=MUTED)
        for channel in range(3):
            tx = x0 + channel * (tile + gap)
            ty = y0 + label_h
            for ky in range(3):
                for kx in range(3):
                    color = diverging(float(weights[index, channel, ky, kx]), vmax)
                    x = tx + kx * (tile // 3)
                    y = ty + ky * (tile // 3)
                    draw.rectangle([x, y, x + tile // 3 - 1, y + tile // 3 - 1], fill=color)
            draw.rectangle([tx, ty, tx + tile - 1, ty + tile - 1], outline=RULE)
    save(image, path)


def matrix_png(
    matrix: np.ndarray,
    path: str,
    row_labels: list[str],
    vmax: float,
    *,
    sequential_map: bool = False,
    group_labels: tuple[str, ...] | None = None,
    col_ticks: bool = False,
) -> None:
    rows, cols = matrix.shape
    cell = 18 if cols <= 40 else 9
    left = 38 if cols <= 40 else 58
    top = 20 if not col_ticks else 16
    right, bottom = 10, 38
    width = left + cols * cell + right
    height = top + rows * cell + bottom
    image = Image.new("RGB", (width, height), PANEL)
    draw = ImageDraw.Draw(image)
    color = sequential if sequential_map else diverging
    for r in range(rows):
        for c in range(cols):
            x = left + c * cell
            y = top + r * cell
            draw.rectangle(
                [x, y, x + cell - 1, y + cell - 1],
                fill=color(float(matrix[r, c]), vmax),
            )
    labels = artifacts.font(8)
    for r, label in enumerate(row_labels):
        draw.text((3, top + r * cell + 4), label, font=labels, fill=MUTED)
    if group_labels and cols <= 40:
        groups = cols // 9
        for index in range(groups):
            x = left + (index * 9 + 4.5) * cell
            draw.text((x, 3), group_labels[index], font=labels, fill=INK)
            if index:
                draw.line(
                    [left + index * 9 * cell, top, left + index * 9 * cell, top + rows * cell],
                    fill=RULE,
                )
    if col_ticks:
        for c in range(0, cols, 10):
            x = left + c * cell
            draw.text((x, top + rows * cell + 3), str(c), font=labels, fill=MUTED)
    draw.rectangle([left, top, left + cols * cell - 1, top + rows * cell - 1], outline=RULE)
    # Legend: a small gradient bar under the matrix.
    legend_y = height - 13
    bar_w = 130
    for i in range(bar_w):
        t = i / (bar_w - 1)
        value = (t * 2 - 1) * vmax
        draw.rectangle(
            [left + i, legend_y, left + i + 1, legend_y + 6],
            fill=color(value, vmax),
        )
    if sequential_map:
        draw.text((left, legend_y + 8), "0", font=labels, fill=MUTED)
        draw.text((left + bar_w - 10, legend_y + 8), f"{vmax:.2e}", font=labels, fill=MUTED)
    else:
        draw.text((left, legend_y + 8), "−", font=labels, fill=MUTED)
        draw.text((left + bar_w // 2 - 3, legend_y + 8), "0", font=labels, fill=MUTED)
        draw.text((left + bar_w - 8, legend_y + 8), "+", font=labels, fill=MUTED)
    save(image, path)


def hist_png(
    fp32: np.ndarray, int8: np.ndarray, error: np.ndarray, path: str
) -> dict:
    low = float(min(fp32.min(), int8.min()))
    high = float(max(fp32.max(), int8.max()))
    if high <= low:
        high = low + 1e-9
    bins = 32
    edges = np.linspace(low, high, bins + 1)
    counts_fp, _ = np.histogram(fp32, bins=edges)
    counts_q, _ = np.histogram(int8, bins=edges)
    width, height = 760, 230
    image = Image.new("RGB", (width, height), PANEL)
    draw = ImageDraw.Draw(image)
    labels = artifacts.font(9)
    small = artifacts.font(8)

    def panel(x0: int, title: str, counts: np.ndarray, color: tuple[int, int, int]) -> None:
        top, bottom = 30, height - 34
        area = bottom - top
        max_count = max(1, int(counts.max()))
        draw.text((x0, 8), title, font=labels, fill=INK)
        draw.line([x0, top, x0, bottom], fill=RULE)
        draw.line([x0, bottom, x0 + 320, bottom], fill=RULE)
        bar = 320 / bins
        for index, count in enumerate(counts):
            h = int((count / max_count) * (area - 4))
            y0 = int(bottom - max(1, h))
            draw.rectangle(
                [
                    int(x0 + index * bar),
                    y0,
                    int(x0 + (index + 1) * bar) - 1,
                    int(bottom - 1),
                ],
                fill=color,
            )
        draw.text((x0, bottom + 4), f"{low:.2e}", font=small, fill=MUTED)
        draw.text((x0 + 250, bottom + 4), f"{high:.2e}", font=small, fill=MUTED)
        draw.text((x0 + 300, top), str(max_count), font=small, fill=MUTED)

    panel(34, "FP32 · 432 pesos", counts_fp, ACCENT)
    panel(404, "INT8 decuantizado", counts_q, PETROL)
    # Error strip at the bottom is a separate image; annotate range here.
    draw.text((34, height - 16), "mismo rango de pesos para comparar", font=small, fill=MUTED)
    save(image, path)
    return {
        "bins": bins,
        "min": low,
        "max": high,
        "counts_fp32": counts_fp.astype(int).tolist(),
        "counts_int8": counts_q.astype(int).tolist(),
    }


def error_hist_png(error: np.ndarray, path: str) -> None:
    width, height = 360, 160
    image = Image.new("RGB", (width, height), PANEL)
    draw = ImageDraw.Draw(image)
    labels = artifacts.font(9)
    small = artifacts.font(8)
    high = float(error.max()) or 1e-9
    counts, _ = np.histogram(error, bins=30, range=(0, high))
    top, bottom = 26, height - 26
    area = bottom - top
    max_count = max(1, int(counts.max()))
    draw.text((10, 6), "|FP32 − INT8|", font=labels, fill=INK)
    draw.line([10, top, 10, bottom], fill=RULE)
    draw.line([10, bottom, width - 10, bottom], fill=RULE)
    bar = (width - 20) / 30
    for index, count in enumerate(counts):
        h = int((count / max_count) * (area - 4))
        y0 = int(bottom - max(1, h))
        draw.rectangle(
            [
                int(10 + index * bar),
                y0,
                int(10 + (index + 1) * bar) - 1,
                int(bottom - 1),
            ],
            fill=RUST,
        )
    draw.text((10, bottom + 4), "0", font=small, fill=MUTED)
    draw.text((width - 50, bottom + 4), f"{high:.2e}", font=small, fill=MUTED)
    save(image, path)


def scales_png(scales: np.ndarray, path: str) -> None:
    width, height = 520, 190
    image = Image.new("RGB", (width, height), PANEL)
    draw = ImageDraw.Draw(image)
    labels = artifacts.font(9)
    small = artifacts.font(8)
    top, bottom = 26, height - 30
    area = bottom - top
    high = float(scales.max()) or 1e-12
    draw.text((10, 6), "escala por canal · INT8", font=labels, fill=INK)
    draw.line([10, top, 10, bottom], fill=RULE)
    draw.line([10, bottom, width - 10, bottom], fill=RULE)
    bar = (width - 24) / len(scales)
    for index, scale in enumerate(scales):
        h = int((scale / high) * (area - 4))
        x = 12 + index * bar
        y0 = int(bottom - max(1, h))
        draw.rectangle([int(x), y0, int(x + bar - 3), int(bottom - 1)], fill=PETROL)
        draw.text((x, bottom + 4), f"{index:02d}", font=small, fill=MUTED)
        draw.text((x, bottom - h - 10), f"{scale:.1e}", font=small, fill=MUTED)
    save(image, path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ACT.mkdir(parents=True, exist_ok=True)
    card = json.loads(CARD.read_text())
    classes = card["classes"]
    labels = [item["label"] for item in classes]

    fp32 = load(FP32)
    int8 = load(INT8)

    weights = array(fp32, "model.0.conv.weight").astype(np.float32)
    bias = array(fp32, "model.0.conv.bias").astype(np.float32)
    quantized = array(int8, "model.0.conv.weight_quantized").astype(np.float32)
    scales = array(int8, "model.0.conv.weight_scale").astype(np.float32)
    zeros = array(int8, "model.0.conv.weight_zero_point").astype(np.float32)
    dequantized = (quantized - zeros.reshape(-1, 1, 1, 1)) * scales.reshape(-1, 1, 1, 1)
    error = np.abs(weights - dequantized)
    vmax = float(np.abs(weights).max()) or 1.0
    error_max = float(error.max()) or 1.0

    filters_png(weights, "filters.png")
    matrix_png(
        weights.reshape(16, 27),
        "weights-fp32.png",
        [f"f{i:02d}" for i in range(16)],
        vmax,
        group_labels=("R", "G", "B"),
    )
    matrix_png(
        dequantized.reshape(16, 27),
        "weights-int8.png",
        [f"f{i:02d}" for i in range(16)],
        vmax,
        group_labels=("R", "G", "B"),
    )
    matrix_png(
        error.reshape(16, 27),
        "weights-error.png",
        [f"f{i:02d}" for i in range(16)],
        error_max,
        sequential_map=True,
        group_labels=("R", "G", "B"),
    )
    hist_meta = hist_png(weights.ravel(), dequantized.ravel(), error.ravel(), "hist-weights.png")
    error_hist_png(error.ravel(), "hist-error.png")
    scales_png(scales, "scales.png")

    class_w = array(fp32, "model.22.cv3.0.2.weight").astype(np.float32).reshape(6, 80)
    matrix_png(
        class_w,
        "class-head.png",
        labels,
        float(np.abs(class_w).max()) or 1.0,
        col_ticks=True,
    )

    # Probe: first four stage outputs, extracted from the frozen FP32 graph.
    probe_outputs = [stage["tensor"] for stage in STAGES]
    extract_model(str(FP32), str(PROBE), ["images"], probe_outputs)
    sample = decode(SAMPLE.read_bytes(), 16_000_000)
    boxed = letterbox(sample.image)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(PROBE), options, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {"images": boxed.tensor})

    probe_stages = []
    for stage, output in zip(STAGES, outputs):
        grid = artifacts.feature_grid(output, channels=8, cell=96)
        data = grid.pop("bytes")
        name = f"activations/{stage['id']}.png"
        (OUT / name).write_bytes(data)
        probe_stages.append(
            {
                **stage,
                "shape": list(output.shape),
                "channels": int(output.shape[1]),
                "shown": grid["channels"],
                "image": name,
                "stats": grid["stats"],
            }
        )

    inferred = shape_inference.infer_shapes(fp32)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in list(inferred.graph.value_info) + list(inferred.graph.output)
    }
    params_by_block: dict[str, int] = {}
    for initializer in fp32.graph.initializer:
        if initializer.data_type != onnx.TensorProto.FLOAT:
            continue
        block = initializer.name.split(".")[0] + "." + initializer.name.split(".")[1]
        count = int(np.prod(initializer.dims)) if initializer.dims else 1
        params_by_block[block] = params_by_block.get(block, 0) + count

    layers = []
    for block, kind, tensor, note in LAYERS:
        layers.append(
            {
                "block": block,
                "kind": kind,
                "shape": shapes.get(tensor, []),
                "params": params_by_block.get(block, 0),
                "note": note,
            }
        )

    anatomy = {
        "generated": date.today().isoformat(),
        "first_conv": {
            "name": "model.0.conv",
            "shape": list(weights.shape),
            "weights": int(weights.size),
            "bias": int(bias.size),
            "vmax": vmax,
            "stats_fp32": {
                "min": round(float(weights.min()), 6),
                "max": round(float(weights.max()), 6),
                "mean": round(float(weights.mean()), 6),
                "std": round(float(weights.std()), 6),
            },
            "stats_int8": {
                "min": round(float(dequantized.min()), 6),
                "max": round(float(dequantized.max()), 6),
                "mean": round(float(dequantized.mean()), 6),
                "std": round(float(dequantized.std()), 6),
            },
            "images": {
                "filters": "filters.png",
                "fp32": "weights-fp32.png",
                "int8": "weights-int8.png",
                "error": "weights-error.png",
                "hist": "hist-weights.png",
                "hist_error": "hist-error.png",
                "scales": "scales.png",
            },
        },
        "quant": {
            "scales": [round(float(v), 10) for v in scales],
            "zero_points": [int(v) for v in zeros],
            "max_abs_error": round(float(error.max()), 8),
            "mean_abs_error": round(float(error.mean()), 8),
            "relative_error": round(float(error.mean() / max(1e-12, np.abs(weights).mean())), 6),
            "hist": hist_meta,
        },
        "class_head": {
            "name": "model.22.cv3.0.2",
            "shape": [6, 80, 1, 1],
            "params": int(class_w.size) + 6,
            "vmax": float(np.abs(class_w).max()) or 1.0,
            "image": "class-head.png",
            "classes": classes,
        },
        "probe": {
            "file": "billetes_probe.onnx",
            "size_bytes": PROBE.stat().st_size,
            "input": "images",
            "outputs": probe_outputs,
            "stages": probe_stages,
        },
        "sample": {
            "id": "dos-billetes",
            "caption": "Dos denominaciones en la misma escena",
            "image": "api/samples/dos-billetes.jpg",
        },
        "layers": layers,
        "model": {
            "parameters": 3_139_218,
            "fp32_bytes": card["models"]["fp32"]["size_bytes"],
            "int8_bytes": card["models"]["int8"]["size_bytes"],
            "gflops": card["models"]["fp32"]["gflops"],
        },
    }
    (OUT / "anatomia.json").write_text(
        json.dumps(anatomy, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"wrote {OUT.relative_to(ROOT)} and {PROBE.relative_to(ROOT)}")
    print("first conv", weights.shape, "vmax", vmax, "error max", error.max())
    print("probe", PROBE.stat().st_size, "bytes", [stage["shape"] for stage in probe_stages])


if __name__ == "__main__":
    main()
