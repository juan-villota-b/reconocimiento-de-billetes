#!/usr/bin/env python3
"""Run the trained banknote ONNX model on a real image (Orange Pi / any CPU).

Preprocesses with letterbox, runs ONNX Runtime, decodes the YOLOv8 output
([1, 4+nc, 8400]), applies per-class NMS, draws the detections and prints a JSON
summary with counts and total value.

Example:
    ./venv/bin/python predict_pi.py --model billetes_yolov8n.onnx \
        --image foto.jpg --out pred.jpg --conf 0.25 --threads 8
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

NAMES = {0: "100000", 1: "5000", 2: "50000", 3: "10000", 4: "2000", 5: "20000"}
COLORS = {
    0: (0, 200, 0), 1: (200, 120, 0), 2: (160, 0, 220),
    3: (220, 140, 0), 4: (0, 90, 220), 5: (220, 60, 0),
}
SIZE = 640


def letterbox(im: Image.Image, size: int = SIZE):
    w, h = im.size
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (px, py))
    x = np.asarray(canvas, dtype=np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(x), s, px, py


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        rest_boxes = boxes[rest]
        area_r = ((rest_boxes[:, 2] - rest_boxes[:, 0])
                  * (rest_boxes[:, 3] - rest_boxes[:, 1]))
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=SIZE)
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    t0 = time.perf_counter()
    im = Image.open(args.image)
    im = im.convert("RGB")
    w, h = im.size
    x, scale, pad_x, pad_y = letterbox(im, args.imgsz)
    t_pre = time.perf_counter()

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    t_cold = time.perf_counter()
    out = sess.run(None, {name: x})[0]
    cold_ms = (time.perf_counter() - t_cold) * 1000

    # Warm inference (the benchmark protocol uses 20 warmups; one is enough here
    # to remove the first-run allocation/optimization cost).
    sess.run(None, {name: x})
    times = []
    for _ in range(max(1, args.runs)):
        t = time.perf_counter()
        out = sess.run(None, {name: x})[0]
        times.append((time.perf_counter() - t) * 1000)
    inf_ms = float(np.median(times))
    t_inf = time.perf_counter()

    preds = np.asarray(out)[0].T  # (8400, 4+nc)
    boxes_cxcywh = preds[:, :4]
    scores_all = preds[:, 4:]
    cls = scores_all.argmax(1)
    conf = scores_all.max(1)
    mask = conf >= args.conf

    boxes_xyxy = np.empty_like(boxes_cxcywh)
    boxes_xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
    boxes_xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
    boxes_xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
    boxes_xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
    boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - pad_x) / scale
    boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - pad_y) / scale
    boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(0, w)
    boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(0, h)

    detections = []
    for c in np.unique(cls[mask]):
        idx = np.nonzero(mask & (cls == c))[0]
        keep = nms(boxes_xyxy[idx], conf[idx], args.iou)
        for k in keep:
            i = int(idx[k])
            detections.append({
                "class_id": int(cls[i]),
                "class_name": NAMES[int(cls[i])],
                "confidence": round(float(conf[i]), 4),
                "box_xyxy": [round(float(v), 1) for v in boxes_xyxy[i]],
            })
    detections.sort(key=lambda d: -d["confidence"])

    counts: dict[str, int] = {}
    total = 0
    for d in detections:
        counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1
        total += int(d["class_name"])
    t_post = time.perf_counter()

    res = {
        "image": str(Path(args.image).name),
        "model": str(Path(args.model).name),
        "image_size": [w, h],
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "detections": detections,
        "counts": counts,
        "total_value_cop": total,
        "timings_ms": {
            "preprocess": round((t_pre - t0) * 1000, 2),
            "cold_first_inference": round(cold_ms, 2),
            "inference_median": round(inf_ms, 2),
            "inference_min": round(min(times), 2),
            "postprocess": round((t_post - t_inf) * 1000, 2),
            "total_estimated": round((t_pre - t0) * 1000 + inf_ms
                                     + (t_post - t_inf) * 1000, 2),
        },
    }

    if args.out:
        draw = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=22)
        except Exception:  # noqa: BLE001
            font = ImageFont.load_default()
        for d in detections:
            x1, y1, x2, y2 = d["box_xyxy"]
            color = COLORS.get(d["class_id"], (255, 255, 0))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f'{d["class_name"]} {d["confidence"]:.2f}'
            draw.text((x1 + 3, max(0, y1 - 24)), label, fill=color, font=font)
        im.save(args.out)

    txt = json.dumps(res, indent=2, ensure_ascii=False)
    print(txt)
    if args.json:
        Path(args.json).write_text(txt + "\n")


if __name__ == "__main__":
    main()
