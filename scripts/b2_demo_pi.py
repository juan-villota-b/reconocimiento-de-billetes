#!/usr/bin/env python3
"""Real-time banknote demo on the Orange Pi: camera or video -> boxes -> MP4.

Uses the same letterbox/decode/NMS as predict_pi.py. Saves an annotated video
and a JSON with end-to-end latency, FPS and peak RSS.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from predict_pi import COLORS, NAMES, letterbox, nms


def vm_hwm_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def decode(out, conf_thr, iou_thr, w, h, scale, pad_x, pad_y):
    preds = np.asarray(out)[0].T
    boxes_cxcywh = preds[:, :4]
    scores_all = preds[:, 4:]
    cls = scores_all.argmax(1)
    conf = scores_all.max(1)
    mask = conf >= conf_thr
    boxes = np.empty_like(boxes_cxcywh)
    boxes[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
    boxes[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
    boxes[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
    boxes[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    dets = []
    for c in np.unique(cls[mask]):
        idx = np.nonzero(mask & (cls == c))[0]
        keep = nms(boxes[idx], conf[idx], iou_thr)
        for k in keep:
            i = int(idx[k])
            dets.append({
                "class_id": int(cls[i]),
                "class_name": NAMES[int(cls[i])],
                "confidence": float(conf[i]),
                "box": [float(v) for v in boxes[i]],
            })
    dets.sort(key=lambda d: -d["confidence"])
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", default="0", help="Camera index (0) or video path")
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--out-fps", type=float, default=10.0)
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--save-every", type=int, default=20)
    args = ap.parse_args()

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {args.source!r}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, args.out_fps),
        (w, h),
    )
    if not writer.isOpened():
        raise SystemExit("cannot open VideoWriter")

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    pre_ms, inf_ms, post_ms, e2e_ms = [], [], [], []
    total_dets = 0
    frames = 0
    t_start = time.perf_counter()

    for idx in range(args.frames):
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        pil = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        from PIL import Image

        x, scale, pad_x, pad_y = letterbox(Image.fromarray(pil), args.imgsz)
        t1 = time.perf_counter()
        out = sess.run(None, {name: x})[0]
        t2 = time.perf_counter()
        dets = decode(out, args.conf, args.iou, w, h, scale, pad_x, pad_y)
        t3 = time.perf_counter()

        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d["box"]]
            color = COLORS.get(d["class_id"], (255, 255, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            label = f'{d["class_name"]} {d["confidence"]:.2f}'
            cv2.putText(frame, label, (x1 + 3, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        total = sum(int(d["class_name"]) for d in dets)
        cv2.putText(frame, f"FPS {1000.0 / max(1e-6, (t3 - t0) * 1000):.1f}  "
                           f"inf {(t2 - t1) * 1000:.0f} ms  "
                           f"bills {len(dets)}  COP {total}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        writer.write(frame)

        pre_ms.append((t1 - t0) * 1000)
        inf_ms.append((t2 - t1) * 1000)
        post_ms.append((t3 - t2) * 1000)
        e2e_ms.append((t3 - t0) * 1000)
        total_dets += len(dets)
        frames += 1

        if save_dir and (idx % max(1, args.save_every) == 0):
            cv2.imwrite(str(save_dir / f"frame_{idx:04d}.jpg"), frame)

    cap.release()
    writer.release()
    wall = time.perf_counter() - t_start
    res = {
        "model": Path(args.model).name,
        "source": args.source,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "frames": frames,
        "wall_s": round(wall, 2),
        "end_to_end_fps": round(frames / wall, 2) if wall > 0 else 0,
        "preprocess_median_ms": round(statistics.median(pre_ms), 2) if pre_ms else 0,
        "inference_median_ms": round(statistics.median(inf_ms), 2) if inf_ms else 0,
        "postprocess_median_ms": round(statistics.median(post_ms), 2) if post_ms else 0,
        "end_to_end_median_ms": round(statistics.median(e2e_ms), 2) if e2e_ms else 0,
        "detections_total": total_dets,
        "rss_peak_mb": vm_hwm_mb(),
        "video": str(out_path),
    }
    (out_path.parent / "demo_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
