#!/usr/bin/env python3
"""Compare the web pipeline against scripts/predict_pi.py on held-out images.

The CLI is the reference: same letterbox, same clip-before-NMS order, same
per-class greedy loop. Classes must match exactly, boxes within 1 px and
confidences within 1e-3. Exits non-zero on the first diverging image.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "pagina-web"
sys.path.insert(0, str(WEB))

from app.config import Settings  # noqa: E402
from app.models import ModelRegistry, device_info, resolve_threads  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402

MODELS = {
    "fp32": ROOT / "models" / "baseline" / "billetes_yolov8n.onnx",
    "int8": ROOT / "results" / "quant" / "billetes_yolov8n_int8.onnx",
    "int8_384": ROOT / "pagina-web" / "assets" / "models" / "billetes_yolov8n_int8_384.onnx",
}
SIZES = {"fp32": 640, "int8": 640, "int8_384": 384}


def reference(
    image: Path, model: Path, size: int, conf: float, iou: float, threads: int
) -> dict:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "predict_pi.py"),
        "--model",
        str(model),
        "--image",
        str(image),
        "--imgsz",
        str(size),
        "--conf",
        str(conf),
        "--iou",
        str(iou),
        "--threads",
        str(threads),
        "--runs",
        "1",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def pick_images(limit: int) -> list[Path]:
    test = ROOT / "dataset" / "billetes_det_v1" / "images" / "test"
    labels = ROOT / "dataset" / "billetes_det_v1" / "labels" / "test"
    by_class: dict[int, list[Path]] = {i: [] for i in range(6)}
    multi: list[Path] = []
    for image in sorted(test.glob("*.jpg")):
        label = labels / f"{image.stem}.txt"
        if not label.exists():
            continue
        classes = [int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
        if len(classes) == 1 and classes[0] in by_class and len(by_class[classes[0]]) < 3:
            by_class[classes[0]].append(image)
        elif len(classes) == 2 and len(multi) < 2:
            multi.append(image)
    chosen = [image for images in by_class.values() for image in images[:3]][: limit - len(multi)]
    return chosen + multi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="fp32", choices=list(MODELS))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    settings = Settings.from_env()
    registry = ModelRegistry(
        settings.card_path,
        settings.models_dir,
        settings.threads,
        verify_hashes=settings.verify_hashes,
    )
    device = device_info(settings.device_label)
    pipeline = Pipeline(registry, settings.max_pixels, device)
    threads = resolve_threads(args.threads, device["cpu_limit"])
    images = pick_images(args.limit)

    def sink(name: str, data: bytes, content_type: str) -> str:
        return f"/api/run/parity/{name}"

    failures = 0
    for index, image in enumerate(images, 1):
        events = list(
            pipeline.stream(
                image.read_bytes(),
                args.model,
                threads,
                args.conf,
                args.iou,
                sink,
            )
        )
        ours = next(e for e in events if e["event"] == "stage" and e["id"] == "result")[
            "data"
        ]["detections"]
        theirs = reference(
            image,
            MODELS[args.model],
            SIZES[args.model],
            args.conf,
            args.iou,
            threads,
        )[
            "detections"
        ]
        ours_sorted = sorted(ours, key=lambda d: (d["class_id"], -d["confidence"]))
        theirs_sorted = sorted(theirs, key=lambda d: (d["class_id"], -d["confidence"]))
        ok = len(ours_sorted) == len(theirs_sorted)
        detail = ""
        if ok:
            for a, b in zip(ours_sorted, theirs_sorted):
                if a["class_id"] != b["class_id"]:
                    ok = False
                    detail = f'class {a["class_id"]} != {b["class_id"]}'
                    break
                if abs(a["confidence"] - b["confidence"]) > 1e-3:
                    ok = False
                    detail = f'conf {a["confidence"]} != {b["confidence"]}'
                    break
                if any(
                    abs(float(x) - float(y)) > 1.0
                    for x, y in zip(a["box_xyxy"], b["box_xyxy"])
                ):
                    ok = False
                    detail = f'box {a["box_xyxy"]} != {b["box_xyxy"]}'
                    break
        else:
            detail = f"count {len(ours_sorted)} != {len(theirs_sorted)}"
        status = "ok" if ok else "FAIL"
        print(f"[{index:02d}/{len(images)}] {status} {image.name} {detail}")
        failures += 0 if ok else 1
        if not ok:
            print("  ours:  ", json.dumps(ours_sorted, ensure_ascii=False))
            print("  theirs:", json.dumps(theirs_sorted, ensure_ascii=False))
    print(f"\n{len(images) - failures}/{len(images)} images match ({args.model})")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
