#!/usr/bin/env python3
"""Run the pipeline once from the command line.

Useful to validate parity and to dump every artefact without starting the web
server:

    pagina-web/.venv/bin/python pagina-web/tools/run_pipeline.py \
        --image pagina-web/assets/samples/foto-real.jpg --model int8 \
        --out /tmp/opencode/run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.models import ModelRegistry, device_info, resolve_threads  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="fp32", choices=["fp32", "int8"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default="")
    parser.add_argument("--json", default="")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    settings = Settings.from_env()
    registry = ModelRegistry(
        settings.card_path,
        settings.models_dir,
        settings.threads,
        verify_hashes=settings.verify_hashes,
        anatomy_path=settings.root / "app" / "static" / "anatomia" / "anatomia.json",
    )
    device = device_info(settings.device_label)
    pipeline = Pipeline(registry, settings.max_pixels, device)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    def sink(name: str, data: bytes, content_type: str) -> str:
        if out_dir:
            (out_dir / name).write_bytes(data)
        return f"/api/run/demo/{name}"

    threads = resolve_threads(args.threads, device["cpu_limit"])
    events = []
    for event in pipeline.stream(
        Path(args.image).read_bytes(),
        args.model,
        threads,
        args.conf,
        args.iou,
        sink,
    ):
        events.append(event)
        if args.quiet:
            continue
        if event["event"] == "stage":
            summary = {
                "stage": event["id"],
                "ms": event["ms"],
                "render_ms": event["render_ms"],
            }
            print(json.dumps(summary, ensure_ascii=False))
        elif event["event"] == "done":
            print(json.dumps(event["data"], indent=2, ensure_ascii=False))

    if args.json:
        Path(args.json).write_text(json.dumps(events, indent=2, ensure_ascii=False) + "\n")
    result = next(e for e in events if e["event"] == "stage" and e["id"] == "result")
    print(
        "detections:",
        len(result["data"]["detections"]),
        "total_cop:",
        result["data"]["total_cop"],
    )
    for det in result["data"]["detections"]:
        print(
            f'  {det["class_label"]:>8}  {det["confidence"]:.3f}  '
            f'{det["box_xyxy"]}  anchor={det["anchor"]}'
        )


if __name__ == "__main__":
    main()
