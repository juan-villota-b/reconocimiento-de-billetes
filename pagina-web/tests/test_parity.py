"""The web pipeline must agree with scripts/predict_pi.py on a held-out image."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.config import Settings
from app.models import ModelRegistry, device_info
from app.pipeline import Pipeline

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent
IMAGE = WEB / "assets" / "samples" / "dos-billetes.jpg"
MODELS = {
    "fp32": ROOT / "models" / "baseline" / "billetes_yolov8n.onnx",
    "int8": ROOT / "results" / "quant" / "billetes_yolov8n_int8.onnx",
    "int8_384": WEB / "assets" / "models" / "billetes_yolov8n_int8_384.onnx",
}
SIZES = {"fp32": 640, "int8": 640, "int8_384": 384}


def reference(model_id: str) -> dict:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "predict_pi.py"),
            "--model",
            str(MODELS[model_id]),
            "--image",
            str(IMAGE),
            "--imgsz",
            str(SIZES[model_id]),
            "--conf",
            "0.25",
            "--iou",
            "0.45",
            "--threads",
            "4",
            "--runs",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize("model_id", ["fp32", "int8", "int8_384"])
def test_pipeline_matches_cli(model_id: str):
    settings = Settings.from_env()
    registry = ModelRegistry(
        settings.card_path,
        settings.models_dir,
        4,
        verify_hashes=settings.verify_hashes,
    )
    device = device_info("")
    pipeline = Pipeline(registry, settings.max_pixels, device)
    events = list(
        pipeline.stream(
            IMAGE.read_bytes(),
            model_id,
            4,
            0.25,
            0.45,
            lambda name, payload, content_type: f"/api/run/test/{name}",
        )
    )
    ours = next(event for event in events if event.get("id") == "result")["data"]["detections"]
    theirs = reference(model_id)["detections"]
    ours.sort(key=lambda item: (item["class_id"], -item["confidence"]))
    theirs.sort(key=lambda item: (item["class_id"], -item["confidence"]))
    assert len(ours) == len(theirs)
    for left, right in zip(ours, theirs):
        assert left["class_id"] == right["class_id"]
        assert left["confidence"] == pytest.approx(right["confidence"], abs=1e-3)
        for a, b in zip(left["box_xyxy"], right["box_xyxy"]):
            assert a == pytest.approx(b, abs=1.0)
