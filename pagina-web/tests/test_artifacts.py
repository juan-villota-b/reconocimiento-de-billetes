"""Artefact renderers: shape, format and metadata."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from app import artifacts
from app.config import Settings
from app.models import load_card

COLORS = tuple(item["color"] for item in load_card(Settings.from_env().card_path)["classes"])


def output(anchors: int = 8400) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.random((1, 10, anchors), dtype=np.float32)


def test_raw_strip_is_palette_png_with_expected_grid():
    strip = artifacts.raw_strip(output(), COLORS)
    data = strip.pop("bytes")
    assert data[:4] == b"\x89PNG"
    assert strip["columns"] == 1680
    assert strip["rows"] == 10
    assert strip["width"] == 3360
    assert strip["height"] == 140
    assert [item["anchor"] for item in strip["boundaries"]] == [6400, 8000, 8400]
    image = Image.open(io.BytesIO(data))
    assert image.size == (3360, 140)


def test_raw_strip_384_uses_3024_anchors():
    strip = artifacts.raw_strip(output(3024), COLORS)
    data = strip.pop("bytes")
    assert strip["columns"] == 604
    assert strip["anchors"] == 3024
    assert [item["anchor"] for item in strip["boundaries"]] == [2304, 2880, 3024]
    assert [item["label"] for item in strip["boundaries"]] == [
        "48×48 · stride 8",
        "24×24 · stride 16",
        "12×12 · stride 32",
    ]
    image = Image.open(io.BytesIO(data))
    assert image.size == (1208, 140)


def test_grids_have_three_panels():
    grids = artifacts.grids(output(), COLORS, [])
    data = grids.pop("bytes")
    assert data[:4] == b"\x89PNG"
    assert grids["panel"] == 252
    assert len(grids["scales"]) == 3
    assert grids["scales"][-1]["grid"] == 20


def test_grids_384_have_48_24_12():
    grids = artifacts.grids(output(3024), COLORS, [])
    data = grids.pop("bytes")
    assert data[:4] == b"\x89PNG"
    assert [item["grid"] for item in grids["scales"]] == [48, 24, 12]
    assert [item["offset"] for item in grids["scales"]] == [0, 2304, 2880]


def test_iou_matrix_marks_kept_cell():
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [40, 40, 50, 50]], dtype=np.float32
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    classes = np.array([1, 1, 5], dtype=np.int64)
    result = artifacts.iou_matrix(boxes, scores, COLORS, classes, [0, 2])
    data = result.pop("bytes")
    assert data[:4] == b"\x89PNG"
    assert result["size"] == 3
    assert 0 in result["kept"]


def test_iou_matrix_needs_two_boxes():
    result = artifacts.iou_matrix(
        np.zeros((1, 4), dtype=np.float32),
        np.ones(1, dtype=np.float32),
        COLORS,
        np.zeros(1, dtype=np.int64),
        [0],
    )
    assert result is None


def test_feature_grid_tiles_and_stats():
    feature = np.random.default_rng(3).random((16, 40, 40), dtype=np.float32)
    grid = artifacts.feature_grid(feature, channels=8, cell=48, jpeg=True)
    data = grid.pop("bytes")
    assert data[:2] == b"\xff\xd8"
    assert grid["channels"] == 8
    assert grid["rows"] == 2
    assert grid["width"] == 4 * 48 + 3 * 6
    assert len(grid["stats"]) == 8
    image = Image.open(io.BytesIO(data))
    assert image.size == (grid["width"], grid["height"])


def test_histogram_counts_all_anchors():
    hist = artifacts.histogram(np.full(8400, 0.25, dtype=np.float32), bins=24)
    assert sum(hist["counts"]) == 8400
    assert hist["bins"] == 24
    assert hist["max"] == 0.25


def test_tensor_grid_shape_and_origin():
    tensor = np.zeros((1, 3, 640, 640), dtype=np.float32)
    tensor[0, :, 10:22, 20:32] = 0.5
    grid = artifacts.tensor_grid(tensor, 20, 10, 12)
    assert grid["size"] == 12
    assert grid["origin"] == [20, 10]
    assert len(grid["values"]) == 12
    assert len(grid["values"][0]) == 12
    assert len(grid["values"][0][0]) == 3
    assert grid["values"][0][0][0] == 0.5


def test_annotated_image_is_jpeg():
    image = Image.new("RGB", (640, 480), (30, 40, 50))
    detections = [
        {
            "class_id": 1,
            "confidence": 0.9,
            "box_xyxy": [10, 10, 300, 300],
        }
    ]
    data, size = artifacts.annotated(image, detections, load_card(Settings.from_env().card_path)["classes"])
    assert data[:2] == b"\xff\xd8"
    assert size == (640, 480)
