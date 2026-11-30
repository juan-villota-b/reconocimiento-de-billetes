"""Letterbox, decode limits, NMS and anchor math."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.artifacts import anchor_of
from app.pipeline import PipelineError, decode, letterbox, nms


def test_letterbox_wide_adds_vertical_padding():
    image = Image.new("RGB", (1600, 1200), (10, 20, 30))
    boxed = letterbox(image)
    assert boxed.scale == 0.4
    assert (boxed.resized_w, boxed.resized_h) == (640, 480)
    assert (boxed.pad_x, boxed.pad_y) == (0, 80)
    assert boxed.tensor.shape == (1, 3, 640, 640)
    assert boxed.tensor.dtype == np.float32
    assert boxed.tensor.flags["C_CONTIGUOUS"]
    assert boxed.tensor[0, 0, 0, 0] == pytest.approx(114 / 255, abs=1e-6)
    assert boxed.tensor[0, 0, 100, 100] == pytest.approx(10 / 255, abs=1e-6)
    assert boxed.tensor[0, 1, 100, 100] == pytest.approx(20 / 255, abs=1e-6)


def test_letterbox_tall_adds_horizontal_padding():
    image = Image.new("RGB", (100, 3000), (200, 100, 50))
    boxed = letterbox(image)
    assert (boxed.resized_w, boxed.resized_h) == (21, 640)
    assert (boxed.pad_x, boxed.pad_y) == (309, 0)
    assert boxed.tensor[0, 0, 320, 0] == pytest.approx(114 / 255, abs=1e-6)
    assert boxed.tensor[0, 0, 320, 320] == pytest.approx(200 / 255, abs=1e-6)
    assert boxed.tensor[0, 0, 320, 400] == pytest.approx(114 / 255, abs=1e-6)


def test_letterbox_square_is_identity():
    boxed = letterbox(Image.new("RGB", (640, 640), (1, 2, 3)))
    assert boxed.scale == 1.0
    assert (boxed.pad_x, boxed.pad_y) == (0, 0)


def test_letterbox_384_scales_and_pads():
    boxed = letterbox(Image.new("RGB", (1600, 1200), (10, 20, 30)), size=384)
    assert boxed.scale == 0.24
    assert (boxed.resized_w, boxed.resized_h) == (384, 288)
    assert (boxed.pad_x, boxed.pad_y) == (0, 48)
    assert boxed.tensor.shape == (1, 3, 384, 384)
    assert boxed.tensor[0, 0, 0, 0] == pytest.approx(114 / 255, abs=1e-6)
    assert boxed.tensor[0, 0, 100, 100] == pytest.approx(10 / 255, abs=1e-6)
    assert boxed.tensor[0, 1, 100, 100] == pytest.approx(20 / 255, abs=1e-6)
    assert boxed.tensor.flags["C_CONTIGUOUS"]
    canvas = boxed.canvas
    assert canvas.size == (384, 384)
    assert canvas.getpixel((10, 10)) == (114, 114, 114)
    assert canvas.getpixel((100, 100)) == (10, 20, 30)


def test_decode_rejects_tiny_and_bad_images():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buffer, "PNG")
    with pytest.raises(PipelineError) as error:
        decode(buffer.getvalue(), 16_000_000)
    assert error.value.status == 422
    with pytest.raises(PipelineError) as error:
        decode(b"not an image", 16_000_000)
    assert error.value.status == 415


def test_decode_rejects_pixel_bomb():
    buffer = io.BytesIO()
    Image.new("RGB", (100, 100), "white").save(buffer, "PNG")
    with pytest.raises(PipelineError) as error:
        decode(buffer.getvalue(), 1000)
    assert error.value.status == 413


def test_decode_applies_exif_orientation():
    image = Image.new("RGB", (100, 200), (20, 40, 60))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    prepared = decode(buffer.getvalue(), 16_000_000)
    assert prepared.image.size == (200, 100)
    assert prepared.meta["exif_orientation"] == 6
    assert prepared.meta["size"] == [200, 100]


def test_nms_suppresses_overlap_and_keeps_far_box():
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [40, 40, 50, 50]], dtype=np.float32
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, 0.45)
    assert keep == [0, 2]


def test_nms_keeps_everything_below_threshold():
    boxes = np.array([[0, 0, 10, 10], [30, 30, 40, 40]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    assert nms(boxes, scores, 0.45) == [0, 1]


def test_anchor_mapping_three_scales():
    assert anchor_of(0) == (80, 8, 0, 0, 4, 4)
    assert anchor_of(6399) == (80, 8, 79, 79, 636, 636)
    assert anchor_of(6400) == (40, 16, 0, 0, 8, 8)
    assert anchor_of(7999) == (40, 16, 39, 39, 632, 632)
    assert anchor_of(8000) == (20, 32, 0, 0, 16, 16)
    assert anchor_of(8399) == (20, 32, 19, 19, 624, 624)


def test_anchor_mapping_384():
    assert anchor_of(0, 3024) == (48, 8, 0, 0, 4, 4)
    assert anchor_of(2303, 3024) == (48, 8, 47, 47, 380, 380)
    assert anchor_of(2304, 3024) == (24, 16, 0, 0, 8, 8)
    assert anchor_of(2879, 3024) == (24, 16, 23, 23, 376, 376)
    assert anchor_of(2880, 3024) == (12, 32, 0, 0, 16, 16)
    assert anchor_of(3023, 3024) == (12, 32, 11, 11, 368, 368)
