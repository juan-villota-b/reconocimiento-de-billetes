"""Model registry, frozen hashes and class mapping."""
from __future__ import annotations

import hashlib
from pathlib import Path

from app.config import Settings
from app.models import build_specs, load_card

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_card_matches_frozen_files():
    settings = Settings.from_env()
    card = load_card(settings.card_path)
    specs = build_specs(card, settings.models_dir)
    assert set(specs) == {"fp32", "int8", "int8_384"}
    for spec in specs.values():
        assert spec.path.stat().st_size == spec.size_bytes
        assert sha256(spec.path) == spec.sha256
        assert spec.input_shape[:2] == (1, 3)
        assert spec.input_shape[2] == spec.input_shape[3]
        assert spec.output_shape[:2] == (1, 10)
        assert spec.size == spec.input_shape[2]
        assert spec.anchors == spec.output_shape[2]
    assert specs["fp32"].input_shape == (1, 3, 640, 640)
    assert specs["fp32"].output_shape == (1, 10, 8400)
    assert specs["int8_384"].input_shape == (1, 3, 384, 384)
    assert specs["int8_384"].output_shape == (1, 10, 3024)
    assert specs["fp32"].preload is True
    assert specs["int8_384"].preload is True
    assert specs["int8"].preload is False


def test_six_classes_in_expected_order():
    settings = Settings.from_env()
    card = load_card(settings.card_path)
    names = [item["name"] for item in card["classes"]]
    assert names == ["100000", "5000", "50000", "10000", "2000", "20000"]
    assert [item["value_cop"] for item in card["classes"]] == [
        100_000,
        5_000,
        50_000,
        10_000,
        2_000,
        20_000,
    ]


def test_benchmark_has_all_deliverable_rows():
    settings = Settings.from_env()
    card = load_card(settings.card_path)
    bench = card["bench_pi"]["models"]
    assert bench["fp32"]["t8"]["median_ms"] == 376.26
    assert bench["int8"]["t8"]["median_ms"] == 220.44
    assert bench["fp32"]["t4"]["median_ms"] == 511.33
    assert bench["int8"]["t4"]["median_ms"] == 265.82
    assert 70 <= bench["int8_384"]["t8"]["median_ms"] <= 130
    assert 80 <= bench["int8_384"]["t4"]["median_ms"] <= 180


def test_accuracy_is_measured_for_every_model():
    settings = Settings.from_env()
    card = load_card(settings.card_path)
    for model_id, model in card["models"].items():
        accuracy = model["accuracy"]
        assert accuracy["val"]["map50_95"] > 0.8, model_id
        test = accuracy["test"]
        if test is None:
            continue
        assert test["map50_95"] > 0.8, model_id
        assert len(test["per_class_map50_95"]) == 6
        assert accuracy["delta_test_vs_fp32"] <= 0.0
    assert card["models"]["fp32"]["accuracy"]["delta_test_vs_fp32"] == 0.0
    assert card["models"]["int8_384"]["accuracy"]["delta_test_vs_fp32"] == -0.0028
