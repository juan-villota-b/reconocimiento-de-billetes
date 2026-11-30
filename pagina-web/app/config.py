"""Application settings, resolved once from the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

VERSION = "1.2.0"


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    root: Path
    assets: Path
    models_dir: Path
    samples_dir: Path
    card_path: Path
    fonts_dir: Path
    host: str
    port: int
    threads: int
    max_upload: int
    max_pixels: int
    run_ttl: float
    run_cache: int
    device_label: str
    verify_hashes: bool
    version: str

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(__file__).resolve().parents[1]
        assets = Path(os.environ.get("ASSETS_DIR", root / "assets"))
        return cls(
            root=root,
            assets=assets,
            models_dir=assets / "models",
            samples_dir=assets / "samples",
            card_path=assets / "model_card.json",
            fonts_dir=assets / "fonts",
            host=os.environ.get("HOST", "127.0.0.1"),
            port=_int("PORT", 8012),
            threads=_int("ORT_THREADS", 4),
            max_upload=_int("MAX_UPLOAD_MB", 8) * 1024 * 1024,
            max_pixels=_int("MAX_PIXELS", 16_000_000),
            run_ttl=float(os.environ.get("RUN_TTL_S", 300)),
            run_cache=_int("RUN_CACHE", 6),
            device_label=os.environ.get("DEVICE_LABEL", ""),
            verify_hashes=_bool("VERIFY_HASHES", True),
            version=VERSION,
        )
