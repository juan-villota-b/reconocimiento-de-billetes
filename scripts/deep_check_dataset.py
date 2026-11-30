#!/usr/bin/env python3
"""Deep integrity check of the derived detection dataset.

Stricter than verify_dataset.py: decodes every image, checks every label line,
box-inside-image bounds, exact-duplicate leakage and 1:1 image/label pairing.
Exits non-zero on any error and writes results/dataset_audit/deep_check.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "dataset" / "billetes_det_v1"
OUT = ROOT / "results" / "dataset_audit" / "deep_check.json"


def main() -> int:
    errors: list[str] = []
    counts = {s: {"images": 0, "labels": 0, "instances": 0, "empty_labels": 0}
              for s in ("train", "val", "test")}
    md5map: dict[str, list[str]] = {}
    classes: dict[int, int] = {}

    for split in counts:
        idir = DS / "images" / split
        ldir = DS / "labels" / split
        imgs = sorted(idir.glob("*.jpg"))
        lbls = sorted(ldir.glob("*.txt"))
        if [p.stem for p in imgs] != [p.stem for p in lbls]:
            errors.append(f"{split}: image/label stems mismatch")
        counts[split]["images"] = len(imgs)
        counts[split]["labels"] = len(lbls)
        for p in imgs:
            data = p.read_bytes()
            md5map.setdefault(hashlib.md5(data).hexdigest(), []).append(f"{split}/{p.name}")
            try:
                with Image.open(p) as im:
                    if im.size != (640, 640):
                        errors.append(f"{split}/{p.name}: size {im.size}")
                    im.verify()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{split}/{p.name}: unreadable {exc!r}")
        for p in lbls:
            lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
            if not lines:
                counts[split]["empty_labels"] += 1
                errors.append(f"{split}/{p.name}: empty label")
                continue
            for ln, line in enumerate(lines, 1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{split}/{p.name}:{ln}: {len(parts)} fields")
                    continue
                try:
                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{split}/{p.name}:{ln}: parse {exc!r}")
                    continue
                if cls not in range(6):
                    errors.append(f"{split}/{p.name}:{ln}: class {cls}")
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    errors.append(f"{split}/{p.name}:{ln}: coords {parts[1:]}")
                if (x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6
                        or y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6):
                    errors.append(f"{split}/{p.name}:{ln}: box outside image")
                counts[split]["instances"] += 1
                classes[cls] = classes.get(cls, 0) + 1

    cross = {k: v for k, v in md5map.items()
             if len({p.split("/")[0] for p in v}) > 1}
    res = {
        "dataset": str(DS.relative_to(ROOT)),
        "counts": counts,
        "classes": dict(sorted(classes.items())),
        "exact_duplicate_groups": sum(1 for v in md5map.values() if len(v) > 1),
        "cross_split_duplicates": cross,
        "errors": errors[:50],
        "n_errors": len(errors),
        "ok": not errors and not cross,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
