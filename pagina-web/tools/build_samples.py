#!/usr/bin/env python3
"""Pick one clear test image per denomination plus the two-bill scene.

The samples are copied from the held-out test split so the demo never shows a
training image. Ground-truth boxes are stored next to the files so the page can
optionally overlay them. Run from the project root:

    pagina-web/.venv/bin/python pagina-web/tools/build_samples.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset" / "billetes_det_v1"
OUT = ROOT / "pagina-web" / "assets" / "samples"

NAMES = {
    0: "100000",
    1: "5000",
    2: "50000",
    3: "10000",
    4: "2000",
    5: "20000",
}
CAPTIONS = {
    "100000": "Cien mil pesos",
    "5000": "Cinco mil pesos",
    "50000": "Cincuenta mil pesos",
    "10000": "Diez mil pesos",
    "2000": "Dos mil pesos",
    "20000": "Veinte mil pesos",
}


def read_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        boxes.append((int(parts[0]), *(float(v) for v in parts[1:])))
    return boxes


def candidates():
    found: dict[int, list[tuple[float, Path, list]]] = {k: [] for k in NAMES}
    for image in sorted((DATASET / "images" / "test").glob("*.jpg")):
        label = DATASET / "labels" / "test" / f"{image.stem}.txt"
        if not label.exists():
            continue
        boxes = read_label(label)
        if len(boxes) != 1:
            continue
        cls, cx, cy, w, h = boxes[0]
        if cls not in found:
            continue
        # Large, centred bills read best at thumbnail size.
        if not (0.35 <= cx <= 0.65 and 0.35 <= cy <= 0.65):
            continue
        found[cls].append((w * h, image, boxes))
    for cls in found:
        found[cls].sort(reverse=True, key=lambda item: item[0])
    return found


def two_bill_scene():
    best = None
    for image in sorted((DATASET / "images" / "test").glob("*.jpg")):
        label = DATASET / "labels" / "test" / f"{image.stem}.txt"
        if not label.exists():
            continue
        boxes = read_label(label)
        if len(boxes) != 2 or len({b[0] for b in boxes}) != 2:
            continue
        area = sum(b[3] * b[4] for b in boxes)
        if best is None or area > best[0]:
            best = (area, image, boxes)
    return best


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    found = candidates()
    samples = []
    for cls, entries in found.items():
        if not entries:
            raise SystemExit(f"no candidate for class {cls}")
        _, image, boxes = entries[0]
        target = OUT / f"{NAMES[cls]}.jpg"
        shutil.copyfile(image, target)
        with Image.open(target) as im:
            width, height = im.size
        samples.append(
            {
                "id": NAMES[cls],
                "file": target.name,
                "caption": CAPTIONS[NAMES[cls]],
                "short": f"{int(NAMES[cls]):,}".replace(",", "."),
                "class_id": cls,
                "class_name": NAMES[cls],
                "split": "test",
                "size": [width, height],
                "source": image.name,
                "boxes": [
                    {
                        "class_id": b[0],
                        "class_name": NAMES[b[0]],
                        "xyxy": [
                            round((b[1] - b[3] / 2) * width, 1),
                            round((b[2] - b[4] / 2) * height, 1),
                            round((b[1] + b[3] / 2) * width, 1),
                            round((b[2] + b[4] / 2) * height, 1),
                        ],
                    }
                    for b in boxes
                ],
            }
        )

    scene = two_bill_scene()
    if scene:
        _, image, boxes = scene
        target = OUT / "dos-billetes.jpg"
        shutil.copyfile(image, target)
        with Image.open(target) as im:
            width, height = im.size
        samples.append(
            {
                "id": "dos-billetes",
                "file": target.name,
                "caption": "Dos denominaciones en la misma escena",
                "short": "Dos billetes",
                "class_id": None,
                "class_name": None,
                "split": "test",
                "size": [width, height],
                "source": image.name,
                "boxes": [
                    {
                        "class_id": b[0],
                        "class_name": NAMES[b[0]],
                        "xyxy": [
                            round((b[1] - b[3] / 2) * width, 1),
                            round((b[2] - b[4] / 2) * height, 1),
                            round((b[1] + b[3] / 2) * width, 1),
                            round((b[2] + b[4] / 2) * height, 1),
                        ],
                    }
                    for b in boxes
                ],
            }
        )

    # Real phone photo kept outside the dataset: 1600x1200, non-square, useful
    # to show letterbox padding and the small-bill limitation.
    real = OUT / "foto-real.jpg"
    if real.exists():
        with Image.open(real) as im:
            width, height = im.size
        samples.append(
            {
                "id": "foto-real",
                "file": real.name,
                "caption": "Foto real",
                "short": "Foto real",
                "class_id": None,
                "class_name": None,
                "split": "external",
                "size": [width, height],
                "source": "hola2.jpeg",
                "boxes": [],
            }
        )

    payload = {
        "source": "dataset/billetes_det_v1 (split test) + foto real",
        "note": "Una muestra por denominación, la caja más grande y centrada.",
        "samples": samples,
    }
    (OUT / "samples.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    for sample in samples:
        print(sample["id"], sample["file"], sample["source"])


if __name__ == "__main__":
    main()
