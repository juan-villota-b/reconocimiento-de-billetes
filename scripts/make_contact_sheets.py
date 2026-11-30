#!/usr/bin/env python3
"""Build visual evidence: median-area sample per class with bbox overlay."""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Deteccion de Billetes Colombianos.v3i.yolov8"
OUT = ROOT / "results" / "dataset_audit"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {0: "100000", 1: "5000", 2: "50000", 3: "10000", 4: "20000", 5: "2000"}


def parse(path: Path):
    out = []
    for line in path.read_text().splitlines():
        s = line.split()
        if not s:
            continue
        cls = int(s[0])
        vals = list(map(float, s[1:]))
        if len(vals) == 4:
            bb = vals
        else:
            xs, ys = vals[0::2], vals[1::2]
            bb = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                  max(xs) - min(xs), max(ys) - min(ys)]
        out.append((cls, bb, bb[2] * bb[3], len(vals)))
    return out


def main():
    by_class = defaultdict(list)
    for split in ["train", "valid"]:
        for lp in (RAW / split / "labels").glob("*.txt"):
            ip = RAW / split / "images" / (lp.stem + ".jpg")
            if not ip.exists():
                continue
            for cls, bb, area, ncoords in parse(lp):
                by_class[cls].append((area, ip, bb, ncoords))

    rng = random.Random(42)
    cell = 260
    rows = []
    for cls in sorted(by_class):
        items = sorted(by_class[cls], key=lambda t: t[0])
        # sample around the median area
        med = len(items) // 2
        picks = [items[med]] + [items[i] for i in rng.sample(range(len(items)), 3)]
        row = []
        for area, ip, bb, ncoords in picks:
            im = Image.open(ip).convert("RGB")
            W, H = im.size
            cx, cy, w, h = bb
            box = [int((cx - w / 2) * W), int((cy - h / 2) * H),
                   int((cx + w / 2) * W), int((cy + h / 2) * H)]
            im = im.resize((cell, cell), Image.Resampling.LANCZOS)
            sx, sy = cell / W, cell / H
            d = ImageDraw.Draw(im)
            d.rectangle([box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy],
                        outline=(0, 255, 0), width=3)
            canvas = Image.new("RGB", (cell, cell + 24), "white")
            canvas.paste(im, (0, 24))
            d = ImageDraw.Draw(canvas)
            d.text((4, 4), f"cls {cls} ({NAMES[cls]}) area={area:.3f} n={ncoords}", fill="black")
            row.append(canvas)
        rows.append(row)

    sheet = Image.new("RGB", (cell * 4, (cell + 24) * len(rows)), "white")
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            sheet.paste(im, (c * cell, r * (cell + 24)))
    sheet.save(OUT / "class_bbox_median_samples.png")
    print("saved", OUT / "class_bbox_median_samples.png")


if __name__ == "__main__":
    main()
