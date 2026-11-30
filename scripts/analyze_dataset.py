#!/usr/bin/env python3
"""Audit the raw Roboflow dataset without modifying it.

Outputs:
  results/dataset_audit/summary.json
  results/dataset_audit/records.csv
  results/dataset_audit/duplicates.csv
  results/dataset_audit/class_contact_sheet.png
  results/dataset_audit/source_overlap.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Deteccion de Billetes Colombianos.v3i.yolov8"
OUT = ROOT / "results" / "dataset_audit"
OUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "valid"]


def dhash(img: Image.Image, size: int = 8) -> int:
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def parse_label(path: Path):
    """Return list of (cls, kind, coords). kind = 'bbox' or 'polygon'."""
    out = []
    with path.open() as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls = int(parts[0])
            vals = [float(x) for x in parts[1:]]
            if len(vals) == 4:
                out.append((cls, "bbox", vals, ln))
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                out.append((cls, "polygon", vals, ln))
            else:
                out.append((cls, "invalid", vals, ln))
    return out


def poly_to_bbox(vals):
    xs = vals[0::2]
    ys = vals[1::2]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    return [(xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin]


def main():
    records = []
    label_stats = []
    hashes = {}
    phashes = {}
    problems = []
    class_instances = Counter()
    class_images = Counter()
    class_pixels = defaultdict(list)
    per_split_instances = {s: Counter() for s in SPLITS}
    per_split_images = {s: Counter() for s in SPLITS}

    for split in SPLITS:
        img_dir = RAW / split / "images"
        lbl_dir = RAW / split / "labels"
        imgs = {p.stem: p for p in img_dir.glob("*") if p.is_file()}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")}

        # images
        for stem, ip in imgs.items():
            rec = {
                "split": split,
                "stem": stem,
                "image": ip.name,
                "has_label": int(stem in lbls),
                "md5": "",
                "dhash": "",
                "width": 0,
                "height": 0,
                "mode": "",
                "bytes": 0,
                "n_instances": 0,
                "classes": "",
                "n_bbox": 0,
                "n_polygon": 0,
                "n_invalid": 0,
                "bbox_area_frac_min": "",
                "bbox_area_frac_max": "",
                "source_stem": stem.split(".rf.")[0],
            }
            try:
                with ip.open("rb") as fh:
                    data = fh.read()
                rec["md5"] = hashlib.md5(data).hexdigest()
                rec["bytes"] = len(data)
                with Image.open(ip) as im:
                    im.load()
                    rec["width"], rec["height"] = im.size
                    rec["mode"] = im.mode
                    rec["dhash"] = f"{dhash(im):016x}"
                    hashes.setdefault(rec["md5"], []).append(str(ip.relative_to(ROOT)))
                    phashes.setdefault(rec["dhash"], []).append(str(ip.relative_to(ROOT)))
            except Exception as exc:  # noqa: BLE001
                problems.append({"file": str(ip), "problem": f"image unreadable: {exc}"})
                records.append(rec)
                continue

            if stem in lbls:
                try:
                    items = parse_label(lbls[stem])
                except Exception as exc:  # noqa: BLE001
                    problems.append({"file": str(lbls[stem]), "problem": f"label parse: {exc}"})
                    items = []
                rec["n_instances"] = len(items)
                rec["classes"] = " ".join(str(c) for c, _, _, _ in items)
                rec["n_bbox"] = sum(1 for _, k, _, _ in items if k == "bbox")
                rec["n_polygon"] = sum(1 for _, k, _, _ in items if k == "polygon")
                rec["n_invalid"] = sum(1 for _, k, _, _ in items if k == "invalid")
                areas = []
                for cls, kind, vals, ln in items:
                    if kind == "invalid":
                        problems.append({"file": str(lbls[stem]), "line": ln,
                                         "problem": f"invalid coord count {len(vals)}"})
                        continue
                    if kind == "bbox":
                        bb = vals
                    else:
                        bb = poly_to_bbox(vals)
                    if any((not np.isfinite(v)) for v in vals):
                        problems.append({"file": str(lbls[stem]), "line": ln,
                                         "problem": "non-finite coordinate"})
                    if any(v < -1e-6 or v > 1 + 1e-6 for v in vals):
                        problems.append({"file": str(lbls[stem]), "line": ln,
                                         "problem": "coordinate outside [0,1]"})
                    area = max(0.0, bb[2]) * max(0.0, bb[3])
                    areas.append(area)
                    if bb[2] <= 0 or bb[3] <= 0:
                        problems.append({"file": str(lbls[stem]), "line": ln,
                                         "problem": "zero-area bbox"})
                    class_instances[cls] += 1
                    class_pixels[cls].append(area)
                    per_split_instances[split][cls] += 1
                for c in set(c for c, _, _, _ in items):
                    class_images[c] += 1
                    per_split_images[split][c] += 1
                if areas:
                    rec["bbox_area_frac_min"] = round(min(areas), 6)
                    rec["bbox_area_frac_max"] = round(max(areas), 6)
            records.append(rec)

        for stem, lp in lbls.items():
            if stem not in imgs:
                problems.append({"file": str(lp), "problem": "label without image"})
            try:
                for cls, kind, vals, ln in parse_label(lp):
                    label_stats.append({"split": split, "file": lp.name, "class": cls,
                                        "kind": kind, "n_coords": len(vals),
                                        "coords": " ".join(f"{v:.6f}" for v in vals)})
            except Exception as exc:  # noqa: BLE001
                problems.append({"file": str(lp), "problem": f"label parse: {exc}"})

    # duplicate groups
    dup_md5 = {k: v for k, v in hashes.items() if len(v) > 1}
    dup_phash = {k: v for k, v in phashes.items() if len(v) > 1}

    # source-stem leakage
    src_splits = defaultdict(set)
    src_count = defaultdict(int)
    for r in records:
        if r["has_label"]:
            src_splits[r["source_stem"]].add(r["split"])
            src_count[r["source_stem"]] += 1
    leak = {k: sorted(v) for k, v in src_splits.items() if len(v) > 1}

    summary = {
        "raw_dir": str(RAW),
        "n_images": sum(1 for r in records),
        "n_labels": len(label_stats),
        "per_split": {
            s: {
                "images": sum(1 for r in records if r["split"] == s),
                "with_label": sum(1 for r in records if r["split"] == s and r["has_label"]),
                "without_label": sum(1 for r in records if r["split"] == s and not r["has_label"]),
                "instances": int(sum(per_split_instances[s].values())),
                "per_class_instances": dict(sorted(per_split_instances[s].items())),
                "per_class_images": dict(sorted(per_split_images[s].items())),
            }
            for s in SPLITS
        },
        "class_instances_total": dict(sorted(class_instances.items())),
        "class_images_total": dict(sorted(class_images.items())),
        "annotation_kind": {
            "bbox_instances": sum(1 for r in label_stats if r["kind"] == "bbox"),
            "polygon_instances": sum(1 for r in label_stats if r["kind"] == "polygon"),
            "invalid_instances": sum(1 for r in label_stats if r["kind"] == "invalid"),
        },
        "images_without_label": sum(1 for r in records if not r["has_label"]),
        "labels_without_image": sum(1 for p in problems if p["problem"] == "label without image"),
        "exact_duplicate_groups": len(dup_md5),
        "exact_duplicate_images": sum(len(v) for v in dup_md5.values()),
        "perceptual_duplicate_groups": len(dup_phash),
        "perceptual_duplicate_images": sum(len(v) for v in dup_phash.values()),
        "source_stems": len(src_splits),
        "source_stems_in_multiple_splits": len(leak),
        "problems": problems,
        "image_sizes": {f"{k[0]}x{k[1]}": v for k, v in Counter((r["width"], r["height"]) for r in records if r["width"]).most_common()},
        "class_area_frac_mean": {c: round(float(np.mean(v)), 6) for c, v in sorted(class_pixels.items())},
        "class_area_frac_median": {c: round(float(np.median(v)), 6) for c, v in sorted(class_pixels.items())},
    }

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with (OUT / "records.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    with (OUT / "duplicates.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "hash", "n", "paths"])
        for k, v in dup_md5.items():
            w.writerow(["md5", k, len(v), " | ".join(v)])
        for k, v in dup_phash.items():
            w.writerow(["dhash", k, len(v), " | ".join(v)])
    with (OUT / "problems.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "line", "problem"], extrasaction="ignore")
        w.writeheader()
        w.writerows(problems)
    (OUT / "source_overlap.json").write_text(json.dumps({"n_leak": len(leak), "detail": leak},
                                                        indent=2, ensure_ascii=False))

    # contact sheet: largest instance per class, cropped
    by_class = defaultdict(list)
    # rebuild from label files for crops
    for split in SPLITS:
        for lp in (RAW / split / "labels").glob("*.txt"):
            ip = RAW / split / "images" / (lp.stem + ".jpg")
            if not ip.exists():
                continue
            items = parse_label(lp)
            for cls, kind, vals, _ in items:
                if kind == "invalid":
                    continue
                bb = vals if kind == "bbox" else poly_to_bbox(vals)
                area = bb[2] * bb[3]
                by_class[cls].append((area, ip, bb))
    thumbs = []
    cell = 240
    for cls in sorted(by_class):
        by_class[cls].sort(key=lambda t: -t[0])
        chosen = by_class[cls][:3]
        for area, ip, bb in chosen:
            try:
                with Image.open(ip) as im:
                    im = im.convert("RGB")
                    W, H = im.size
                    cx, cy, w, h = bb
                    x0 = max(0, int((cx - w / 2) * W) - 10)
                    y0 = max(0, int((cy - h / 2) * H) - 10)
                    x1 = min(W, int((cx + w / 2) * W) + 10)
                    y1 = min(H, int((cy + h / 2) * H) + 10)
                    crop = im.crop((x0, y0, x1, y1)).resize((cell, cell), Image.Resampling.LANCZOS)
                    canvas = Image.new("RGB", (cell, cell + 22), "white")
                    canvas.paste(crop, (0, 22))
                    d = ImageDraw.Draw(canvas)
                    d.text((4, 4), f"class {cls}  area={area:.3f}", fill="black")
                    thumbs.append(canvas)
            except Exception:
                pass
    if thumbs:
        cols = 6
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell, rows * (cell + 22)), "white")
        for i, t in enumerate(thumbs):
            sheet.paste(t, ((i % cols) * cell, (i // cols) * (cell + 22)))
        sheet.save(OUT / "class_contact_sheet.png")

    print(json.dumps({k: v for k, v in summary.items() if k != "problems"}, indent=2, ensure_ascii=False))
    print(f"\nproblemas: {len(problems)} -> {OUT/'problems.csv'}")


if __name__ == "__main__":
    sys.exit(main())
