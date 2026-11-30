#!/usr/bin/env python3
"""Independent verification of the derived detection dataset."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "dataset" / "billetes_det_v1"
OUT = ROOT / "results" / "dataset_audit" / "derived_verification.json"


def main():
    manifest = list(csv.DictReader((DS / "manifest.csv").open()))
    res = {"dataset": str(DS.relative_to(ROOT)), "n_manifest": len(manifest), "splits": {}}
    md5_by_split = defaultdict(set)
    groups_by_split = defaultdict(set)
    errors = []
    for split in ("train", "val", "test"):
        imgs = sorted((DS / "images" / split).glob("*.jpg"))
        lbls = sorted((DS / "labels" / split).glob("*.txt"))
        names_i = {p.stem for p in imgs}
        names_l = {p.stem for p in lbls}
        inst = Counter()
        n_lines = 0
        sizes = Counter()
        for p in imgs:
            md5_by_split[split].add(hashlib.md5(p.read_bytes()).hexdigest())
            with Image.open(p) as im:
                sizes[im.size] += 1
                if im.size != (640, 640):
                    errors.append(f"{p}: size {im.size}")
        for p in lbls:
            for ln, line in enumerate(p.read_text().splitlines(), 1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{p}:{ln}: {len(parts)} fields")
                    continue
                c = int(parts[0])
                v = list(map(float, parts[1:]))
                if c not in range(6):
                    errors.append(f"{p}:{ln}: class {c}")
                if any(x < 0 or x > 1 for x in v):
                    errors.append(f"{p}:{ln}: coord out of range {v}")
                if v[2] <= 0 or v[3] <= 0:
                    errors.append(f"{p}:{ln}: non-positive w/h {v}")
                inst[c] += 1
                n_lines += 1
        for r in manifest:
            if r["split"] == split:
                groups_by_split[split].add(r["group"])
        res["splits"][split] = {
            "images": len(imgs), "labels": len(lbls),
            "images_without_label": len(names_i - names_l),
            "labels_without_image": len(names_l - names_i),
            "instances": n_lines, "per_class": {str(k): inst[k] for k in range(6)},
            "sizes": {f"{k[0]}x{k[1]}": v for k, v in sizes.items()},
            "groups": len(groups_by_split[split]),
        }
    cross_md5 = 0
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                cross_md5 += len(md5_by_split[a] & md5_by_split[b])
    cross_groups = 0
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                cross_groups += len(groups_by_split[a] & groups_by_split[b])
    res["cross_split_md5"] = cross_md5
    res["cross_split_groups"] = cross_groups
    res["errors"] = errors[:50]
    res["n_errors"] = len(errors)
    res["ok"] = (cross_md5 == 0 and cross_groups == 0 and len(errors) == 0)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
