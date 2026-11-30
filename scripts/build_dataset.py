#!/usr/bin/env python3
"""Build a YOLO detection dataset from the raw Roboflow instance-seg export.

- Converts polygon annotations to bounding boxes (detection task).
- Builds group-aware train/val/test splits (70/15/15) to prevent leakage from
  augmented copies, burst frames and near-duplicate images of the same bill.
- Never modifies the raw dataset; all outputs are new files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Deteccion de Billetes Colombianos.v3i.yolov8"
OUT = ROOT / "dataset" / "billetes_det_v1"
NAMES = {0: "100000", 1: "5000", 2: "50000", 3: "10000", 4: "2000", 5: "20000"}
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def parse_label(path: Path):
    items = []
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        s = line.split()
        if not s:
            continue
        cls = int(s[0])
        v = [float(x) for x in s[1:]]
        if len(v) == 4:
            kind = "bbox"
            cx, cy, w, h = v
        elif len(v) >= 6 and len(v) % 2 == 0:
            kind = "polygon"
            xs, ys = v[0::2], v[1::2]
            cx = (min(xs) + max(xs)) / 2
            cy = (min(ys) + max(ys)) / 2
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
        else:
            raise ValueError(f"{path}:{ln}: invalid coordinate count {len(v)}")
        # clamp and validate
        x0 = max(0.0, min(1.0, cx - w / 2))
        y0 = max(0.0, min(1.0, cy - h / 2))
        x1 = max(0.0, min(1.0, cx + w / 2))
        y1 = max(0.0, min(1.0, cy + h / 2))
        w2, h2 = x1 - x0, y1 - y0
        if w2 <= 1e-6 or h2 <= 1e-6:
            continue
        items.append({
            "class": cls, "kind": kind, "ncoords": len(v),
            "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "w": w2, "h": h2,
            "area": w2 * h2, "full_image": int(w2 >= 0.98 and h2 >= 0.98),
        })
    return items


def dhash(path: Path) -> int:
    with Image.open(path) as im:
        g = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def hamming_matrix(hashes: np.ndarray, chunk: int = 512):
    """Yield (i0, j, distances) chunks for i0..i0+chunk against all hashes."""
    n = len(hashes)
    for start in range(0, n, chunk):
        a = hashes[start:start + chunk]
        xor = np.bitwise_xor(a[:, None], hashes[None, :])
        # popcount
        d = np.zeros(xor.shape, dtype=np.uint8)
        x = xor.copy()
        while x.any():
            d += (x & 1).astype(np.uint8)
            x >>= 1
        yield start, d


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def group_key(stem: str, source: str) -> str:
    # timestamp prefixes: 2022-12-05_16-35-41 or IMG_20231001_160754
    m = re.match(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2})", stem)
    if m:
        return "min:" + m.group(1)
    m = re.match(r"^IMG_(\d{8})_(\d{6})", stem)
    if m:
        return "min:" + m.group(1) + "_" + m.group(2)[:4]
    return "src:" + source


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; refusing to overwrite")
    records = []
    for split in ("train", "valid"):
        img_dir = RAW / split / "images"
        lbl_dir = RAW / split / "labels"
        for ip in sorted(img_dir.glob("*.jpg")):
            lp = lbl_dir / (ip.stem + ".txt")
            if not lp.exists():
                continue
            items = parse_label(lp)
            records.append({
                "raw_split": split,
                "stem": ip.stem,
                "image": ip,
                "label": lp,
                "source": ip.stem.split(".rf.")[0],
                "dhash": dhash(ip),
                "items": items,
            })

    n = len(records)
    uf = UF(n)
    by_source = defaultdict(list)
    by_key = defaultdict(list)
    for i, r in enumerate(records):
        by_source[r["source"]].append(i)
        by_key[group_key(r["stem"], r["source"])].append(i)
    for idxs in list(by_source.values()) + list(by_key.values()):
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # near-duplicate dHash union (Hamming <= 2)
    hashes = np.array([r["dhash"] for r in records], dtype=np.uint64)
    near_pairs = 0
    for start, d in hamming_matrix(hashes):
        for local_i in range(d.shape[0]):
            js = np.nonzero(d[local_i] <= 2)[0]
            for j in js:
                i = start + local_i
                if i < j:
                    # only merge if class sets overlap
                    ci = {it["class"] for it in records[i]["items"]}
                    cj = {it["class"] for it in records[j]["items"]}
                    if ci & cj:
                        uf.union(i, int(j))
                        near_pairs += 1

    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    groups = list(groups.values())
    group_of = {}
    for g, idxs in enumerate(groups):
        for i in idxs:
            group_of[i] = g

    # group-aware stratified split with StratifiedGroupKFold (20 folds)
    from sklearn.model_selection import StratifiedGroupKFold
    # primary label per image: rarest class present, to protect minority classes
    class_freq = Counter()
    for r in records:
        for it in r["items"]:
            class_freq[it["class"]] += 1
    y = []
    for r in records:
        cs = [it["class"] for it in r["items"]]
        y.append(min(cs, key=lambda c: class_freq[c]) if cs else 0)
    groups_arr = np.array([group_of[i] for i in range(n)])
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=20261128)
    fold_of = np.full(n, -1, dtype=int)
    for fold, (_, idx) in enumerate(sgkf.split(np.zeros(n), y, groups_arr)):
        fold_of[idx] = fold
    # 3 folds test, 3 folds val, 14 folds train -> 15/15/70
    assign = {}
    for g in range(len(groups)):
        folds = {fold_of[i] for i in groups[g]}
        assert len(folds) == 1, f"group {g} spans folds {folds}"
        f = folds.pop()
        assign[g] = "test" if f < 3 else ("val" if f < 6 else "train")

    # write dataset
    for s in SPLITS:
        (OUT / "images" / s).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / s).mkdir(parents=True, exist_ok=True)

    manifest = []
    n_unlabeled = 0
    for i, r in enumerate(records):
        s = assign[group_of[i]]
        # Raw label files with zero valid instances are unlabeled bills (verified
        # visually), not true background. Writing them as empty labels would teach
        # the detector to suppress real bills (false negatives) and would count as
        # false positives during val/test. They stay in the grouping above so the
        # split of the retained images is unchanged, but are not written.
        if not r["items"]:
            n_unlabeled += 1
            continue
        dst_img = OUT / "images" / s / r["image"].name
        dst_lbl = OUT / "labels" / s / (r["stem"] + ".txt")
        shutil.copy2(r["image"], dst_img)
        lines = []
        for it in r["items"]:
            lines.append(f"{it['class']} {it['cx']:.6f} {it['cy']:.6f} {it['w']:.6f} {it['h']:.6f}")
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
        manifest.append({
            "image": f"images/{s}/{dst_img.name}",
            "label": f"labels/{s}/{dst_lbl.name}",
            "split": s,
            "group": group_of[i],
            "source_stem": r["source"],
            "raw_path": str(r["image"].relative_to(ROOT)),
            "n_instances": len(r["items"]),
            "classes": " ".join(str(it["class"]) for it in r["items"]),
            "kinds": " ".join(it["kind"] for it in r["items"]),
            "full_image_boxes": sum(it["full_image"] for it in r["items"]),
            "min_area": round(min((it["area"] for it in r["items"]), default=0), 6),
            "max_area": round(max((it["area"] for it in r["items"]), default=0), 6),
        })

    # data.yaml
    yaml = ["# Derived detection dataset. Raw Roboflow v3i export converted from",
            "# instance-segmentation polygons to axis-aligned boxes. Do not edit by hand.",
            "train: images/train", "val: images/val", "test: images/test",
            "names:"]
    yaml += [f"  {k}: '{v}'" for k, v in NAMES.items()]
    (OUT / "data.yaml").write_text("\n".join(yaml) + "\n")

    with (OUT / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    # verify no group / md5 / near-duplicate crosses splits
    split_of_group = {g: assign[g] for g in range(len(groups))}
    gsplits = defaultdict(set)
    for m in manifest:
        gsplits[m["group"]].add(m["split"])
    cross_group = [g for g, v in gsplits.items() if len(v) > 1]
    md5s = defaultdict(set)
    for i, r in enumerate(records):
        md5s[hashlib.md5(r["image"].read_bytes()).hexdigest()].add(assign[group_of[i]])
    cross_md5 = sum(1 for v in md5s.values() if len(v) > 1)
    cross_near = 0
    for start, d in hamming_matrix(hashes):
        for local_i in range(d.shape[0]):
            i = start + local_i
            for j in np.nonzero(d[local_i] <= 2)[0]:
                if i < j and assign[group_of[i]] != assign[group_of[int(j)]]:
                    cross_near += 1

    stats = {
        "output": str(OUT.relative_to(ROOT)),
        "n_images": len(manifest),
        "n_grouped_candidates": n,
        "n_unlabeled_excluded": n_unlabeled,
        "n_groups": len(groups),
        "near_duplicate_pairs_merged": near_pairs,
        "groups_cross_split": len(cross_group),
        "md5_cross_split_groups": cross_md5,
        "near_duplicate_pairs_cross_split": cross_near,
        "per_split": {},
        "classes": NAMES,
    }
    for s in SPLITS:
        recs = [m for m in manifest if m["split"] == s]
        cc = Counter()
        for m in recs:
            for c in m["classes"].split():
                cc[int(c)] += 1
        stats["per_split"][s] = {
            "images": len(recs),
            "groups": len({m["group"] for m in recs}),
            "instances": sum(m["n_instances"] for m in recs),
            "per_class_instances": {str(k): cc[k] for k in range(6)},
            "images_per_class": {
                str(k): sum(1 for m in recs if str(k) in m["classes"].split()) for k in range(6)
            },
            "full_image_boxes": sum(m["full_image_boxes"] for m in recs),
        }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    readme = f"""# billetes_det_v1

Derived YOLO **detection** dataset built from the raw Roboflow **instance-segmentation**
export (`../../Deteccion de Billetes Colombianos.v3i.yolov8`). The raw dataset is never modified.

- Images: {len(manifest)} (all 640x640 JPEG)
- Annotation instances: {sum(len(r['items']) for r in records)}
- Classes: {', '.join(f'{k}={v}' for k, v in NAMES.items())}
- Splits: 70/15/15 by **group** (augmented copies, burst frames and near-duplicates stay together)
- Groups: {len(groups)}
- Cross-split group violations: {len(cross_group)}
- Cross-split exact duplicates: {cross_md5}
- Cross-split near-duplicate pairs (dHash Hamming <= 2): {cross_near}

## Format

`images/{{train,val,test}}/*.jpg` and `labels/{{train,val,test}}/*.txt` with one
`class cx cy w h` line per instance (normalized). Polygons from the raw export were
converted to their axis-aligned bounding box; original 4-value boxes were preserved.

## Known raw-data issues

- {n_unlabeled} raw images have empty label files but do contain a bill (verified
  visually). They are **excluded**: as background they would teach the detector to
  suppress real bills and would count as false positives in val/test.
- 963 raw label files have no matching image; they are excluded.
- 106 raw instances (0.7%) have a box covering >=98% of the image (mostly class 2);
  they are kept and flagged in `manifest.csv` as `full_image_boxes`.
- 189 images fall into 91 perceptual-duplicate groups; grouping prevents split leakage.
- 11 near-duplicate groups crossed the original Roboflow train/valid split.
"""
    (OUT / "README.md").write_text(readme)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
