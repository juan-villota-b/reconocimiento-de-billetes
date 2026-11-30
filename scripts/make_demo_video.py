#!/usr/bin/env python3
"""Create a short pan/zoom demo video from a still image (fallback for the Pi camera)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    args = ap.parse_args()

    im = cv2.imread(args.image)
    if im is None:
        raise SystemExit(f"cannot read {args.image}")
    h, w = im.shape[:2]
    # Cover the target canvas.
    scale = max(args.width / w, args.height / h)
    im = cv2.resize(im, (int(round(w * scale)), int(round(h * scale))),
                    interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    max_x = max(0, w - args.width)
    max_y = max(0, h - args.height)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (args.width, args.height))
    if not writer.isOpened():
        raise SystemExit("cannot open VideoWriter")
    n = int(round(args.seconds * args.fps))
    for i in range(n):
        t = i / max(1, n - 1)
        # Smooth pan from top-left to bottom-right with a slight zoom.
        cx = int(max_x * (0.5 - 0.5 * np.cos(np.pi * t))) if max_x else 0
        cy = int(max_y * (0.5 - 0.5 * np.cos(np.pi * t))) if max_y else 0
        crop = im[cy:cy + args.height, cx:cx + args.width]
        if crop.shape[0] != args.height or crop.shape[1] != args.width:
            crop = cv2.resize(crop, (args.width, args.height))
        writer.write(crop)
    writer.release()
    print(out)


if __name__ == "__main__":
    main()
