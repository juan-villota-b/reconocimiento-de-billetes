"""Server-side visual artefacts.

Measured on the Orange Pi: a 640x640 RGB PNG costs ~157 ms, the same JPEG ~11 ms,
and WebP is far worse. Heatmaps therefore ship as small 8-bit palette PNGs with
no text baked in; the UI draws the labels, which keeps the image encode cheap,
crisp and accessible. Photographs and the annotated result are JPEG.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER = (240, 239, 235)
PANEL = (250, 249, 245)
INK = (21, 23, 27)
WHITE = (255, 255, 255)
ACCENT = (31, 69, 200)

# Palette slots: 0-239 viridis, 240-245 class colours, 246 white, 247 ink,
# 248 paper, 249 accent, 250-255 padding.
CLASS_SLOT = 240
WHITE_SLOT = 246
INK_SLOT = 247
PAPER_SLOT = 248
ACCENT_SLOT = 249

_VIRIDIS = np.array(
    [
        (68, 1, 84),
        (72, 40, 120),
        (62, 74, 137),
        (49, 104, 142),
        (38, 130, 142),
        (31, 158, 137),
        (53, 183, 121),
        (109, 205, 89),
        (180, 222, 44),
        (253, 231, 37),
    ],
    dtype=np.float32,
)


@lru_cache(maxsize=1)
def lut() -> np.ndarray:
    xs = np.linspace(0, len(_VIRIDIS) - 1, 256, dtype=np.float32)
    base = np.arange(len(_VIRIDIS), dtype=np.float32)
    out = np.stack(
        [np.interp(xs, base, _VIRIDIS[:, channel]) for channel in range(3)], axis=1
    )
    return out.astype(np.uint8)


def _hex(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


@lru_cache(maxsize=4)
def palette(class_colors: tuple[str, ...]) -> list[int]:
    indices = np.linspace(0, 255, 240).astype(int)
    entries = [tuple(int(v) for v in lut()[i]) for i in indices]
    entries += [_hex(color) for color in class_colors]
    entries += [WHITE, INK, PAPER, ACCENT]
    entries += [(0, 0, 0)] * 6
    flat: list[int] = []
    for entry in entries:
        flat.extend(entry)
    return flat


def _indices(values: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    if gamma != 1.0:
        values = np.power(np.clip(values, 0.0, 1.0), gamma)
    return np.clip(values * 240, 0, 239).astype(np.uint8)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=6, optimize=False)
    return buffer.getvalue()


def _jpeg(image: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality, optimize=False, subsampling=1)
    return buffer.getvalue()


@lru_cache(maxsize=16)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "IBMPlexMono-Bold.ttf" if bold else "IBMPlexMono-Regular.ttf"
    for base in (
        Path(__file__).resolve().parents[1] / "assets" / "fonts",
        Path("/app/assets/fonts"),
    ):
        path = base / name
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except OSError:
                break
    try:
        return ImageFont.load_default(size)
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


def letterbox_preview(
    canvas: Image.Image, pad_x: int, pad_y: int, content_w: int, content_h: int
) -> bytes:
    base = canvas.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    wash = (*ACCENT, 34)
    if pad_y:
        draw.rectangle([0, 0, base.width, pad_y - 1], fill=wash)
        draw.rectangle([0, pad_y + content_h, base.width, base.height], fill=wash)
    if pad_x:
        draw.rectangle([0, 0, pad_x - 1, base.height], fill=wash)
        draw.rectangle([pad_x + content_w, 0, base.width, base.height], fill=wash)
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)
    draw.rectangle(
        [pad_x, pad_y, pad_x + content_w - 1, pad_y + content_h - 1],
        outline=ACCENT,
        width=2,
    )
    tick = 14
    for x, y, dx, dy in (
        (pad_x, pad_y, 1, 1),
        (pad_x + content_w - 1, pad_y, -1, 1),
        (pad_x, pad_y + content_h - 1, 1, -1),
        (pad_x + content_w - 1, pad_y + content_h - 1, -1, -1),
    ):
        draw.line([x, y, x + dx * tick, y], fill=ACCENT, width=2)
        draw.line([x, y, x, y + dy * tick], fill=ACCENT, width=2)
    return _jpeg(composed, 92)


def channels(canvas: Image.Image, size: int = 200) -> bytes:
    arr = np.asarray(canvas, dtype=np.float32)
    colors = ((196, 62, 45), (44, 110, 76), (31, 69, 200))
    panels = []
    for channel, color in enumerate(colors):
        gray = arr[:, :, channel] / 255.0
        small = np.asarray(
            Image.fromarray((gray * 255).astype(np.uint8), "L").resize(
                (size, size), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
        ramp = np.array(PAPER, dtype=np.float32) + (
            np.array(color, dtype=np.float32) - np.array(PAPER, dtype=np.float32)
        ) * small[:, :, None]
        panels.append(ramp.astype(np.uint8))
    gap = 12
    top = 26
    width = size * 3 + gap * 2
    sheet = Image.new("RGB", (width, size + top), PANEL)
    draw = ImageDraw.Draw(sheet)
    for index, panel in enumerate(panels):
        x = index * (size + gap)
        sheet.paste(Image.fromarray(panel, "RGB"), (x, top))
        draw.text((x, 6), ("R", "G", "B")[index], font=font(13, True), fill=INK)
    return _jpeg(sheet, 90)


def anchor_grids(anchors: int) -> tuple[tuple[int, int, int], ...]:
    """Return (grid, stride, offset) for the three YOLO levels of an export.

    The three levels hold 64g² + 16g² + 4g² = 84g² cells, where 2g is the
    stride-32 grid: 80/40/20 with 8.400 anchors at 640, 48/24/12 with 3.024 at
    384.
    """
    grid = int(round((anchors / 84) ** 0.5))
    if 84 * grid * grid != anchors:
        raise ValueError(f"unsupported anchor count: {anchors}")
    coarse, medium, fine = 8 * grid, 4 * grid, 2 * grid
    return (
        (coarse, 8, 0),
        (medium, 16, coarse * coarse),
        (fine, 32, coarse * coarse + medium * medium),
    )


def raw_strip(output: np.ndarray, class_colors: tuple[str, ...]) -> dict:
    """The 10 x anchors output as a palette heatmap; labels belong to the UI."""
    matrix = np.asarray(output, dtype=np.float32)[0]
    rows, anchors = matrix.shape
    group = 5
    usable = (anchors // group) * group
    reduced = matrix[:, :usable].reshape(rows, usable // group, group).max(axis=2)
    columns = reduced.shape[1]

    norm = np.empty_like(reduced)
    for row in range(rows):
        values = reduced[row]
        low, high = float(values.min()), float(values.max())
        if row < 4:
            norm[row] = (values - low) / (high - low) if high > low else 0.0
        else:
            norm[row] = np.clip(values, 0.0, 1.0)

    cell_w = 2
    cell_h = 14
    sheet = Image.new("L", (columns * cell_w, rows * cell_h), 0)
    for row in range(rows):
        strip = Image.fromarray(_indices(norm[row])[:, None], "L").resize(
            (columns * cell_w, cell_h), Image.Resampling.NEAREST
        )
        sheet.paste(strip, (0, row * cell_h))
    sheet.putpalette(palette(class_colors))
    return {
        "bytes": _png(sheet),
        "columns": columns,
        "rows": rows,
        "cell_w": cell_w,
        "cell_h": cell_h,
        "width": columns * cell_w,
        "height": rows * cell_h,
        "group": group,
        "anchors": anchors,
        "boundaries": [
            {"anchor": offset + grid * grid, "label": f"{grid}×{grid} · stride {stride}"}
            for grid, stride, offset in anchor_grids(anchors)
        ],
    }


def anchor_of(index: int, anchors: int = 8400) -> tuple[int, int, int, int, int, int]:
    """Return (grid, stride, row, col, center_x, center_y) for an anchor."""
    for grid, stride, offset in anchor_grids(anchors):
        if index < offset + grid * grid:
            local = index - offset
            row, col = divmod(local, grid)
            return (
                grid,
                stride,
                row,
                col,
                int((col + 0.5) * stride),
                int((row + 0.5) * stride),
            )
    raise ValueError(f"anchor {index} out of range for {anchors}")


def grids(output: np.ndarray, class_colors: tuple[str, ...], detections: list[dict]) -> dict:
    scores = np.asarray(output, dtype=np.float32)[0][4:]  # (6, anchors)
    best = scores.max(axis=0)
    anchors = best.size
    panel = 252
    gap = 12
    scales = anchor_grids(anchors)
    sheet = Image.new("L", (panel * 3 + gap * 2, panel), PAPER_SLOT)
    draw = ImageDraw.Draw(sheet)
    meta = []
    for index, (grid, stride, offset) in enumerate(scales):
        count = grid * grid
        block = best[offset : offset + count].reshape(grid, grid)
        image = Image.fromarray(_indices(block, gamma=0.6), "L").resize(
            (panel, panel), Image.Resampling.NEAREST
        )
        x0 = index * (panel + gap)
        sheet.paste(image, (x0, 0))
        draw.rectangle([x0, 0, x0 + panel - 1, panel - 1], outline=INK_SLOT)
        for det in detections:
            grid_d, stride_d, row, col, _, _ = anchor_of(det["anchor"], anchors)
            if stride_d != stride:
                continue
            cx = x0 + (col + 0.5) * panel / grid_d
            cy = (row + 0.5) * panel / grid_d
            draw.ellipse(
                [cx - 4, cy - 4, cx + 4, cy + 4],
                fill=CLASS_SLOT + det["class_id"],
                outline=WHITE_SLOT,
            )
        meta.append(
            {
                "grid": grid,
                "stride": stride,
                "offset": offset,
                "label": f"{grid}×{grid} · stride {stride}",
            }
        )
    sheet.putpalette(palette(class_colors))
    return {
        "bytes": _png(sheet),
        "panel": panel,
        "gap": gap,
        "gamma": 0.6,
        "scales": meta,
    }


def iou_matrix(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_colors: tuple[str, ...],
    class_ids: np.ndarray,
    keep: list[int],
) -> dict | None:
    count = len(boxes)
    if count < 2:
        return None
    limit = min(count, 40)
    order = np.argsort(-scores)[:limit]
    boxes = boxes[order]
    class_ids = class_ids[order]
    kept = set(int(k) for k in keep)
    keep_local = {pos for pos, original in enumerate(order.tolist()) if original in kept}

    x1 = boxes[:, 0][:, None]
    y1 = boxes[:, 1][:, None]
    x2 = boxes[:, 2][:, None]
    y2 = boxes[:, 3][:, None]
    inter = np.clip(
        np.minimum(x2, x2.T) - np.maximum(x1, x1.T), 0, None
    ) * np.clip(np.minimum(y2, y2.T) - np.maximum(y1, y1.T), 0, None)
    area = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = area + area.T - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)

    cell = 11
    swatch = 9
    side = limit * cell
    sheet = Image.new("L", (swatch + 1 + side, side), 0)
    sheet.paste(Image.fromarray(_indices(iou), "L").resize((side, side)), (swatch + 1, 0))
    draw = ImageDraw.Draw(sheet)
    for i, class_id in enumerate(class_ids):
        y0 = i * cell
        draw.rectangle(
            [0, y0 + 2, swatch - 1, y0 + cell - 3],
            fill=CLASS_SLOT + int(class_id),
        )
        if i in keep_local:
            draw.rectangle(
                [swatch + 1 + i * cell, y0, swatch + 1 + (i + 1) * cell, y0 + cell],
                outline=WHITE_SLOT,
                width=2,
            )
    sheet.putpalette(palette(class_colors))
    return {
        "bytes": _png(sheet),
        "size": limit,
        "cell": cell,
        "kept": sorted(keep_local),
        "order": [int(v) for v in order.tolist()],
        "class_ids": [int(v) for v in class_ids.tolist()],
    }


def annotated(
    image: Image.Image, detections: list[dict], classes: list[dict], max_side: int = 1280
) -> tuple[bytes, tuple[int, int]]:
    width, height = image.size
    scale = min(1.0, max_side / max(width, height))
    if scale < 1.0:
        image = image.resize(
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            Image.Resampling.BILINEAR,
        )
    base = image.convert("RGB")
    draw = ImageDraw.Draw(base)
    size = max(14, int(round(min(base.size) * 0.028)))
    label_font = font(size, True)
    line = max(2, int(round(min(base.size) * 0.0035)))
    for det in detections:
        x1, y1, x2, y2 = (det["box_xyxy"][i] * scale for i in range(4))
        color = classes[det["class_id"]]["color"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        text = f'{classes[det["class_id"]]["label"]}  {det["confidence"]:.2f}'
        bbox = draw.textbbox((0, 0), text, font=label_font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        pad = 4
        ty = max(0, y1 - text_h - 2 * pad)
        draw.rectangle(
            [x1, ty, x1 + text_w + 2 * pad, ty + text_h + 2 * pad],
            fill=color,
        )
        draw.text((x1 + pad, ty + pad - bbox[1]), text, font=label_font, fill=WHITE)
    return _jpeg(base, 88), base.size


def tensor_grid(tensor: np.ndarray, origin_x: int, origin_y: int, size: int = 12) -> dict:
    crop = tensor[0, :, origin_y : origin_y + size, origin_x : origin_x + size]
    if crop.shape[1] < size or crop.shape[2] < size:
        size = min(crop.shape[1], crop.shape[2])
        crop = tensor[0, :, origin_y : origin_y + size, origin_x : origin_x + size]
    values = np.transpose(crop, (1, 2, 0))
    return {
        "origin": [origin_x, origin_y],
        "size": size,
        "values": np.round(values, 3).tolist(),
    }


def feature_grid(
    feature: np.ndarray,
    channels: int = 8,
    cell: int = 96,
    cols: int = 4,
    gap: int = 6,
    jpeg: bool = False,
) -> dict:
    """Tile the first channels of an activation tensor as viridis maps.

    Each map is stretched to its own min/max, the same convention as the TAM
    digits page, so a weak channel is still legible. The UI labels every tile;
    the PNG itself stays text-free and cheap to encode.
    """
    arr = np.asarray(feature, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"feature must be CxHxW, got {arr.shape}")
    count = max(1, min(channels, arr.shape[0]))
    rows = (count + cols - 1) // cols
    width = cols * cell + max(0, cols - 1) * gap
    height = rows * cell + max(0, rows - 1) * gap
    sheet = Image.new("L", (width, height), 0)
    stats = []
    for index in range(count):
        plane = arr[index]
        low, high = float(plane.min()), float(plane.max())
        norm = (plane - low) / (high - low) if high > low else np.zeros_like(plane)
        indices = np.clip(norm * 239, 0, 239).astype(np.uint8)
        tile = Image.fromarray(indices, "L").resize(
            (cell, cell), Image.Resampling.BILINEAR
        )
        row, col = divmod(index, cols)
        sheet.paste(tile, (col * (cell + gap), row * (cell + gap)))
        stats.append(
            {
                "channel": index,
                "min": round(low, 4),
                "max": round(high, 4),
                "mean": round(float(plane.mean()), 4),
                "std": round(float(plane.std()), 4),
            }
        )
    sheet.putpalette(palette(("#000000",) * 6))
    payload = _jpeg(sheet.convert("RGB"), 88) if jpeg else _png(sheet)
    return {
        "bytes": payload,
        "channels": count,
        "cell": cell,
        "cols": cols,
        "rows": rows,
        "width": width,
        "height": height,
        "stats": stats,
    }


def histogram(values: np.ndarray, bins: int = 24) -> dict:
    data = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    counts, edges = np.histogram(data, bins=bins, range=(0.0, 1.0))
    return {
        "bins": bins,
        "counts": counts.astype(int).tolist(),
        "edges": np.round(edges, 3).tolist(),
        "max": float(data.max()) if data.size else 0.0,
        "mean": float(data.mean()) if data.size else 0.0,
    }
