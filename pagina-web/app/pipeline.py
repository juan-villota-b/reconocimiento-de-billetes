"""Detection pipeline: decode, letterbox, ONNX Runtime, NMS and projection.

The numeric path mirrors scripts/predict_pi.py exactly, including the order of
clip -> NMS, the per-class greedy loop and the letterbox rounding. The only
deliberate differences are EXIF orientation (phone photos) and explicit limits.
Every stage is measured with perf_counter and yields one JSON event so the UI
can show the pipeline filling in as it runs.
"""
from __future__ import annotations

import hashlib
import io
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
from PIL import Image, ImageOps

from . import artifacts, system
from .models import ModelRegistry

DEFAULT_SIZE = 640
PAD = 114
BILINEAR = Image.Resampling.BILINEAR


class PipelineError(RuntimeError):
    def __init__(self, stage: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.status = status


@dataclass
class Letterboxed:
    tensor: np.ndarray
    scale: float
    pad_x: int
    pad_y: int
    resized_w: int
    resized_h: int
    _canvas: Image.Image | None = field(default=None, repr=False, compare=False)

    @property
    def canvas(self) -> Image.Image:
        """RGB canvas for the visual artefacts; built only when rendered."""
        if self._canvas is None:
            array = np.rint(self.tensor[0].transpose(1, 2, 0) * 255.0)
            self._canvas = Image.fromarray(
                array.clip(0, 255).astype(np.uint8), "RGB"
            )
        return self._canvas


@dataclass
class Prepared:
    image: Image.Image
    meta: dict


def sniff_mime(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:2] == b"BM":
        return "image/bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    return "application/octet-stream"


def decode(data: bytes, max_pixels: int, target: int = 0) -> Prepared:
    """Decode to RGB, asking libjpeg for a reduced scale when the model is smaller.

    ``Image.draft`` lets the JPEG decoder skip DCT blocks: a 12 MP photo for a
    384 px model is decoded at 1/8 instead of full size, which is the single
    biggest pre-processing win. It is a no-op for PNG and for images already
    smaller than the target. The numeric result is the same pixels at a scale
    that still covers the letterbox.
    """
    try:
        with Image.open(io.BytesIO(data)) as opened:
            source_format = opened.format or "unknown"
            source_mode = opened.mode
            width, height = opened.size
            frames = getattr(opened, "n_frames", 1)
            if width < 16 or height < 16:
                raise PipelineError("decode", "La imagen es demasiado pequeña.", 422)
            if width * height > max_pixels:
                raise PipelineError(
                    "decode",
                    f"La imagen tiene {width * height:,} píxeles; el límite es {max_pixels:,}.",
                    413,
                )
            exif_orientation = 1
            try:
                exif_orientation = int(opened.getexif().get(0x0112, 1))
            except (ValueError, TypeError, AttributeError):
                exif_orientation = 1
            if target and source_format == "JPEG" and opened.mode in {"RGB", "L"}:
                opened.draft("RGB", (target, target))
            if exif_orientation not in (0, 1):
                image = ImageOps.exif_transpose(opened)
            else:
                image = opened
            image.load()
            alpha = image.mode in {"RGBA", "LA"} or (
                image.mode == "P" and "transparency" in image.info
            )
            if alpha:
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                image = background
            elif image.mode != "RGB":
                image = image.convert("RGB")
    except PipelineError:
        raise
    except Image.DecompressionBombError as exc:
        raise PipelineError("decode", "La imagen excede el límite de píxeles.", 413) from exc
    except Exception as exc:  # noqa: BLE001 - PIL raises several unrelated errors
        raise PipelineError("decode", "No se pudo decodificar la imagen.", 415) from exc
    meta = {
        "format": source_format,
        "source_mode": source_mode,
        "exif_orientation": exif_orientation,
        "size": list(image.size),
        "header_size": [width, height],
        "pixels": image.size[0] * image.size[1],
        "frames": frames,
        "alpha": alpha,
        "decoded_bytes": image.size[0] * image.size[1] * 3,
    }
    return Prepared(image=image, meta=meta)


def letterbox(image: Image.Image, size: int = DEFAULT_SIZE) -> Letterboxed:
    """Resize-and-pad and write the NCHW float tensor without a PIL canvas.

    The previous path built a 640x640 canvas, read it back as float32 and made a
    transposed contiguous copy: three full-size allocations. Here the resized
    pixels are converted once, divided in place and copied into the pre-filled
    tensor. ``np.divide(..., out=...)`` on a contiguous array keeps the values
    bit-identical to ``scripts/predict_pi.py``; the resize filter is the same
    plain bilinear, with no pre-reduction.
    """
    width, height = image.size
    scale = min(size / width, size / height)
    resized_w = max(1, min(size, int(round(width * scale))))
    resized_h = max(1, min(size, int(round(height * scale))))
    if (resized_w, resized_h) != (width, height):
        resized = image.resize((resized_w, resized_h), BILINEAR)
    else:
        resized = image
    array = np.asarray(resized, dtype=np.float32)
    if array.ndim != 3 or array.shape[2] != 3:
        array = np.asarray(resized.convert("RGB"), dtype=np.float32)
    np.divide(array, 255.0, out=array)
    tensor = np.full((1, 3, size, size), PAD / 255.0, dtype=np.float32)
    pad_x = (size - resized_w) // 2
    pad_y = (size - resized_h) // 2
    tensor[0, :, pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = (
        array.transpose(2, 0, 1)
    )
    return Letterboxed(
        tensor=tensor,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        resized_w=resized_w,
        resized_h=resized_h,
    )


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy per-class NMS, identical to scripts/predict_pi.py."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        rest_boxes = boxes[rest]
        area_r = (rest_boxes[:, 2] - rest_boxes[:, 0]) * (
            rest_boxes[:, 3] - rest_boxes[:, 1]
        )
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def _row_stats(matrix: np.ndarray) -> list[dict]:
    stats = []
    for row in matrix:
        stats.append(
            {
                "min": round(float(row.min()), 4),
                "max": round(float(row.max()), 4),
                "mean": round(float(row.mean()), 4),
                "std": round(float(row.std()), 4),
            }
        )
    return stats


def _channel_stats(tensor: np.ndarray) -> list[dict]:
    stats = []
    for channel in range(tensor.shape[1]):
        plane = tensor[0, channel]
        stats.append(
            {
                "min": round(float(plane.min()), 4),
                "max": round(float(plane.max()), 4),
                "mean": round(float(plane.mean()), 4),
                "std": round(float(plane.std()), 4),
            }
        )
    return stats


def _anchor_payload(anchor: int, anchors: int) -> dict:
    grid, stride, row, col, cell_x, cell_y = artifacts.anchor_of(anchor, anchors)
    return {
        "grid": grid,
        "stride": stride,
        "cell": [row, col],
        "cell_center": [cell_x, cell_y],
    }


class Pipeline:
    def __init__(self, registry: ModelRegistry, max_pixels: int, device: dict) -> None:
        self.registry = registry
        self.max_pixels = max_pixels
        self.device = device
        self.classes = registry.classes
        self.class_colors = tuple(c["color"] for c in self.classes)
        self.values = {c["name"]: c["value_cop"] for c in self.classes}

    def stream(
        self,
        data: bytes,
        model_id: str,
        threads: int,
        conf_threshold: float,
        iou_threshold: float,
        sink: Callable[[str, bytes, str], str],
        mime_hint: str = "",
        features: bool = True,
    ) -> Iterator[dict]:
        started = time.perf_counter()
        sample = system.sample()
        artifacts_bytes = 0
        timings: dict[str, float] = {}
        renders: dict[str, float] = {}
        spec = self.registry.specs[model_id]
        size = spec.size
        anchors = spec.anchors

        def stage(
            stage_id: str,
            begin: float,
            payload: dict,
            render_ms: float = 0.0,
            ms: float | None = None,
        ) -> dict:
            value = (
                round((time.perf_counter() - begin) * 1000, 2)
                if ms is None
                else round(ms, 2)
            )
            timings[stage_id] = value
            if render_ms:
                renders[stage_id] = round(render_ms, 2)
            return {
                "event": "stage",
                "id": stage_id,
                "ms": value,
                "render_ms": round(render_ms, 2),
                "data": payload,
            }

        # 1. Receive ---------------------------------------------------------
        begin = time.perf_counter()
        digest = hashlib.sha256(data).hexdigest()
        mime = sniff_mime(data)
        yield stage(
            "receive",
            begin,
            {
                "bytes": len(data),
                "mime": mime,
                "declared_mime": mime_hint or mime,
                "sha256": digest,
            },
        )

        # 2. Decode ----------------------------------------------------------
        begin = time.perf_counter()
        prepared = decode(data, self.max_pixels, target=size)
        image = prepared.image
        width, height = image.size
        yield stage("decode", begin, prepared.meta)

        # 3. Letterbox -------------------------------------------------------
        begin = time.perf_counter()
        boxed = letterbox(image, size)
        render_begin = time.perf_counter()
        compute_ms = (render_begin - begin) * 1000
        preview = artifacts.letterbox_preview(
            boxed.canvas, boxed.pad_x, boxed.pad_y, boxed.resized_w, boxed.resized_h
        )
        render_ms = (time.perf_counter() - render_begin) * 1000
        artifacts_bytes += len(preview)
        url = sink("letterbox.jpg", preview, "image/jpeg")
        yield {
            **stage(
                "letterbox",
                begin,
                {
                    "source_size": [width, height],
                    "scale": round(boxed.scale, 5),
                    "resized": [boxed.resized_w, boxed.resized_h],
                    "padding": [boxed.pad_x, boxed.pad_y],
                    "canvas": [size, size],
                    "fill": PAD,
                    "content_box": [
                        boxed.pad_x,
                        boxed.pad_y,
                        boxed.resized_w,
                        boxed.resized_h,
                    ],
                    "artifact": url,
                },
                render_ms,
                ms=compute_ms,
            )
        }

        # 4. Tensor ----------------------------------------------------------
        begin = time.perf_counter()
        origin_x = min(
            max(0, boxed.pad_x + boxed.resized_w // 2 - 6), size - 12
        )
        origin_y = min(
            max(0, boxed.pad_y + boxed.resized_h // 2 - 6), size - 12
        )
        grid = artifacts.tensor_grid(boxed.tensor, origin_x, origin_y, 12)
        render_begin = time.perf_counter()
        compute_ms = (render_begin - begin) * 1000
        channel_bytes = artifacts.channels(boxed.canvas, size=170)
        render_ms = (time.perf_counter() - render_begin) * 1000
        artifacts_bytes += len(channel_bytes)
        channel_url = sink("channels.jpg", channel_bytes, "image/jpeg")
        yield {
            **stage(
                "tensor",
                begin,
                {
                    "shape": list(boxed.tensor.shape),
                    "dtype": str(boxed.tensor.dtype),
                    "bytes": int(boxed.tensor.nbytes),
                    "contiguous": bool(boxed.tensor.flags["C_CONTIGUOUS"]),
                    "layout": "NCHW",
                    "color": "RGB",
                    "normalization": "pixel / 255.0, sin media ni desviación",
                    "channels": _channel_stats(boxed.tensor),
                    "grid": grid,
                    "artifact": channel_url,
                },
                render_ms,
                ms=compute_ms,
            )
        }

        # 4b. Probe: first layers, only for the visual explanation ------------
        begin = time.perf_counter()
        probe = self.registry.probe
        static = {
            "filters": "static/anatomia/filters.png",
            "weights": "static/anatomia/weights-fp32.png",
            "error": "static/anatomia/weights-error.png",
        }
        if features and probe is not None:
            probe_tensor = (
                boxed.tensor if size == 640 else letterbox(image, 640).tensor
            )
            outputs = probe.run(probe_tensor)
            probe_ms = (time.perf_counter() - begin) * 1000
            render_begin = time.perf_counter()
            probe_stages = []
            for meta, output in zip(probe.stages, outputs):
                grid = artifacts.feature_grid(output, channels=8, jpeg=True)
                payload = grid.pop("bytes")
                artifacts_bytes += len(payload)
                url = sink(f"features-{meta['id']}.jpg", payload, "image/jpeg")
                probe_stages.append(
                    {
                        **{key: value for key, value in meta.items() if key != "tensor"},
                        "artifact": url,
                        "shown": grid["channels"],
                        "stats": grid["stats"],
                    }
                )
            render_ms = (time.perf_counter() - render_begin) * 1000
            yield {
                **stage(
                    "features",
                    begin,
                    {
                        "enabled": True,
                        "probe_ms": round(probe_ms, 2),
                        "input_shape": list(probe_tensor.shape),
                        "stages": probe_stages,
                        **static,
                        "note": "La sonda repite solo las primeras capas a 640; no detecta. Los mapas se estiran a su propio rango.",
                    },
                    render_ms,
                    ms=probe_ms,
                )
            }
        else:
            yield stage(
                "features",
                begin,
                {
                    "enabled": False,
                    "stages": [],
                    "input_shape": None,
                    **static,
                    "note": "Sonda de activaciones desactivada; la detección sigue igual.",
                },
                ms=0,
            )

        # 5. Session ---------------------------------------------------------
        begin = time.perf_counter()
        handle, cached = self.registry.get(model_id, threads)
        warmup = 0.0
        if not cached:
            warmup = self.registry.warmup(handle)
        spec = handle.model
        yield stage(
            "session",
            begin,
            {
                "model": spec.id,
                "label": spec.label,
                "precision": spec.precision,
                "file": spec.file,
                "size_bytes": spec.size_bytes,
                "sha256": spec.sha256,
                "threads": handle.threads,
                "cached": cached,
                "created_ms": round(handle.created_ms, 1),
                "warmup_ms": round(warmup, 1),
                "runs_before": handle.runs,
                "median_ms": round(handle.median_ms(), 1),
                "providers": handle.session.get_providers(),
                "size": size,
                "anchors": anchors,
                "input": {
                    "name": spec.input_name,
                    "shape": list(spec.input_shape),
                    "dtype": "float32",
                },
                "output": {
                    "name": spec.output_name,
                    "shape": list(spec.output_shape),
                    "dtype": "float32",
                },
                "onnxruntime": self.device["onnxruntime"],
            },
        )

        # 6. Inference -------------------------------------------------------
        begin = time.perf_counter()
        output = handle.infer(boxed.tensor)
        inference_ms = (time.perf_counter() - begin) * 1000
        handle.measure(inference_ms)
        if output.shape != spec.output_shape:
            raise PipelineError(
                "inference",
                f"Salida inesperada {output.shape}; se esperaba {spec.output_shape}.",
                500,
            )
        row_labels = ["cx", "cy", "w", "h"] + [c["label"] for c in self.classes]
        best_scores = output[0][4:].max(axis=0)
        score_hist = artifacts.histogram(best_scores)
        render_begin = time.perf_counter()
        strip = artifacts.raw_strip(output, self.class_colors)
        raw_bytes = strip.pop("bytes")
        render_ms = (time.perf_counter() - render_begin) * 1000
        artifacts_bytes += len(raw_bytes)
        raw_url = sink("raw.png", raw_bytes, "image/png")
        yield {
            **stage(
                "inference",
                begin,
                {
                    "shape": list(output.shape),
                    "dtype": str(output.dtype),
                    "bytes": int(output.nbytes),
                    "anchors": anchors,
                    "canvas": size,
                    "rows": row_labels,
                    "row_stats": _row_stats(output[0]),
                    "score_histogram": score_hist,
                    "median_ms": round(handle.median_ms(), 1),
                    "runs": handle.runs,
                    "artifact": raw_url,
                    "strip": strip,
                },
                render_ms,
                ms=inference_ms,
            )
        }

        # 7. Candidates ------------------------------------------------------
        begin = time.perf_counter()
        flat = output[0]  # (10, anchors): 4 box rows + 6 class rows
        scores = flat[4:]
        class_ids = scores.argmax(axis=0)
        confidences = np.take_along_axis(scores, class_ids[None, :], axis=0)[0]
        mask = confidences >= conf_threshold
        candidate_indices = np.flatnonzero(mask)
        truncated = False
        if candidate_indices.size > 3000:
            truncated = True
            keep_top = np.argpartition(-confidences[candidate_indices], 3000)[:3000]
            candidate_indices = np.sort(candidate_indices[keep_top])
            mask = np.zeros(anchors, dtype=bool)
            mask[candidate_indices] = True

        # Box decode and projection only for the anchors above the threshold.
        boxes_cxcywh = flat[:4, candidate_indices].T
        boxes_xyxy = np.empty_like(boxes_cxcywh)
        boxes_xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5
        boxes_xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5
        boxes_xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5
        boxes_xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5
        projected = boxes_xyxy.copy()
        projected[:, [0, 2]] = (projected[:, [0, 2]] - boxed.pad_x) / boxed.scale
        projected[:, [1, 3]] = (projected[:, [1, 3]] - boxed.pad_y) / boxed.scale
        projected[:, [0, 2]] = projected[:, [0, 2]].clip(0, width)
        projected[:, [1, 3]] = projected[:, [1, 3]].clip(0, height)

        cand_scores = confidences[candidate_indices]
        cand_classes = class_ids[candidate_indices]
        per_class_above = Counter(
            self.classes[int(cls)]["label"] for cls in cand_classes
        )
        top_order = np.argsort(-cand_scores)[:12]
        top_candidates = []
        for local in top_order.tolist():
            anchor = int(candidate_indices[local])
            cls = int(cand_classes[local])
            info = _anchor_payload(anchor, anchors)
            top_candidates.append(
                {
                    "anchor": anchor,
                    "class_id": cls,
                    "class_name": self.classes[cls]["name"],
                    "class_label": self.classes[cls]["label"],
                    "confidence": round(float(cand_scores[local]), 4),
                    "xywh": [round(float(v), 1) for v in boxes_cxcywh[local]],
                    **info,
                }
            )
        yield stage(
            "candidates",
            begin,
            {
                "threshold": conf_threshold,
                "anchors": anchors,
                "above": int(mask.sum()),
                "per_class": dict(sorted(per_class_above.items())),
                "top": top_candidates,
                "truncated": truncated,
                "note": "Cada ancla elige su clase con argmax; no hay un segundo clasificador.",
            },
        )

        # 8. NMS -------------------------------------------------------------
        begin = time.perf_counter()
        cand_boxes = projected
        kept_local: list[int] = []
        for cls in np.unique(cand_classes):
            idx = np.nonzero(cand_classes == cls)[0]
            if idx.size == 0:
                continue
            keep = nms(cand_boxes[idx], cand_scores[idx], iou_threshold)
            kept_local.extend(int(idx[k]) for k in keep)
        kept_local_sorted = sorted(set(kept_local))

        detections = []
        for local in kept_local_sorted:
            anchor = int(candidate_indices[local])
            cls = int(cand_classes[local])
            x1, y1, x2, y2 = (float(v) for v in projected[local])
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            info = _anchor_payload(anchor, anchors)
            detections.append(
                {
                    "class_id": cls,
                    "class_name": self.classes[cls]["name"],
                    "class_label": self.classes[cls]["label"],
                    "confidence": round(float(cand_scores[local]), 4),
                    "box_xyxy": [round(v, 1) for v in (x1, y1, x2, y2)],
                    "box_tensor": [
                        round(float(v), 1) for v in boxes_xyxy[local]
                    ],
                    "anchor": anchor,
                    "area_px": round(area, 1),
                    "area_ratio": round(area / (width * height), 5),
                    **info,
                }
            )
        detections.sort(key=lambda d: -d["confidence"])
        compute_ms = (time.perf_counter() - begin) * 1000

        render_begin = time.perf_counter()
        iou_url = None
        iou_payload = None
        iou = artifacts.iou_matrix(
            cand_boxes, cand_scores, self.class_colors, cand_classes, kept_local_sorted
        )
        if iou is not None:
            iou_bytes = iou.pop("bytes")
            artifacts_bytes += len(iou_bytes)
            iou_url = sink("iou.png", iou_bytes, "image/png")
            iou_payload = iou
        grid = artifacts.grids(output, self.class_colors, detections)
        grid_bytes = grid.pop("bytes")
        artifacts_bytes += len(grid_bytes)
        grid_url = sink("grids.png", grid_bytes, "image/png")
        render_ms = (time.perf_counter() - render_begin) * 1000
        per_class_kept = Counter(d["class_label"] for d in detections)
        yield {
            **stage(
                "nms",
                begin,
                {
                    "iou_threshold": iou_threshold,
                    "before": int(mask.sum()),
                    "after": len(detections),
                    "per_class": dict(sorted(per_class_kept.items())),
                    "iou_artifact": iou_url,
                    "iou": iou_payload,
                    "grid_artifact": grid_url,
                    "grid": grid,
                    "kept": [
                        {
                            "class_label": d["class_label"],
                            "confidence": d["confidence"],
                            "anchor": d["anchor"],
                        }
                        for d in detections
                    ],
                },
                render_ms,
                ms=compute_ms,
            )
        }

        # 9. Projection ------------------------------------------------------
        begin = time.perf_counter()
        yield stage(
            "project",
            begin,
            {
                "scale": round(boxed.scale, 5),
                "padding": [boxed.pad_x, boxed.pad_y],
                "canvas": size,
                "image_size": [width, height],
                "formula": "(x - pad) / scale, recortado a [0, ancho] y [0, alto]",
                "order": "proyección y recorte antes de NMS, igual que predict_pi.py",
                "examples": [
                    {
                        "class_label": d["class_label"],
                        "tensor_xyxy": d["box_tensor"],
                        "image_xyxy": d["box_xyxy"],
                    }
                    for d in detections[:3]
                ],
            },
        )

        # 10. Result ---------------------------------------------------------
        begin = time.perf_counter()
        counts = Counter(d["class_label"] for d in detections)
        total_cop = sum(self.values[d["class_name"]] for d in detections)
        low_conf = [d for d in detections if d["confidence"] < 0.5]
        compute_ms = (time.perf_counter() - begin) * 1000
        render_begin = time.perf_counter()
        annotated_bytes, annotated_size = artifacts.annotated(
            image, detections, self.classes
        )
        render_ms = (time.perf_counter() - render_begin) * 1000
        artifacts_bytes += len(annotated_bytes)
        annotated_url = sink("annotated.jpg", annotated_bytes, "image/jpeg")
        yield {
            **stage(
                "result",
                begin,
                {
                    "detections": detections,
                    "counts": dict(sorted(counts.items())),
                    "total_cop": total_cop,
                    "low_confidence": len(low_conf),
                    "annotated": annotated_url,
                    "annotated_size": list(annotated_size),
                    "note": (
                        "Sin detecciones sobre el umbral."
                        if not detections
                        else ""
                    ),
                },
                render_ms,
                ms=compute_ms,
            )
        }

        # 11. System ---------------------------------------------------------
        begin = time.perf_counter()
        telemetry = system.collect(sample, handle.threads)
        telemetry["device"] = self.device
        yield stage("system", begin, telemetry)

        # Done ---------------------------------------------------------------
        total_ms = (time.perf_counter() - started) * 1000
        preprocess_ms = (
            timings.get("decode", 0)
            + timings.get("letterbox", 0)
            + timings.get("tensor", 0)
        )
        postprocess_ms = (
            timings.get("candidates", 0)
            + timings.get("nms", 0)
            + timings.get("project", 0)
            + timings.get("result", 0)
        )
        model_ms = preprocess_ms + timings.get("inference", 0) + postprocess_ms
        probe_ms = timings.get("features", 0.0) if features else 0.0
        render_total = sum(renders.values())
        yield {
            "event": "done",
            "data": {
                "total_ms": round(total_ms, 2),
                "preprocess_ms": round(preprocess_ms, 2),
                "inference_ms": round(timings.get("inference", 0), 2),
                "postprocess_ms": round(postprocess_ms, 2),
                "model_ms": round(model_ms, 2),
                "probe_ms": round(probe_ms, 2),
                "session_ms": round(timings.get("session", 0), 2),
                "render_ms": round(render_total, 2),
                "stages": timings,
                "renders": renders,
                "overhead_ms": round(
                    max(0.0, total_ms - sum(timings.values()) - render_total), 2
                ),
                "fps_model": round(1000 / model_ms, 2) if model_ms else None,
                "fps_total": round(1000 / total_ms, 2) if total_ms else None,
                "artifact_bytes": artifacts_bytes,
                "detections": len(detections),
                "total_cop": total_cop,
            },
        }
