"""Starlette application: pages, NDJSON pipeline, artefacts and telemetry."""
from __future__ import annotations

import json
import logging
import queue
import re
import secrets
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import anyio
from starlette.applications import Starlette
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route
from starlette.staticfiles import StaticFiles

from . import system
from .config import Settings
from .models import ModelRegistry, ModelError, device_info, resolve_threads
from .pipeline import Pipeline, PipelineError

log = logging.getLogger("billetes")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

SETTINGS = Settings.from_env()
DEVICE = device_info(SETTINGS.device_label)
CARD = json.loads(SETTINGS.card_path.read_text())
ARM = DEVICE["machine"] in {"aarch64", "arm64"}
DEFAULT_MODEL = CARD.get("defaults", {}).get("arm" if ARM else "x86", "fp32")
if DEFAULT_MODEL not in CARD["models"]:
    DEFAULT_MODEL = next(iter(CARD["models"]))
DEFAULT_THREADS = resolve_threads(SETTINGS.threads, DEVICE["cpu_limit"])

try:
    REGISTRY = ModelRegistry(
        SETTINGS.card_path,
        SETTINGS.models_dir,
        DEFAULT_THREADS,
        verify_hashes=SETTINGS.verify_hashes,
        anatomy_path=SETTINGS.root / "app" / "static" / "anatomia" / "anatomia.json",
    )
except ModelError as exc:  # pragma: no cover - startup failure is fatal
    log.error("model registry: %s", exc)
    raise

PIPELINE = Pipeline(REGISTRY, SETTINGS.max_pixels, DEVICE)
SAMPLES = json.loads((SETTINGS.samples_dir / "samples.json").read_text())
SAMPLES_BY_ID = {sample["id"]: sample for sample in SAMPLES["samples"]}

RUN_RE = re.compile(r"^[A-Za-z0-9_-]{8,32}$")
ARTIFACT_RE = re.compile(r"^[a-z0-9_-]{1,40}\.(png|jpg)$")
INFERENCE_GATE = threading.BoundedSemaphore(1)
INFERENCE_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
STARTED = time.time()


class RunCache:
    """Bounded, thread-safe store for the artefacts of the last few runs."""

    def __init__(self, max_runs: int, ttl_s: float) -> None:
        self.max_runs = max(1, max_runs)
        self.ttl_s = max(10.0, ttl_s)
        self._lock = threading.Lock()
        self._runs: OrderedDict[str, tuple[float, dict[str, tuple[bytes, str]]]] = (
            OrderedDict()
        )

    def _prune(self) -> None:
        now = time.time()
        for run_id, (created, _) in list(self._runs.items()):
            if now - created > self.ttl_s:
                self._runs.pop(run_id, None)
        while len(self._runs) > self.max_runs:
            self._runs.popitem(last=False)

    def create(self) -> str:
        run_id = secrets.token_urlsafe(9)
        with self._lock:
            self._prune()
            self._runs[run_id] = (time.time(), {})
            self._runs.move_to_end(run_id)
        return run_id

    def put(self, run_id: str, name: str, data: bytes, content_type: str) -> None:
        if not ARTIFACT_RE.match(name):
            raise ValueError(f"invalid artifact name: {name}")
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return
            entry[1][name] = (data, content_type)

    def get(self, run_id: str, name: str) -> tuple[bytes, str] | None:
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return None
            if time.time() - entry[0] > self.ttl_s:
                self._runs.pop(run_id, None)
                return None
            self._runs.move_to_end(run_id)
            return entry[1].get(name)


CACHE = RunCache(SETTINGS.run_cache, SETTINGS.run_ttl)


def _json_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def _meta_payload() -> dict:
    samples = [
        {
            "id": sample["id"],
            "file": sample["file"],
            "caption": sample["caption"],
            "short": sample.get("short", sample["caption"]),
            "size": sample["size"],
            "split": sample["split"],
            "boxes": sample["boxes"],
        }
        for sample in SAMPLES["samples"]
    ]
    return {
        "version": SETTINGS.version,
        "device": DEVICE,
        "defaults": {
            "model": DEFAULT_MODEL,
            "threads": DEFAULT_THREADS,
            "conf": 0.25,
            "iou": 0.45,
        },
        "limits": {
            "max_upload_bytes": SETTINGS.max_upload,
            "max_pixels": SETTINGS.max_pixels,
            "cpu_limit": DEVICE["cpu_limit"],
            "run_ttl_s": SETTINGS.run_ttl,
        },
        "models": CARD["models"],
        "classes": CARD["classes"],
        "metrics": CARD["metrics"],
        "bench_pi": CARD["bench_pi"],
        "bench_dev_pc": CARD["bench_dev_pc"],
        "training": CARD["meta"]["training"],
        "limitations": CARD["limitations"],
        "optimization": CARD.get("optimization"),
        "samples": samples,
        "anatomy": {
            "available": REGISTRY.probe is not None,
            "stages": (
                [
                    {
                        "id": stage["id"],
                        "label": stage["label"],
                        "shape": stage["shape"],
                    }
                    for stage in REGISTRY.probe.stages
                ]
                if REGISTRY.probe
                else []
            ),
        },
    }


async def page_index(request):
    return FileResponse(
        SETTINGS.root / "app" / "static" / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


async def page_model(request):
    return FileResponse(
        SETTINGS.root / "app" / "static" / "modelo.html",
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


async def page_anatomy(request):
    return FileResponse(
        SETTINGS.root / "app" / "static" / "anatomia.html",
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


async def api_meta(request):
    return JSONResponse(_meta_payload(), headers={"Cache-Control": "no-cache"})


async def api_system(request):
    payload = system.snapshot(DEFAULT_THREADS)
    payload["device"] = DEVICE
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


async def health(request):
    return JSONResponse(
        {
            "status": "ok",
            "version": SETTINGS.version,
            "device": DEVICE,
            "default_model": DEFAULT_MODEL,
            "threads": DEFAULT_THREADS,
            "loaded": REGISTRY.preload_status(),
            "uptime_s": round(time.time() - STARTED, 1),
        },
        headers={"Cache-Control": "no-store"},
    )


async def api_sample(request):
    name = request.path_params["name"]
    candidate = next(
        (sample for sample in SAMPLES["samples"] if sample["file"] == name), None
    )
    if candidate is None:
        raise HTTPException(status_code=404, detail="sample not found")
    path = SETTINGS.samples_dir / candidate["file"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="sample not found")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


async def api_artifact(request):
    run_id = request.path_params["run_id"]
    name = request.path_params["name"]
    if not RUN_RE.match(run_id) or not ARTIFACT_RE.match(name):
        raise HTTPException(status_code=404, detail="artifact not found")
    found = CACHE.get(run_id, name)
    if found is None:
        raise HTTPException(status_code=404, detail="artifact not found")
    data, content_type = found
    return Response(
        data,
        media_type=content_type,
        headers={"Cache-Control": "private, max-age=300"},
    )


def _parse_float(raw: str | None, default: float, low: float, high: float) -> float:
    try:
        value = float(raw) if raw is not None else default
    except ValueError:
        return default
    return max(low, min(high, value))


def _parse_int(raw: str | None, default: int) -> int:
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


async def _read_body(request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared:
        try:
            if int(declared) > limit:
                raise HTTPException(status_code=413, detail="Archivo demasiado grande.")
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail="Archivo demasiado grande.")
        chunks.append(chunk)
    return b"".join(chunks)


def _run_log(summary: dict, run_id: str, model_id: str, threads: int, size: int) -> None:
    log.info(
        "run=%s model=%s threads=%d bytes=%d total=%.0fms infer=%.0fms det=%d cop=%d",
        run_id,
        model_id,
        threads,
        size,
        summary.get("total_ms", 0.0),
        summary.get("inference_ms", 0.0),
        summary.get("detections", 0),
        summary.get("total_cop", 0),
    )


async def api_analyze(request):
    model_id = request.query_params.get("model", DEFAULT_MODEL)
    if model_id not in CARD["models"]:
        return JSONResponse({"error": "Modelo desconocido."}, status_code=400)
    conf = _parse_float(request.query_params.get("conf"), 0.25, 0.01, 0.99)
    iou = _parse_float(request.query_params.get("iou"), 0.45, 0.05, 0.95)
    features = request.query_params.get("features", "1") not in {"0", "false", "no"}
    threads = resolve_threads(
        _parse_int(request.query_params.get("threads"), DEFAULT_THREADS),
        DEVICE["cpu_limit"],
    )
    sample_id = request.query_params.get("sample")
    if sample_id:
        sample = SAMPLES_BY_ID.get(sample_id)
        if sample is None:
            return JSONResponse({"error": "Muestra desconocida."}, status_code=404)
        path = SETTINGS.samples_dir / sample["file"]
        if not path.exists():
            return JSONResponse({"error": "Muestra no disponible."}, status_code=404)
        data = path.read_bytes()
        mime_hint = "image/jpeg"
    else:
        try:
            data = await _read_body(request, SETTINGS.max_upload)
        except HTTPException as exc:
            return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
        mime_hint = request.headers.get("content-type", "").split(";")[0]
        if not data:
            return JSONResponse({"error": "No se recibió ninguna imagen."}, status_code=400)

    if not INFERENCE_GATE.acquire(blocking=False):
        return JSONResponse(
            {"error": "Otra inferencia está en curso. Intenta de nuevo."},
            status_code=429,
            headers={"Retry-After": "1"},
        )

    try:
        run_id = CACHE.create()
    except Exception:
        INFERENCE_GATE.release()
        raise

    def sink(name: str, payload: bytes, content_type: str) -> str:
        CACHE.put(run_id, name, payload, content_type)
        return f"api/run/{run_id}/{name}"

    channel: queue.Queue = queue.Queue()

    def job() -> None:
        """Runs to completion even if the browser disconnects, then releases."""
        summary: dict = {}
        try:
            channel.put(
                {
                    "event": "hello",
                    "data": {
                        "run_id": run_id,
                        "model": model_id,
                        "threads": threads,
                        "device": DEVICE,
                        "conf": conf,
                        "iou": iou,
                        "sample": sample_id,
                        "image_bytes": len(data),
                    },
                }
            )
            for event in PIPELINE.stream(
                data, model_id, threads, conf, iou, sink, mime_hint, features
            ):
                if event.get("event") == "done":
                    summary = event.get("data", {})
                channel.put(event)
        except PipelineError as exc:
            log.warning("run=%s stage=%s error=%s", run_id, exc.stage, exc.message)
            channel.put(
                {
                    "event": "error",
                    "stage": exc.stage,
                    "status": exc.status,
                    "message": exc.message,
                }
            )
        except Exception as exc:  # noqa: BLE001 - the client gets a safe message
            log.exception("run=%s internal error", run_id)
            channel.put(
                {
                    "event": "error",
                    "stage": "internal",
                    "status": 500,
                    "message": "Error interno del laboratorio.",
                }
            )
        finally:
            INFERENCE_GATE.release()
            _run_log(summary, run_id, model_id, threads, len(data))
            channel.put(None)

    try:
        INFERENCE_POOL.submit(job)
    except Exception:
        INFERENCE_GATE.release()
        raise

    async def stream():
        while True:
            event = await anyio.to_thread.run_sync(channel.get)
            if event is None:
                break
            yield _json_bytes(event)

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "Content-Encoding": "identity",
        },
    )


class SecurityHeaders:
    """Pure ASGI middleware: no body buffering, works with streams."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("Referrer-Policy", "no-referrer")
                headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault(
                    "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
                )
                headers.setdefault(
                    "Content-Security-Policy",
                    "default-src 'self'; img-src 'self' data: blob:; "
                    "style-src 'self'; script-src 'self'; font-src 'self'; "
                    "connect-src 'self'; base-uri 'none'; form-action 'self'; "
                    "frame-ancestors 'none'",
                )
                if scope["path"].startswith("/static/"):
                    headers.setdefault("Cache-Control", "public, max-age=3600")
            await send(message)

        return await self.app(scope, receive, send_wrapper)


async def not_found(request, exc):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"error": "No encontrado."}, status_code=404)
    return PlainTextResponse("No encontrado.", status_code=404)


async def server_error(request, exc):
    log.exception("unhandled error", exc_info=exc)
    if request.url.path.startswith("/api/"):
        return JSONResponse({"error": "Error interno."}, status_code=500)
    return PlainTextResponse("Error interno.", status_code=500)


@asynccontextmanager
async def lifespan(app):
    log.info(
        "ready version=%s device=%s model=%s threads=%d cpu_limit=%d",
        SETTINGS.version,
        DEVICE["label"],
        DEFAULT_MODEL,
        DEFAULT_THREADS,
        DEVICE["cpu_limit"],
    )
    yield


routes = [
    Route("/", page_index),
    Route("/anatomia", page_anatomy),
    Route("/modelo", page_model),
    Route("/health", health),
    Route("/api/meta", api_meta),
    Route("/api/system", api_system),
    Route("/api/analyze", api_analyze, methods=["POST"]),
    Route("/api/samples/{name}", api_sample),
    Route("/api/run/{run_id}/{name}", api_artifact),
]

app = Starlette(
    routes=routes,
    exception_handlers={404: not_found, 500: server_error},
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=SETTINGS.root / "app" / "static"), name="static")
app.add_middleware(SecurityHeaders)
