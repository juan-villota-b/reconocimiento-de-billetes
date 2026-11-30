"""ONNX Runtime session registry.

Three models live side by side: the FP32 640 reference, the INT8 384 optimized
export and the INT8 640 comparison. Sessions are expensive to create (118 ms for
FP32, 443 ms for INT8 on the Orange Pi), so the two that fit in 384 MB are
preloaded and kept in a tiny LRU. Each session owns its weights and arenas; a
third one evicts the least recently used.
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

log = logging.getLogger("billetes.models")


class ModelError(RuntimeError):
    """A model file or session is unusable."""


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    file: str
    path: Path
    size_bytes: int
    sha256: str
    precision: str
    input_name: str
    input_shape: tuple[int, ...]
    output_name: str
    output_shape: tuple[int, ...]
    classes: list[dict]
    meta: dict

    @property
    def size(self) -> int:
        """Square input side in pixels (640 or 384)."""
        return int(self.input_shape[2])

    @property
    def anchors(self) -> int:
        """Output anchors: 8400 at 640, 3024 at 384."""
        return int(self.output_shape[2])

    @property
    def preload(self) -> bool:
        return bool(self.meta.get("preload", True))


@dataclass
class SessionHandle:
    model: ModelSpec
    session: ort.InferenceSession
    threads: int
    created_ms: float
    created_at: float
    runs: int = 0
    last_ms: float = 0.0
    history_ms: list[float] = field(default_factory=list)
    _binding: ort.IOBinding | None = field(default=None, repr=False)
    _output: np.ndarray | None = field(default=None, repr=False)

    @property
    def key(self) -> tuple[str, int]:
        return (self.model.id, self.threads)

    def measure(self, ms: float) -> None:
        self.runs += 1
        self.last_ms = ms
        self.history_ms.append(ms)
        if len(self.history_ms) > 40:
            del self.history_ms[: len(self.history_ms) - 40]

    def median_ms(self) -> float:
        if not self.history_ms:
            return 0.0
        return float(np.median(self.history_ms))

    def _start_binding(self) -> ort.IOBinding:
        """Bind one reusable output buffer; ORT writes into it in place."""
        output = np.empty(self.model.output_shape, dtype=np.float32)
        binding = self.session.io_binding()
        binding.bind_ortvalue_output(
            self.model.output_name, ort.OrtValue.ortvalue_from_numpy(output)
        )
        self._output = output
        self._binding = binding
        return binding

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        """Run one inference without copying the input or allocating the output.

        ``session.run`` copies the feed into ORT's own tensor and allocates a new
        output on every call. On the Pi that is ~13 % of the FP32 latency, so the
        tensor is wrapped as an OrtValue (zero copy) and the output buffer is
        reused. The caller must not keep the returned array across runs.
        """
        if tensor.dtype != np.float32 or tensor.shape != self.model.input_shape:
            raise ModelError(
                f"{self.model.file}: input {tensor.shape} {tensor.dtype} "
                f"!= {self.model.input_shape} float32"
            )
        if not tensor.flags["C_CONTIGUOUS"]:
            tensor = np.ascontiguousarray(tensor)
        binding = self._binding if self._binding is not None else self._start_binding()
        binding.bind_ortvalue_input(
            self.model.input_name, ort.OrtValue.ortvalue_from_numpy(tensor)
        )
        binding.synchronize_inputs()
        self.session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return self._output



def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_card(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelError(f"cannot read model card {path}: {exc}") from exc


def build_specs(card: dict, models_dir: Path) -> dict[str, ModelSpec]:
    classes = card["classes"]
    specs: dict[str, ModelSpec] = {}
    for model_id, entry in card["models"].items():
        path = models_dir / entry["file"]
        if not path.exists():
            raise ModelError(f"missing model file: {path}")
        size = path.stat().st_size
        if size != entry["size_bytes"]:
            raise ModelError(
                f"{path.name}: size {size} != card {entry['size_bytes']}"
            )
        input_shape = tuple(entry["input"]["shape"])
        output_shape = tuple(entry["output"]["shape"])
        if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[1] != 3:
            raise ModelError(f"{path.name}: input {input_shape} is not [1, 3, S, S]")
        if input_shape[2] != input_shape[3]:
            raise ModelError(f"{path.name}: input {input_shape} is not square")
        if output_shape[0] != 1 or output_shape[1] != 4 + len(classes):
            raise ModelError(
                f"{path.name}: output {output_shape} does not match "
                f"4 + {len(classes)} classes"
            )
        grid = input_shape[2] // 64
        if input_shape[2] % 64 or output_shape[2] != 84 * grid * grid:
            raise ModelError(
                f"{path.name}: output {output_shape} != 84 * {grid}² anchors"
            )
        specs[model_id] = ModelSpec(
            id=model_id,
            label=entry["label"],
            file=entry["file"],
            path=path,
            size_bytes=size,
            sha256=entry["sha256"],
            precision=entry["precision"],
            input_name=entry["input"]["name"],
            input_shape=input_shape,
            output_name=entry["output"]["name"],
            output_shape=output_shape,
            classes=classes,
            meta=entry,
        )
    if not specs:
        raise ModelError("model card has no models")
    return specs


@dataclass
class ProbeHandle:
    """The truncated first-layers model used only for activation visuals."""

    session: ort.InferenceSession
    file: str
    size_bytes: int
    input_name: str
    outputs: list[str]
    stages: list[dict]
    threads: int
    created_ms: float

    def run(self, tensor: np.ndarray) -> list[np.ndarray]:
        return self.session.run(self.outputs, {self.input_name: tensor})


class ModelRegistry:
    def __init__(
        self,
        card_path: Path,
        models_dir: Path,
        threads: int,
        max_sessions: int = 2,
        verify_hashes: bool = True,
        preload: bool = True,
        anatomy_path: Path | None = None,
    ) -> None:
        self.card_path = card_path
        self.models_dir = models_dir
        self.card = load_card(card_path)
        self.specs = build_specs(self.card, models_dir)
        self.classes = self.card["classes"]
        self.default_threads = max(1, threads)
        self.max_sessions = max(1, max_sessions)
        self.verify_hashes = verify_hashes
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, int], SessionHandle] = OrderedDict()
        self._creation_ms: dict[str, float] = {}
        self.warmup_ms: dict[str, float] = {}
        self.anatomy: dict | None = None
        self.probe: ProbeHandle | None = None

        if verify_hashes:
            for spec in self.specs.values():
                started = time.perf_counter()
                digest = sha256_file(spec.path)
                if digest != spec.sha256:
                    raise ModelError(f"{spec.file}: sha256 mismatch")
                log.info("verified %s in %.0f ms", spec.file, (time.perf_counter() - started) * 1000)

        if preload:
            self.preload()

        if anatomy_path is not None and anatomy_path.exists():
            try:
                self.anatomy = json.loads(anatomy_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("anatomy metadata unavailable: %s", exc)
                self.anatomy = None
            if self.anatomy:
                self._load_probe()

    def preload(self) -> list[str]:
        """Create and warm the models whose card entry says ``preload: true``."""
        loaded: list[str] = []
        for spec in self.specs.values():
            if not spec.preload:
                continue
            handle, cached = self.get(spec.id, self.default_threads)
            if not cached:
                self.warmup(handle)
            loaded.append(spec.id)
        return loaded

    def _load_probe(self) -> None:
        info = (self.anatomy or {}).get("probe") or {}
        name = info.get("file")
        if not name:
            return
        path = self.models_dir / name
        if not path.exists():
            log.warning("probe model missing: %s", path)
            return
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.default_threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        started = time.perf_counter()
        try:
            session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("probe session failed: %s", exc)
            return
        created_ms = (time.perf_counter() - started) * 1000
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].name != info.get("input", "images")
            or tuple(inputs[0].shape) != (1, 3, 640, 640)
        ):
            log.warning("probe input mismatch: %s", inputs[0].shape)
            return
        names = [item.name for item in outputs]
        expected = list(info.get("outputs", []))
        if names != expected:
            log.warning("probe outputs mismatch: %s != %s", names, expected)
            return
        self.probe = ProbeHandle(
            session=session,
            file=name,
            size_bytes=path.stat().st_size,
            input_name=inputs[0].name,
            outputs=names,
            stages=list(info.get("stages", [])),
            threads=self.default_threads,
            created_ms=created_ms,
        )
        try:
            blank = np.full((1, 3, 640, 640), 114 / 255.0, dtype=np.float32)
            self.probe.run(blank)
        except Exception as exc:  # noqa: BLE001
            log.warning("probe warmup failed: %s", exc)
        log.info(
            "probe %s threads=%d created in %.0f ms outputs=%d",
            name,
            self.default_threads,
            created_ms,
            len(names),
        )

    def _create(self, spec: ModelSpec, threads: int) -> SessionHandle:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_mem_pattern = True
        options.enable_cpu_mem_arena = True
        options.enable_profiling = False
        options.log_severity_level = 3
        started = time.perf_counter()
        try:
            session = ort.InferenceSession(
                str(spec.path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as a model error
            raise ModelError(f"cannot create session for {spec.file}: {exc}") from exc
        created_ms = (time.perf_counter() - started) * 1000
        self._validate_session(spec, session)
        handle = SessionHandle(
            model=spec,
            session=session,
            threads=threads,
            created_ms=created_ms,
            created_at=time.time(),
        )
        self._creation_ms[f"{spec.id}:{threads}"] = created_ms
        log.info(
            "session %s threads=%d created in %.0f ms",
            spec.id,
            threads,
            created_ms,
        )
        return handle

    @staticmethod
    def _validate_session(spec: ModelSpec, session: ort.InferenceSession) -> None:
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ModelError(f"{spec.file}: expected one input and one output")
        got_in = tuple(inputs[0].shape)
        got_out = tuple(outputs[0].shape)
        if got_in != spec.input_shape:
            raise ModelError(f"{spec.file}: input {got_in} != card {spec.input_shape}")
        if got_out != spec.output_shape:
            raise ModelError(f"{spec.file}: output {got_out} != card {spec.output_shape}")
        if inputs[0].name != spec.input_name:
            raise ModelError(f"{spec.file}: input name {inputs[0].name} != {spec.input_name}")
        if outputs[0].name != spec.output_name:
            raise ModelError(f"{spec.file}: output name {outputs[0].name} != {spec.output_name}")

    def get(self, model_id: str, threads: int) -> tuple[SessionHandle, bool]:
        if model_id not in self.specs:
            raise ModelError(f"unknown model: {model_id}")
        threads = max(1, min(int(threads), 64))
        key = (model_id, threads)
        with self._lock:
            handle = self._cache.get(key)
            if handle is not None:
                self._cache.move_to_end(key)
                return handle, True
            if len(self._cache) >= self.max_sessions:
                evicted, _ = self._cache.popitem(last=False)
                log.info("evicted session %s", evicted)
            handle = self._create(self.specs[model_id], threads)
            self._cache[key] = handle
            return handle, False

    def warmup(self, handle: SessionHandle) -> float:
        blank = np.full(handle.model.input_shape, 114 / 255.0, dtype=np.float32)
        started = time.perf_counter()
        handle.infer(blank)
        ms = (time.perf_counter() - started) * 1000
        self.warmup_ms[handle.model.id] = ms
        return ms

    def preload_status(self) -> dict:
        with self._lock:
            return {
                "loaded": [
                    {
                        "model": handle.model.id,
                        "threads": handle.threads,
                        "created_ms": round(handle.created_ms, 1),
                        "runs": handle.runs,
                        "median_ms": round(handle.median_ms(), 1),
                    }
                    for handle in self._cache.values()
                ],
                "max_sessions": self.max_sessions,
                "creation_ms": {k: round(v, 1) for k, v in self._creation_ms.items()},
                "warmup_ms": {k: round(v, 1) for k, v in self.warmup_ms.items()},
                "probe": (
                    {
                        "file": self.probe.file,
                        "size_bytes": self.probe.size_bytes,
                        "threads": self.probe.threads,
                        "created_ms": round(self.probe.created_ms, 1),
                        "outputs": len(self.probe.outputs),
                    }
                    if self.probe
                    else None
                ),
            }

    def describe(self, model_id: str) -> dict:
        spec = self.specs[model_id]
        return {
            "id": spec.id,
            "label": spec.label,
            "file": spec.file,
            "precision": spec.precision,
            "size_bytes": spec.size_bytes,
            "sha256": spec.sha256,
            "input": {
                "name": spec.input_name,
                "shape": list(spec.input_shape),
            },
            "output": {
                "name": spec.output_name,
                "shape": list(spec.output_shape),
            },
            "meta": spec.meta,
        }


def resolve_threads(requested: int, limit: int) -> int:
    """Clamp a request to the CPU budget the container actually has."""
    return max(1, min(int(requested), max(1, int(limit))))


def cpu_limit() -> int:
    """Best-effort CPU budget: cgroup quota, else visible cores."""
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if raw and raw[0] != "max":
            quota, period = float(raw[0]), float(raw[1])
            if quota > 0 and period > 0:
                return max(1, int(round(quota / period)))
    except (OSError, ValueError, IndexError):
        pass
    return max(1, len(__import__("os").sched_getaffinity(0)))


def device_info(device_label: str) -> dict:
    machine = platform.machine()
    label = device_label.strip()
    if not label:
        label = "Orange Pi 4A" if machine in {"aarch64", "arm64"} else f"PC · {machine}"
    return {
        "label": label,
        "machine": machine,
        "system": platform.system(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
        "cpu_count": len(__import__("os").sched_getaffinity(0)),
        "cpu_limit": cpu_limit(),
    }
