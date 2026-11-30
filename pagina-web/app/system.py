"""Container and board telemetry with no third-party dependency.

Inside the container the cgroup v2 files describe the quota and the current
memory, /proc describes the process and the load, and two optional read-only
mounts expose the SoC temperature and the CPU frequency. Every probe degrades
to None instead of failing the request.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

CGROUP = Path(os.environ.get("CGROUP_DIR", "/sys/fs/cgroup"))
THERMAL = [
    Path(os.environ.get("THERMAL_PATH", "/host/thermal/thermal_zone0/temp")),
    Path("/sys/class/thermal/thermal_zone0/temp"),
]
CPUFREQ = [
    Path(os.environ.get("CPUFREQ_DIR", "/host/cpu")),
    Path("/sys/devices/system/cpu"),
]


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    raw = _read(path)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _first(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def proc_cpu_usec() -> int | None:
    """Process CPU time from /proc/self/stat.

    The cgroup CPU counter is only meaningful inside a container; on the dev
    PC it reads the root cgroup and reports the whole machine. The process
    counter is correct in both places.
    """
    raw = _read(Path("/proc/self/stat"))
    if not raw or ")" not in raw:
        return None
    fields = raw.rsplit(")", 1)[1].split()
    try:
        ticks = int(fields[11]) + int(fields[12])
        return int(ticks * 1_000_000 / os.sysconf("SC_CLK_TCK"))
    except (IndexError, ValueError, OSError):
        return None


def cpu_quota() -> float | None:
    raw = _read(CGROUP / "cpu.max")
    if not raw:
        return None
    parts = raw.split()
    if len(parts) != 2 or parts[0] == "max":
        return None
    try:
        quota, period = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    if period <= 0:
        return None
    return round(quota / period, 2)


def memory() -> tuple[float | None, float | None]:
    current = _read_int(CGROUP / "memory.current")
    maximum = _read_int(CGROUP / "memory.max")
    cur = round(current / 1e6, 1) if current is not None else None
    lim = round(maximum / 1e6, 1) if maximum is not None and maximum > 0 else None
    return cur, lim


def rss() -> tuple[float | None, float | None, int | None]:
    raw = _read(Path("/proc/self/status"))
    if not raw:
        return None, None, None
    values: dict[str, int] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key in {"VmRSS", "VmHWM", "Threads"}:
            try:
                values[key] = int(value.split()[0])
            except (IndexError, ValueError):
                continue
    rss_mb = round(values["VmRSS"] / 1024, 1) if "VmRSS" in values else None
    peak_mb = round(values["VmHWM"] / 1024, 1) if "VmHWM" in values else None
    return rss_mb, peak_mb, values.get("Threads")


def load() -> list[float] | None:
    raw = _read(Path("/proc/loadavg"))
    if not raw:
        return None
    try:
        return [float(v) for v in raw.split()[:3]]
    except ValueError:
        return None


def uptime() -> float | None:
    raw = _read(Path("/proc/uptime"))
    if not raw:
        return None
    try:
        return round(float(raw.split()[0]), 0)
    except (IndexError, ValueError):
        return None


def temperature() -> float | None:
    path = _first(THERMAL)
    if path is None:
        return None
    raw = _read_int(path)
    if raw is None:
        return None
    value = raw / 1000 if raw > 1000 else raw
    return round(value, 1)


def frequency() -> dict[str, int | None]:
    root = _first(CPUFREQ)
    out: dict[str, int | None] = {"little": None, "big": None}
    if root is None:
        return out
    for key, cpu in (("little", "cpu0"), ("big", "cpu4")):
        raw = _read_int(root / cpu / "cpufreq" / "scaling_cur_freq")
        if raw:
            out[key] = int(round(raw / 1000))
    return out


@dataclass(frozen=True)
class Sample:
    wall: float
    cpu_usec: int | None


def sample() -> Sample:
    return Sample(wall=time.perf_counter(), cpu_usec=proc_cpu_usec())


def collect(start: Sample, threads: int) -> dict:
    end = time.perf_counter()
    cur_mem, max_mem = memory()
    rss_mb, peak_mb, proc_threads = rss()
    cpu_pct = None
    if start.cpu_usec is not None:
        used = proc_cpu_usec()
        if used is not None:
            wall_us = (end - start.wall) * 1e6
            if wall_us > 0:
                cpu_pct = round((used - start.cpu_usec) / wall_us * 100, 1)
    return {
        "cpu_pct": cpu_pct,
        "cpu_quota": cpu_quota(),
        "cpu_count": len(os.sched_getaffinity(0)),
        "rss_mb": rss_mb,
        "rss_peak_mb": peak_mb,
        "cgroup_current_mb": cur_mem,
        "cgroup_max_mb": max_mem,
        "process_threads": proc_threads,
        "ort_threads": threads,
        "load": load(),
        "uptime_s": uptime(),
        "temp_c": temperature(),
        "freq_mhz": frequency(),
        "wall_ms": round((end - start.wall) * 1000, 1),
    }


def snapshot(threads: int) -> dict:
    """Cheap idle snapshot for the header gauges."""
    cur_mem, max_mem = memory()
    rss_mb, peak_mb, proc_threads = rss()
    return {
        "rss_mb": rss_mb,
        "rss_peak_mb": peak_mb,
        "cgroup_current_mb": cur_mem,
        "cgroup_max_mb": max_mem,
        "process_threads": proc_threads,
        "ort_threads": threads,
        "cpu_quota": cpu_quota(),
        "cpu_count": len(os.sched_getaffinity(0)),
        "load": load(),
        "uptime_s": uptime(),
        "temp_c": temperature(),
        "freq_mhz": frequency(),
    }
