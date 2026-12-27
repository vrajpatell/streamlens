"""Process CPU and memory usage, with graceful degradation when psutil is absent."""

from __future__ import annotations

import os
import sys
import threading
import time
from types import TracebackType
from typing import Any

from streamlens.schemas.records import ResourceUsage

_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _process() -> Any:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process()


def current_memory_mb() -> float | None:
    """Resident set size of this process, or ``None`` if it cannot be determined."""
    process = _process()
    if process is not None:
        return float(process.memory_info().rss) / 2**20
    try:
        with open("/proc/self/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * _PAGE / 2**20
    except (OSError, ValueError, IndexError):
        return None


def gpu_memory_mb() -> float | None:
    """Memory allocated by PyTorch on CUDA, only if the application already uses it."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            return float(torch.cuda.memory_allocated()) / 2**20
    except (AttributeError, RuntimeError):
        pass
    return None


class ResourceSampler:
    """Track process CPU and memory between calls to :meth:`sample`.

    CPU percent is relative to one core, so 250 means two and a half busy cores. As a context
    manager it also samples in the background to catch the memory peak.
    """

    def __init__(self, interval: float = 0.05) -> None:
        self.interval = interval
        self._wall = time.perf_counter()
        self._cpu = time.process_time()
        self._start = (self._wall, self._cpu)
        self._peak: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> ResourceUsage:
        wall, cpu = time.perf_counter(), time.process_time()
        usage = self._usage(wall - self._wall, cpu - self._cpu)
        self._wall, self._cpu = wall, cpu
        return usage

    def overall(self) -> ResourceUsage:
        """Usage since construction instead of since the last sample."""
        return self._usage(
            time.perf_counter() - self._start[0], time.process_time() - self._start[1]
        )

    def _usage(self, wall: float, cpu: float) -> ResourceUsage:
        memory = self._observe_memory()
        return ResourceUsage(
            cpu_percent=100.0 * cpu / wall if wall > 1e-3 else None,
            memory_mb=memory,
            peak_memory_mb=self._peak,
            gpu_memory_mb=gpu_memory_mb(),
        )

    def _observe_memory(self) -> float | None:
        memory = current_memory_mb()
        if memory is not None:
            self._peak = max(self._peak or 0.0, memory)
        return memory

    def __enter__(self) -> ResourceSampler:
        self._thread = threading.Thread(target=self._loop, name="streamlens-sampler", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self._observe_memory()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
