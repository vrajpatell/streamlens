"""Live metrics for one session, computed from bounded windows."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from streamlens.profiling.resources import ResourceSampler
from streamlens.profiling.stats import summarize
from streamlens.runtime.engine import EventSink, ItemResult, StreamSession, WorkItem
from streamlens.schemas.records import MetricsSnapshot, ResourceUsage, Timing
from streamlens.utils import now

if TYPE_CHECKING:
    from streamlens.plugins import Metric

logger = logging.getLogger("streamlens.profiling")
_FPS_WINDOW = 3.0


class MetricsCollector(EventSink):
    """Attach to a session to measure it. Memory use is bounded by ``metrics_window``.

    Reads are safe from any thread.
    """

    def __init__(self, custom: Mapping[str, Metric] | None = None) -> None:
        self._custom = dict(custom or {})
        self._lock = threading.Lock()
        self._window = 2048
        self._series: dict[str, deque[float]] = {}
        self._completions: deque[float] = deque(maxlen=4096)
        self._session: StreamSession | None = None
        self._resources = ResourceSampler()
        self._tokens = 0
        self._token_seconds = 0.0
        self._closed_elapsed: float | None = None

    async def on_start(self, session: StreamSession) -> None:
        self._session = session
        self._window = session.config.metrics_window
        self._resources = ResourceSampler()

    async def on_result(self, item: WorkItem, result: ItemResult) -> None:
        for name, metric in list(self._custom.items()):
            try:
                metric.update(item.value, result.output, item.label)
            except Exception:
                logger.exception("Metric '%s' failed and was disabled for this session.", name)
                del self._custom[name]
        with self._lock:
            self._completions.append(now())
            if result.status != "ok":
                return
            self._add_timing(result.timing)
            first = result.timing.first_output_ms
            if first is not None and result.chunks > 1:
                # Decode rate excludes the wait for the first chunk.
                started = result.timing.queue_ms + first
                self._tokens += result.chunks - 1
                self._token_seconds += max(0.0, result.timing.total_ms - started) / 1000.0

    async def on_close(self, session: StreamSession) -> None:
        self._closed_elapsed = session.elapsed

    def add(self, name: str, value_ms: float) -> None:
        """Record a transport-level duration such as serialization or round-trip time."""
        with self._lock:
            self._append(name, value_ms)

    def _add_timing(self, timing: Timing) -> None:
        self._append("total", timing.total_ms)
        self._append("processing", timing.processing_ms)
        self._append("queue", timing.queue_ms)
        self._append("preprocess", timing.preprocess_ms)
        self._append("inference", timing.inference_ms)
        self._append("postprocess", timing.postprocess_ms)
        if timing.first_output_ms is not None:
            self._append("first_output", timing.first_output_ms)
        for name, value in timing.stages.items():
            self._append(f"stage:{name}", value)

    def _append(self, name: str, value: float) -> None:
        series = self._series.get(name)
        if series is None:
            series = self._series[name] = deque(maxlen=self._window)
        series.append(value)

    def snapshot(self, *, resources: bool = True) -> MetricsSnapshot:
        session = self._session
        if session is None:
            raise RuntimeError("The collector is not attached to a started session.")
        current = now()
        with self._lock:
            latency = {
                name: summary
                for name, values in self._series.items()
                if (summary := summarize(values)) is not None
            }
            recent = [t for t in self._completions if current - t <= _FPS_WINDOW]
            tokens = self._tokens / self._token_seconds if self._token_seconds > 0 else None
        elapsed = self._closed_elapsed if self._closed_elapsed is not None else session.elapsed
        counters = session.counters.model_copy()
        span = min(_FPS_WINDOW, max(elapsed, 1e-6))
        failed = counters.errors + counters.timeouts
        finished = counters.completed + failed
        return MetricsSnapshot(
            elapsed_s=elapsed,
            counters=counters,
            queue_depth=len(session.queue),
            queue_capacity=session.queue.capacity,
            queue_high_watermark=session.queue.high_watermark,
            fps=len(recent) / span,
            throughput=counters.completed / elapsed if elapsed > 0 else 0.0,
            dropped_ratio=counters.dropped / counters.accepted if counters.accepted else 0.0,
            error_rate=failed / finished if finished else 0.0,
            tokens_per_second=tokens,
            latency=latency,
            resources=self._resources.sample() if resources else ResourceUsage(),
            custom=self._custom_values(),
        )

    def _custom_values(self) -> dict[str, float | None]:
        values: dict[str, float | None] = {}
        for name, metric in self._custom.items():
            try:
                values[name] = metric.value()
            except Exception:
                logger.exception("Metric '%s' could not report a value.", name)
                values[name] = None
        return values

    def recent(self, name: str = "total", limit: int = 200) -> list[float]:
        with self._lock:
            values: Any = self._series.get(name, ())
            return list(values)[-limit:]
