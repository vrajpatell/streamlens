from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from streamlens.core.processor import describe_target
from streamlens.errors import ConfigurationError
from streamlens.profiling.metrics import MetricsCollector
from streamlens.runtime.engine import EventSink, ItemResult, StreamSession, WorkItem
from streamlens.schemas.records import MetricsSnapshot
from streamlens.utils import now

logger = logging.getLogger("streamlens.tracking")


@runtime_checkable
class Tracker(Protocol):
    """Anything that can store the metrics of one run."""

    def start(self, name: str, config: dict[str, Any], /) -> None: ...

    def log(self, metrics: dict[str, float], step: int, /) -> None: ...

    def finish(self) -> None: ...


def flatten_metrics(snapshot: MetricsSnapshot) -> dict[str, float]:
    """Scalar metrics with stable names such as ``latency/inference_p95_ms``."""
    values: dict[str, float | None] = {
        "fps": snapshot.fps,
        "throughput": snapshot.throughput,
        "dropped_ratio": snapshot.dropped_ratio,
        "error_rate": snapshot.error_rate,
        "queue_depth": float(snapshot.queue_depth),
        "tokens_per_second": snapshot.tokens_per_second,
        "cpu_percent": snapshot.resources.cpu_percent,
        "memory_mb": snapshot.resources.memory_mb,
    }
    for stage, summary in snapshot.latency.items():
        values[f"latency/{stage}_p50_ms"] = summary.p50
        values[f"latency/{stage}_p95_ms"] = summary.p95
    values.update({f"custom/{name}": value for name, value in snapshot.custom.items()})
    return {name: value for name, value in values.items() if value is not None}


class TrackerSink(EventSink):
    """Forward periodic metric snapshots to a tracker.

    Tracking is best effort: a failing tracker is reported once and then disabled, and it
    never interrupts inference.
    """

    def __init__(
        self, tracker: Tracker, metrics: MetricsCollector, *, interval: float = 2.0
    ) -> None:
        self._tracker = tracker
        self._metrics = metrics
        self._interval = interval
        self._last = 0.0
        self._step = 0
        self._broken = False

    async def _call(self, fn: Callable[..., None], *args: Any) -> None:
        if self._broken:
            return
        try:
            await asyncio.to_thread(fn, *args)
        except Exception:
            self._broken = True
            logger.exception("The tracker failed; tracking is disabled for this session.")

    async def on_start(self, session: StreamSession) -> None:
        self._last = now()
        definition = session.definition
        config = {
            "stream": definition.name,
            "model": describe_target(definition.target, definition.revision),
            "runtime": session.config.model_dump(mode="json"),
        }
        await self._call(self._tracker.start, session.id, config)

    async def on_result(self, item: WorkItem, result: ItemResult) -> None:
        self._step += 1
        if now() - self._last >= self._interval:
            self._last = now()
            await self._call(
                self._tracker.log, flatten_metrics(self._metrics.snapshot()), self._step
            )

    async def on_close(self, session: StreamSession) -> None:
        if self._step:
            await self._call(
                self._tracker.log, flatten_metrics(self._metrics.snapshot()), self._step
            )
        await self._call(self._tracker.finish)


def resolve_tracker(spec: Any, project: str) -> Callable[[], Tracker] | None:
    """Interpret ``tracking=``: ``True`` or ``"trackio"``, a plugin name, or a factory."""
    if spec is None or spec is False:
        return None
    if spec is True or spec == "trackio":
        from streamlens.integrations.trackio import TrackioTracker
        from streamlens.utils import require

        require("trackio", extra="tracking", feature="tracking=True")  # fail at launch
        return lambda: TrackioTracker(project)
    if isinstance(spec, str):
        from streamlens.core.app import current_app

        factory = current_app().plugins.lookup("trackers", spec)
        return lambda: factory(project)
    if callable(spec):
        return spec  # type: ignore[no-any-return]
    raise ConfigurationError(
        f"tracking={spec!r} is not supported.",
        hint="Use True, a plugin name, or a function that returns a new Tracker per session.",
    )
