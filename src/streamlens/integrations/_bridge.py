"""One streaming session driven by another framework's callbacks (Gradio, FastRTC)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from typing import TYPE_CHECKING, Any

from streamlens.profiling.metrics import MetricsCollector
from streamlens.runtime.engine import EventSink, ItemResult, StreamSession, WorkItem
from streamlens.schemas.records import MetricsSnapshot

if TYPE_CHECKING:
    from streamlens.core.app import App
    from streamlens.recording import Session

ResultCallback = Callable[[WorkItem, ItemResult], None]
_END = object()


class Bridge(EventSink):
    """Adds metrics, optional recording, and request/response calls to a session.

    Recording follows the same rule as the dashboard: raw camera and microphone data is stored
    only with ``consent=True``.
    """

    def __init__(
        self,
        app: App,
        stream: Any,
        *,
        record: str | None = None,
        consent: bool = False,
        source: str = "",
        on_result: ResultCallback | None = None,
        **options: Any,
    ) -> None:
        self.app = app
        self.definition = app.get(stream)
        self.metrics = MetricsCollector(
            {name: app.plugins.lookup("metrics", name)() for name in self.definition.metrics}
        )
        self.recorder = None
        sinks: list[EventSink] = [self.metrics]
        if record is not None:
            from streamlens.recording import Recorder

            self.recorder = Recorder(
                app.store,
                record,
                consent=consent,
                kind="live",
                source=source,
                metrics=self.metrics,
            )
            sinks.append(self.recorder)
        self._on_result = on_result
        self._waiting: dict[int, asyncio.Queue[Any]] = {}
        self._next = 0
        self.loop: asyncio.AbstractEventLoop | None = None
        self.engine: StreamSession = app.open_session(stream, sinks=[*sinks, self], **options)

    async def open(self) -> Bridge:
        self.loop = asyncio.get_running_loop()
        await self.engine.start()
        return self

    async def close(self) -> None:
        await self.engine.close(drain=False)

    def close_from_thread(self) -> None:
        """Schedule :meth:`close` on the loop that owns the session."""
        if self.loop is not None and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.close(), self.loop)

    async def request(self, value: Any) -> ItemResult | None:
        """Process one value and wait for its result. ``None`` means it was dropped."""
        async for item in self.chunks(value):
            if isinstance(item, ItemResult):
                return item
        return None

    async def chunks(self, value: Any) -> AsyncIterator[Any]:
        """Yield the partial outputs of one value, then its :class:`ItemResult`."""
        seq = self._next
        self._next += 1
        queue = self._waiting[seq] = asyncio.Queue()
        try:
            if not await self.engine.submit(value, seq=seq):
                return
            while (item := await queue.get()) is not _END:
                yield item
                if isinstance(item, ItemResult):
                    return
        finally:
            self._waiting.pop(seq, None)

    def snapshot(self) -> MetricsSnapshot:
        return self.metrics.snapshot()

    @property
    def recorded(self) -> Session | None:
        """The recorded session, once closed."""
        from streamlens.recording import Session

        if self.recorder is None or self.recorder.record is None:
            return None
        return Session(self.app.store, self.recorder.record).refresh()

    # -- engine events -------------------------------------------------------------------

    async def on_chunk(self, item: WorkItem, index: int, value: Any, elapsed_ms: float) -> None:
        if (queue := self._waiting.get(item.seq)) is not None:
            queue.put_nowait(value)

    async def on_dropped(self, item: WorkItem, reason: str) -> None:
        if (queue := self._waiting.get(item.seq)) is not None:
            queue.put_nowait(_END)

    async def on_result(self, item: WorkItem, result: ItemResult) -> None:
        if (queue := self._waiting.get(item.seq)) is not None:
            queue.put_nowait(result)
        if self._on_result is not None:
            self._on_result(item, result)
