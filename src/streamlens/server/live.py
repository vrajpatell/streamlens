"""Live sessions: the bridge between a client connection and the streaming engine.

A session outlives its socket for ``reconnect_grace`` seconds. Events wait in a bounded outbox,
which also keeps recently sent events so a reconnecting client can catch up.
"""

from __future__ import annotations

import asyncio
import hmac
import secrets
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from streamlens.config import RuntimeConfig, ServerConfig
from streamlens.core.processor import StreamDefinition, describe_target
from streamlens.core.types import AudioChunk
from streamlens.errors import (
    CapacityError,
    ConfigurationError,
    PayloadError,
    ProtocolError,
    SessionClosedError,
    StreamLensError,
)
from streamlens.inputs.base import InputSource, iterate, resolve_source
from streamlens.outputs import codec
from streamlens.profiling.metrics import MetricsCollector
from streamlens.recording import Recorder
from streamlens.runtime.engine import EventSink, ItemResult, StreamSession, WorkItem
from streamlens.schemas.protocol import (
    ChunkEvent,
    DroppedEvent,
    EndedEvent,
    ErrorEvent,
    Event,
    InputEvent,
    InputMessage,
    MetricsEvent,
    OutputEvent,
    ReadyEvent,
    StartMessage,
    StreamInfo,
    encode_frame,
)
from streamlens.schemas.records import ErrorInfo
from streamlens.tracking import TrackerSink
from streamlens.utils import now, redact

if TYPE_CHECKING:
    from streamlens.core.app import App
    from streamlens.server.logs import EventLog

#: RuntimeConfig fields a remote client may override.
REMOTE_OPTIONS = {"queue_size", "backpressure", "sample_every", "max_fps", "timeout"}
MAX_REMOTE_QUEUE = 256


@dataclass(slots=True)
class _Entry:
    event_id: int
    data: str | bytes
    droppable: bool
    sent: bool = False


class Outbox:
    """Events for one client, bounded in count.

    When full it first forgets events that were already sent, then discards the oldest
    droppable event, and otherwise makes the producer wait. Text tokens and final results of
    text streams are not droppable, so a slow reader slows generation down instead of losing
    words.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.dropped = 0
        self.closed = False
        self._entries: deque[_Entry] = deque()
        self._next_id = 0
        self._condition = asyncio.Condition()

    def __len__(self) -> int:
        return sum(not entry.sent for entry in self._entries)

    async def put(self, event: Event, body: bytes | None = None, *, droppable: bool) -> None:
        async with self._condition:
            await self._condition.wait_for(lambda: self.closed or self._make_room())
            if self.closed:
                return
            event.event_id = self._next_id
            self._next_id += 1
            self._entries.append(_Entry(event.event_id, encode_frame(event, body), droppable))
            self._condition.notify_all()

    def _make_room(self) -> bool:
        if len(self._entries) < self.capacity:
            return True
        if self._entries[0].sent:
            self._entries.popleft()
            return True
        for index, entry in enumerate(self._entries):
            if entry.droppable:
                del self._entries[index]
                self.dropped += 1
                return True
        return False

    async def take(self, wanted: Callable[[], bool]) -> str | bytes | None:
        """Next unsent event, or ``None`` once closed and empty or no longer ``wanted``."""
        async with self._condition:
            while wanted():
                entry = next((e for e in self._entries if not e.sent), None)
                if entry is not None:
                    entry.sent = True
                    self._condition.notify_all()
                    return entry.data
                if self.closed:
                    return None
                await self._condition.wait()
            return None

    async def rewind(self, last_event_id: int) -> None:
        """Mark everything after ``last_event_id`` as unsent and forget the rest."""
        async with self._condition:
            while self._entries and self._entries[0].event_id <= last_event_id:
                self._entries.popleft()
            for entry in self._entries:
                entry.sent = False
            self._condition.notify_all()

    async def close(self, *, discard: bool = False) -> None:
        async with self._condition:
            self.closed = True
            if discard:
                self._entries.clear()
            self._condition.notify_all()


class LiveSession(EventSink):
    """One streaming session controlled by a remote client."""

    def __init__(
        self,
        hub: SessionHub,
        definition: StreamDefinition,
        request: StartMessage,
        recorder: Recorder | None,
    ) -> None:
        self.hub = hub
        self.token = secrets.token_urlsafe(24)
        self.outbox = Outbox(hub.config.outbox_size)
        self.definition = definition
        self.request = request
        self.recorder = recorder
        plugins = hub.app.plugins
        self.metrics = MetricsCollector(
            {name: plugins.lookup("metrics", name)() for name in definition.metrics}
        )
        # The recorder precedes this sink: a result is durable before the client sees it.
        sinks: list[EventSink] = [self.metrics, *([recorder] if recorder else []), self]
        if hub.tracker_factory is not None:
            sinks.append(TrackerSink(hub.tracker_factory(), self.metrics))
        if unknown := set(request.options) - REMOTE_OPTIONS:
            raise ConfigurationError(
                f"These options cannot be set by a client: {', '.join(sorted(unknown))}.",
                hint=f"Allowed: {', '.join(sorted(REMOTE_OPTIONS))}.",
            )
        base = hub.app.runtime_config(definition)
        config = _tighten(base, hub.app.runtime_config(definition, **request.options))
        if config.queue_size > max(MAX_REMOTE_QUEUE, base.queue_size):
            raise ConfigurationError(f"queue_size is limited to {MAX_REMOTE_QUEUE} for clients.")
        self.engine = StreamSession(
            definition,
            config=config,
            sinks=sinks,
            executors=hub.app.executors,
            app_scope=hub.app._scope,
        )
        self.connections = 0
        self.connection: object | None = None
        self.detached_at: float | None = None
        self._source_task: asyncio.Task[None] | None = None
        self._metrics_task: asyncio.Task[None] | None = None
        self._ended = False
        # Text must arrive completely; video and predictions may skip to the newest.
        self._lossless = definition.output in ("text", "audio")

    @property
    def id(self) -> str:
        return self.engine.id

    def event(self, cls: type[Any], **fields: Any) -> Any:
        return cls(
            session_id=self.id,
            stream_id=self.definition.name,
            server_ms=self.engine.elapsed * 1000.0,
            **fields,
        )

    def ready(self, *, resumed: bool = False) -> ReadyEvent:
        record = self.recorder.record if self.recorder else None
        return self.event(
            ReadyEvent,
            token=self.token,
            resumed=resumed,
            stream=stream_info(self.definition),
            config=self.engine.config.model_dump(mode="json"),
            recording=record is not None,
            recording_inputs=bool(record and record.inputs_recorded),
            heartbeat_interval=self.hub.config.heartbeat_interval,
            next_seq=self.engine._last_seq + 1,
        )

    # -- lifecycle -----------------------------------------------------------------------

    async def start(self) -> None:
        source = self._open_source()
        await self.engine.start()
        await self.outbox.put(self.ready(), droppable=False)
        self._metrics_task = asyncio.create_task(self._report_metrics(), name="streamlens-metrics")
        if source is not None:
            self._source_task = asyncio.create_task(self._feed(source), name="streamlens-source")

    def _open_source(self) -> InputSource | None:
        spec = self.request.source
        if spec.type == "client":
            return None
        if spec.type == "session":
            from streamlens.recording import load_session

            if not spec.name:
                raise ConfigurationError("A session source needs the id of a recorded session.")
            return load_session(spec.name, store=self.hub.app.store).inputs()
        if spec.type == "plugin":
            factory = self.hub.app.plugins.lookup("inputs", spec.name or "")
            return resolve_source(factory(**spec.options), kind=self.definition.input)
        frames = spec.options.get("frames", 0)
        if isinstance(frames, (int, float)) and frames > 1_000_000:
            raise ConfigurationError("Synthetic sources are limited to 1000000 frames.")
        arguments = ",".join(f"{k}={v}" for k, v in spec.options.items())
        return resolve_source(f"synthetic:{arguments}", kind=self.definition.input)

    async def _feed(self, source: InputSource) -> None:
        reason = "source_finished"
        try:
            await self.engine.run(iterate(source), realtime=self.request.source.realtime)
        except SessionClosedError:
            return
        except Exception as exc:
            reason = "source_failed"
            await self.fail(exc)
        self.hub.spawn(self.end(reason))

    async def fail(self, exc: BaseException, *, fatal: bool = False) -> None:
        self.hub.log.add("session.error", str(exc), "error", session_id=self.id)
        event = self.event(ErrorEvent, error=error_info(exc), fatal=fatal)
        await self.outbox.put(event, droppable=False)

    async def end(self, reason: str, *, drain: bool = True) -> None:
        """Finish the session and queue the final ``ended`` event. Idempotent."""
        if self._ended:
            return
        self._ended = True
        if self._metrics_task is not None:
            self._metrics_task.cancel()
        if self._source_task is not None and reason not in ("source_finished", "source_failed"):
            self._source_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._source_task
        try:
            await self.engine.close(drain=drain)
        except Exception as exc:
            await self.fail(exc)
        await self._put_metrics()
        recorded = self.recorder.record if self.recorder else None
        await self.outbox.put(
            self.event(
                EndedEvent,
                reason=reason,
                counters=self.engine.counters,
                recorded_session_id=recorded.id if recorded else None,
            ),
            droppable=False,
        )
        await self.outbox.close()
        self.hub.finished(self, reason)

    async def abandon(self, reason: str) -> None:
        """End a session whose client is gone; nothing waits for delivery."""
        await self.outbox.close(discard=True)
        await self.end(reason, drain=False)

    async def _report_metrics(self) -> None:
        while True:
            await asyncio.sleep(self.hub.config.metrics_interval)
            await self._put_metrics()

    async def _put_metrics(self) -> None:
        event = self.event(
            MetricsEvent, metrics=self.metrics.snapshot(), undelivered=self.outbox.dropped
        )
        await self.outbox.put(event, droppable=True)

    # -- client input --------------------------------------------------------------------

    async def receive(self, message: InputMessage, body: bytes | None) -> None:
        if self.request.source.type != "client":
            raise ProtocolError("This session reads from a server-side source.")
        value, encoded = await self._decode(message, body)
        await self.engine.submit(
            value, seq=message.seq, client_ts=message.client_ts, encoded=encoded
        )

    async def _decode(
        self, message: InputMessage, body: bytes | None
    ) -> tuple[Any, tuple[str, bytes] | None]:
        kind = self.definition.payload_kind
        if kind in ("image", "audio", "tensor") and body is None:
            raise ProtocolError(f"'{kind}' inputs must be sent as binary frames.")
        if kind == "image":
            assert body is not None
            media_type = message.media_type or "image/jpeg"
            limit = self.hub.config.max_image_pixels
            pixels = await asyncio.to_thread(codec.decode_image, body, media_type, max_pixels=limit)
            return pixels, (media_type, body)
        if kind == "audio":
            assert body is not None
            if message.sample_rate is None:
                raise ProtocolError("Audio inputs need a sample_rate.")
            return codec.decode_pcm16(body, message.sample_rate, message.channels), None
        if kind == "tensor":
            assert body is not None
            limit = self.hub.config.max_payload_bytes * 8
            return await asyncio.to_thread(codec.decode_array, body, max_bytes=limit), None
        if kind == "text" and not isinstance(message.data, str):
            raise ProtocolError("Text inputs carry a string in 'data'.")
        return message.data, None

    # -- engine events -------------------------------------------------------------------

    async def on_input(self, item: WorkItem) -> None:
        if self.request.source.type == "client":
            return  # the client already has its own input
        payload, media_type, body = await encode_payload(self.definition.payload_kind, item.value)
        event = self.event(
            InputEvent,
            seq=item.seq,
            trace_id=item.trace_id,
            payload_type=self.definition.payload_kind,
            media_type=media_type,
            payload=payload,
        )
        await self.outbox.put(event, body, droppable=True)

    async def on_dropped(self, item: WorkItem, reason: str) -> None:
        self.hub.log.add(
            "input.dropped", f"Input {item.seq} was dropped: {reason}", "warning",
            session_id=self.id, trace_id=item.trace_id, seq=item.seq,
        )  # fmt: skip
        event = self.event(
            DroppedEvent,
            seq=item.seq,
            trace_id=item.trace_id,
            client_ts=item.client_ts,
            reason=reason,
        )
        await self.outbox.put(event, droppable=True)

    async def on_ignored(self, seq: int, reason: str, client_ts: float | None) -> None:
        if self.request.source.type != "client":
            return  # nobody waits for a result
        event = self.event(DroppedEvent, seq=seq, trace_id="", client_ts=client_ts, reason=reason)
        await self.outbox.put(event, droppable=True)

    async def on_chunk(self, item: WorkItem, index: int, value: Any, elapsed_ms: float) -> None:
        payload, media_type, body = await encode_payload(self.definition.output, value)
        event = self.event(
            ChunkEvent,
            seq=item.seq,
            trace_id=item.trace_id,
            client_ts=item.client_ts,
            index=index,
            elapsed_ms=elapsed_ms,
            payload_type=self.definition.output,
            media_type=media_type,
            payload=payload,
        )
        await self.outbox.put(event, body, droppable=not self._lossless)

    async def on_result(self, item: WorkItem, result: ItemResult) -> None:
        started = now()
        payload, media_type, body = await encode_payload(self.definition.output, result.output)
        if body is None and self.definition.render is not None and result.status == "ok":
            media_type, body = await self._render(item, result)
        self.metrics.add("serialization", (now() - started) * 1000.0)
        accepted = (item.accepted - self.engine.started_at) * 1000.0
        event = self.event(
            OutputEvent,
            seq=item.seq,
            trace_id=item.trace_id,
            client_ts=item.client_ts,
            status=result.status,
            payload_type=self.definition.output,
            media_type=media_type,
            payload=payload,
            chunks=result.chunks,
            timing=result.timing,
            started_ms=accepted + result.timing.queue_ms,
            finished_ms=accepted + result.timing.total_ms,
            error=result.error,
        )
        if result.error is not None:
            self.hub.log.add(
                "inference.error", result.error.message, "error",
                session_id=self.id, trace_id=item.trace_id, seq=item.seq,
                traceback=result.error.traceback, exception=result.error.exception,
            )  # fmt: skip
        await self.outbox.put(event, body, droppable=not self._lossless and result.error is None)

    async def _render(self, item: WorkItem, result: ItemResult) -> tuple[str | None, bytes | None]:
        render = self.definition.render
        assert render is not None
        try:
            return await asyncio.to_thread(
                lambda: codec.encode_image(render(item.value, result.output))
            )
        except Exception as exc:  # previews are cosmetic and must not affect results
            self.hub.log.add(
                "render.error", f"Renderer failed: {exc}", "warning",
                session_id=self.id, seq=item.seq,
            )  # fmt: skip
            return None, None


class SessionHub:
    """All live sessions of a server."""

    def __init__(
        self,
        app: App,
        config: ServerConfig,
        log: EventLog,
        tracker_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.app = app
        self.config = config
        self.log = log
        self.tracker_factory = tracker_factory
        self.sessions: dict[str, LiveSession] = {}
        self._starting = 0
        self._tasks: set[asyncio.Task[Any]] = set()

    def spawn(self, coroutine: Any) -> None:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def open(self, request: StartMessage) -> LiveSession:
        if len(self.sessions) + self._starting >= self.config.max_sessions:
            raise CapacityError(
                f"The server already runs {self.config.max_sessions} sessions.",
                hint="Stop another session or raise max_sessions.",
            )
        definition = self.app.get(request.stream)
        recorder = None
        if request.record is not None:
            if self.config.read_only:
                raise ConfigurationError("This server is read-only; recording is disabled.")
            from_client = request.source.type == "client"
            recorder = Recorder(
                self.app.store,
                request.record.name,
                consent=request.record.consent,
                kind="live" if from_client else "run",
                source="browser" if from_client else request.source.type,
            )
        self._starting += 1
        try:
            session = LiveSession(self, definition, request, recorder)
            if recorder is not None:
                recorder._metrics = session.metrics
            await session.start()
        finally:
            self._starting -= 1
        self.sessions[session.id] = session
        self.log.add(
            "session.started", f"Stream '{definition.name}' started", session_id=session.id
        )
        return session

    async def resume(
        self, session_id: str, token: str, last_event_id: int
    ) -> tuple[LiveSession, object]:
        session = self.sessions.get(session_id)
        if session is None or not hmac.compare_digest(session.token.encode(), token.encode()):
            raise SessionClosedError(
                "The session can no longer be resumed.", hint="Start a new session."
            )
        # First take over, then rewind: the old socket may still look alive and must not get
        # another event.
        connection = self.attach(session)
        await session.outbox.rewind(last_event_id)
        self.log.add("session.resumed", "Client reconnected", session_id=session_id)
        return session, connection

    def attach(self, session: LiveSession) -> object:
        """Make the caller the only connection of a session."""
        session.connection = object()
        session.connections += 1
        session.detached_at = None
        return session.connection

    async def detach(self, session: LiveSession, connection: object) -> None:
        if session.connection is not connection:
            return  # a newer connection took over
        session.connection = None
        if session._ended:
            self.sessions.pop(session.id, None)
            # end() may still wait for room in the outbox, which nobody empties any more.
            await session.outbox.close(discard=True)
            return
        session.detached_at = detached = now()
        self.log.add(
            "session.disconnected", "Client disconnected", "warning", session_id=session.id
        )
        self.spawn(self._expire(session, detached))

    async def _expire(self, session: LiveSession, detached: float) -> None:
        await asyncio.sleep(self.config.reconnect_grace)
        if session.connection is None and session.detached_at == detached:
            await session.abandon("client_disconnected")

    def finished(self, session: LiveSession, reason: str) -> None:
        self.log.add("session.ended", f"Session ended: {reason}", session_id=session.id)
        if session.connection is None:
            self.sessions.pop(session.id, None)

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(
            *(session.abandon("server_shutdown") for session in list(self.sessions.values())),
            return_exceptions=True,
        )
        self.sessions.clear()


def _tighten(base: RuntimeConfig, wanted: RuntimeConfig) -> RuntimeConfig:
    """Clients may ask for stricter limits than the developer set, never for looser ones."""
    limits = {}
    for name in ("timeout", "max_fps"):
        ours, theirs = getattr(base, name), getattr(wanted, name)
        if ours is not None and (theirs is None or theirs > ours):
            limits[name] = ours
    sampling = max(base.sample_every, wanted.sample_every)
    return wanted.model_copy(update={**limits, "sample_every": sampling})


def stream_info(definition: StreamDefinition) -> StreamInfo:
    return StreamInfo(
        name=definition.name,
        input=definition.input,
        output=definition.output,
        description=definition.description,
        rendered=definition.render is not None,
        model=describe_target(definition.target, definition.revision),
    )


def error_info(exc: BaseException) -> ErrorInfo:
    if isinstance(exc, StreamLensError):
        message = exc.message + (f" {exc.hint}" if exc.hint else "")
        return ErrorInfo(code=exc.code, message=redact(message), exception=type(exc).__name__)
    return ErrorInfo(
        code="internal_error",
        message=redact(str(exc) or type(exc).__name__),
        exception=type(exc).__name__,
    )


async def encode_payload(kind: str, value: Any) -> tuple[Any, str | None, bytes | None]:
    """Return ``(json_payload, media_type, body)`` for transport."""
    if value is None:
        return None, None, None
    if isinstance(value, AudioChunk):
        meta = {
            "sample_rate": value.sample_rate,
            "channels": 1 if value.samples.ndim == 1 else value.samples.shape[1],
            "samples": len(value.samples),
        }
        return meta, "audio/pcm;format=s16le", codec.encode_pcm16(value)
    if isinstance(value, np.ndarray):
        meta = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if kind == "image":
            media_type, body = await asyncio.to_thread(codec.encode_image, value)
            return meta, media_type, body
        if value.size > 4096:
            return meta, codec.NPY, await asyncio.to_thread(codec.encode_array, value)
        return {**meta, "data": codec.to_jsonable(value)}, None, None
    if not isinstance(value, (str, int, float, bool, list, dict)):
        raise PayloadError(f"Cannot transport {type(value).__name__}.")
    return value, None, None
