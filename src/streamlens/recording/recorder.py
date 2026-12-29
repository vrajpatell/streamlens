"""Write-side API: persist a running session without blocking the event loop."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

from streamlens.config import RuntimeConfig
from streamlens.core.processor import StreamDefinition, describe_stages, describe_target
from streamlens.core.types import AudioChunk
from streamlens.errors import ConfigurationError, ConsentRequiredError, RecordingError
from streamlens.outputs.codec import digest
from streamlens.outputs.normalize import to_jsonable
from streamlens.profiling.environment import capture_environment
from streamlens.profiling.metrics import MetricsCollector
from streamlens.recording.session import Session
from streamlens.recording.store import Store
from streamlens.runtime.engine import EventSink, Executors, ItemResult, StreamSession, WorkItem
from streamlens.schemas.records import FrameRecord, PayloadRef, SessionRecord
from streamlens.utils import run_sync, utc_now

_STOP = object()
_COMMIT_EVERY = 64
_COMMIT_SECONDS = 0.5
_TOUCH_SECONDS = 5.0


def snapshot_value(value: Any) -> Any:
    """Copy a value so later in-place edits by user code cannot alter it.

    Objects that cannot be copied, such as open files, are returned unchanged.
    """
    if value is None or isinstance(value, (str, bytes, int, float)):
        return value
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        return value.copy()
    if isinstance(value, AudioChunk):
        return AudioChunk(value.samples.copy(), value.sample_rate)
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


class Recorder(EventSink):
    """Persist a session as it runs.

    A dedicated thread encodes and writes. Its queue is bounded: when storage cannot keep up,
    the session slows down and its backpressure policy applies, so nothing is lost silently.
    """

    def __init__(
        self,
        store: Store,
        name: str,
        *,
        record_inputs: bool | None = None,
        consent: bool = False,
        kind: str = "run",
        source: str = "",
        parent_id: str | None = None,
        tags: list[str] | None = None,
        metrics: MetricsCollector | None = None,
        buffer: int = 64,
    ) -> None:
        if not name or len(name) > 200:
            raise ConfigurationError("Session names must have 1-200 characters.")
        self.store = store
        self.name = name
        self.record: SessionRecord | None = None
        self._record_inputs = record_inputs
        self._consent = consent
        self._kind = kind
        self._source = source
        self._parent_id = parent_id
        self._tags = tags or []
        self._metrics = metrics
        self._keep_media = True
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=buffer)
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._frames = 0

    def _resolve_consent(self, definition: StreamDefinition) -> bool:
        """Decide whether raw inputs may be stored; live images and audio need explicit consent.

        The declared input kind does not matter: a client can also send its camera or a private
        video to a stream with ``input="image"``.
        """
        live = self._kind == "live" and definition.payload_kind in ("image", "audio")
        if live and not self._consent:
            if self._record_inputs:
                raise ConsentRequiredError(
                    f"Recording raw {definition.input} data requires consent.",
                    hint="Pass consent=True after the person being recorded agreed, or record "
                    "without raw inputs.",
                )
            self._keep_media = False  # an echoing processor would otherwise leak raw media
            return False
        return self._record_inputs is not False

    async def on_start(self, session: StreamSession) -> None:
        definition = session.definition
        inputs = self._resolve_consent(definition)
        warnings = []
        if not inputs:
            warnings.append("Inputs were not recorded; this session cannot be replayed.")
        self.record = SessionRecord(
            id=session.id,
            name=self.name,
            kind=self._kind,
            parent_id=self._parent_id,
            created_at=utc_now(),
            stream=definition.name,
            input_kind=definition.input,
            output_kind=definition.output,
            source=self._source,
            model=describe_target(definition.target, definition.revision),
            preprocessing=describe_stages(definition.preprocess),
            config=session.config.model_dump(mode="json"),
            environment=capture_environment(),
            seed=session.config.seed,
            tags=self._tags,
            inputs_recorded=inputs,
            consent=self._consent,
            warnings=warnings,
        )
        started = threading.Event()
        self._thread = threading.Thread(
            target=self._write_loop, args=(started,), name="streamlens-recorder", daemon=True
        )
        self._thread.start()
        await asyncio.to_thread(started.wait)
        self._raise_error()

    async def on_input(self, item: WorkItem) -> None:
        # The writer thread runs later, when the processor may have changed any of these in place.
        detail = tuple(map(snapshot_value, (item.value, item.label, item.meta)))
        await self._put(("input", item, detail))

    async def on_dropped(self, item: WorkItem, reason: str) -> None:
        await self._put(("dropped", item, reason))

    async def on_result(self, item: WorkItem, result: ItemResult) -> None:
        copied = dataclasses.replace(
            result,
            output=snapshot_value(result.output),
            annotations=snapshot_value(result.annotations),
        )
        await self._put(("result", item, copied))

    async def on_close(self, session: StreamSession) -> None:
        if self._thread is None or self.record is None:
            return
        self.record.counters = session.counters.model_copy()
        self.record.duration_s = session.elapsed
        if self._metrics is not None:
            self.record.metrics = self._metrics.snapshot()
        if session._failure is not None:
            self.record.status = "failed"
            self.record.warnings.append(f"Session failed: {session._failure}")
        await asyncio.to_thread(self._shutdown)
        self._raise_error()

    def _shutdown(self) -> None:
        thread = self._thread
        assert thread is not None
        while thread.is_alive():
            try:
                self._queue.put(_STOP, timeout=0.1)
                break
            except queue.Full:
                continue
        thread.join()

    async def _put(self, message: tuple[Any, ...]) -> None:
        self._raise_error()
        try:
            self._queue.put_nowait(message)
        except queue.Full:
            await asyncio.to_thread(self._blocking_put, message)

    def _blocking_put(self, message: tuple[Any, ...]) -> None:
        while self._error is None:
            try:
                self._queue.put(message, timeout=0.1)
                return
            except queue.Full:
                continue
        self._raise_error()

    def _raise_error(self) -> None:
        if self._error is not None:
            raise RecordingError(
                f"Recording '{self.name}' failed: {self._error}",
                hint="Check free disk space and permissions of the session store.",
            ) from self._error

    # -- writer thread -------------------------------------------------------------------

    def _write_loop(self, started: threading.Event) -> None:
        record = self.record
        assert record is not None
        try:
            self.store._prepare()
            db = self.store.connect()
        except BaseException as exc:
            self._error = exc
            started.set()
            return
        try:
            self.store.save_session(db, record)
            started.set()
            pending: dict[int, FrameRecord] = {}
            dirty: dict[int, FrameRecord] = {}
            notes: list[tuple[int, str, Any]] = []
            last_commit = last_touch = time.monotonic()
            running = True
            while running:
                try:
                    message = self._queue.get(timeout=_COMMIT_SECONDS)
                except queue.Empty:
                    message = None
                if message is _STOP:
                    running = False
                elif message is not None:
                    self._handle(message, pending, dirty, notes)
                clock = time.monotonic()
                due = clock - last_commit >= _COMMIT_SECONDS or len(dirty) >= _COMMIT_EVERY
                touch = clock - last_touch >= _TOUCH_SECONDS
                if (due and dirty) or touch or not running:
                    with self.store.transaction(db):
                        for frame in dirty.values():
                            self.store.save_frame(db, record.id, frame)
                        for seq, text, value in notes:
                            self.store.add_annotation(record.id, text, seq=seq, value=value, db=db)
                        self.store.touch(db, record.id)
                    dirty.clear()
                    notes.clear()
                    last_commit = last_touch = clock
            record.frames = self._frames
            record.storage_bytes = self.store.session_size(db, record.id)
            if record.status == "recording":
                record.status = "complete"
            self.store.save_session(db, record)
        except BaseException as exc:
            self._error = exc
            started.set()
        finally:
            db.close()

    def _handle(
        self,
        message: tuple[Any, ...],
        pending: dict[int, FrameRecord],
        dirty: dict[int, FrameRecord],
        notes: list[tuple[int, str, Any]],
    ) -> None:
        action, item, detail = message
        record = self.record
        assert record is not None
        if action == "input":
            value, label, meta = detail
            ref = meta.get("_input_ref")
            frame = FrameRecord(
                seq=item.seq,
                trace_id=item.trace_id,
                timestamp=item.timestamp,
                label=to_jsonable(label),
                input_digest=digest(value),
                meta={k: to_jsonable(v) for k, v in meta.items() if not k.startswith("_")},
            )
            if record.inputs_recorded:
                payload_kind = _payload_kind(value)
                frame.input = (
                    ref
                    if isinstance(ref, PayloadRef)
                    else self.store.put_payload(payload_kind, value, item.encoded)
                )
            self._frames += 1
            pending[item.seq] = dirty[item.seq] = frame
            return
        frame = pending.pop(item.seq)
        if action == "dropped":
            frame.status = "dropped"
            frame.drop_reason = detail
        else:
            result: ItemResult = detail
            frame.status = result.status
            frame.timing = result.timing
            frame.error = result.error
            frame.chunks = result.chunks
            if result.output is not None:
                kind = record.output_kind
                if self._keep_media or kind not in ("image", "audio", "tensor"):
                    frame.output = self.store.put_payload(kind, result.output)
                else:
                    frame.meta["output_withheld"] = "no consent to store raw media"
            notes.extend((item.seq, text, to_jsonable(v)) for text, v in result.annotations)
        dirty[item.seq] = frame


def _payload_kind(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return "image" if value.dtype == np.uint8 and value.ndim in (2, 3) else "tensor"
    if isinstance(value, AudioChunk):
        return "audio"
    return "text" if isinstance(value, str) else "json"


class RecordingSession:
    """Context manager that records one run. Created by `record`."""

    def __init__(
        self,
        name: str,
        *,
        store: Store | str | Path | None = None,
        record_inputs: bool | None = None,
        consent: bool = False,
        tags: list[str] | None = None,
        config: RuntimeConfig | None = None,
        **options: Any,
    ) -> None:
        self.name = name
        self.store = store if isinstance(store, Store) else Store(store)
        self._record_inputs = record_inputs
        self._consent = consent
        self._tags = tags
        # Offline runs keep every frame by default; live policies are opt-in.
        base = config or RuntimeConfig.build(backpressure="block")
        self._config = RuntimeConfig.build(base, **options)
        self._session: Session | None = None
        self._notes: list[tuple[str, int | None, Any]] = []
        self._entered = False

    def __enter__(self) -> RecordingSession:
        self._entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._entered = False

    async def __aenter__(self) -> RecordingSession:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__exit__(exc_type, exc, tb)

    @property
    def session(self) -> Session:
        """The stored session, available once ``run`` finished."""
        if self._session is None:
            raise RecordingError(
                f"Nothing has been recorded in '{self.name}' yet.",
                hint="Call session.run(processor, source=...) first.",
            )
        return self._session

    @property
    def id(self) -> str:
        return self.session.id

    def annotate(self, text: str, *, seq: int | None = None, value: Any = None) -> None:
        """Add a note; notes made before ``run`` are attached once the session exists."""
        if self._session is None:
            self._notes.append((text, seq, value))
        else:
            self._session.annotate(text, seq=seq, value=value)

    def run(self, processor: Any, source: Any = "synthetic", **options: Any) -> Session:
        """Process every item of ``source`` and store the results."""
        return run_sync(self.arun(processor, source, **options))

    async def arun(
        self,
        processor: Any,
        source: Any = "synthetic",
        *,
        realtime: bool = False,
        speed: float = 1.0,
        input: str | None = None,
        output: str | None = None,
        preprocess: Any = None,
        executors: Executors | None = None,
        on_result: Callable[[int], None] | None = None,
    ) -> Session:
        from streamlens.core.app import definition_of
        from streamlens.inputs import resolve_source, supports_source
        from streamlens.inputs.base import iterate

        if not self._entered:
            raise RecordingError(
                "The recording is not open.",
                hint='Use: with streamlens.record("name") as session: session.run(...)',
            )
        if self._session is not None:
            raise RecordingError(
                f"'{self.name}' already holds a recorded run.",
                hint="Open a new streamlens.record(...) block for each run.",
            )
        definition = definition_of(
            processor,
            input=input or (source.kind if supports_source(source) else None),
            output=output,
            default_input="video",
            preprocess=preprocess,
        )
        resolved = resolve_source(source, kind=definition.input)
        self._session = await execute_run(
            definition,
            iterate(resolved),
            store=self.store,
            name=self.name,
            config=RuntimeConfig.build(self._config, **definition.options)
            if definition.options
            else self._config,
            source=resolved.description,
            record_inputs=self._record_inputs,
            consent=self._consent,
            tags=self._tags,
            realtime=realtime,
            speed=speed,
            executors=executors,
        )
        for text, seq, value in self._notes:
            self._session.annotate(text, seq=seq, value=value)
        return self._session


async def execute_run(
    definition: StreamDefinition,
    items: Any,
    *,
    store: Store,
    name: str,
    config: RuntimeConfig,
    source: str = "",
    kind: str = "run",
    parent_id: str | None = None,
    record_inputs: bool | None = None,
    consent: bool = False,
    tags: list[str] | None = None,
    realtime: bool = False,
    speed: float = 1.0,
    executors: Executors | None = None,
    extra_sinks: tuple[EventSink, ...] = (),
) -> Session:
    """Run ``items`` through ``definition`` while recording; shared by record and replay."""
    metrics = MetricsCollector()
    recorder = Recorder(
        store,
        name,
        record_inputs=record_inputs,
        consent=consent,
        kind=kind,
        source=source,
        parent_id=parent_id,
        tags=tags,
        metrics=metrics,
    )
    session = StreamSession(
        definition, config=config, sinks=[metrics, recorder, *extra_sinks], executors=executors
    )
    async with session:
        await session.run(items, realtime=realtime, speed=speed)
    return Session(store, store.get_record(session.id))


def record(name: str, **options: Any) -> RecordingSession:
    """Record a run so it can be inspected and replayed later::

        with sl.record("experiment-001") as session:
            session.run(predict, source="video.mp4")

    Options: ``store``, ``record_inputs``, ``consent``, ``tags``, ``config``, and any
    `RuntimeConfig` field. Names may repeat; each run gets its own id.
    """
    return RecordingSession(name, **options)
