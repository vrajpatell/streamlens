"""The per-session streaming engine.

A session owns one bounded input queue, one or more workers, and a set of sinks. Synchronous
user code never runs on the event loop unless ``executor="inline"`` is requested.
"""

from __future__ import annotations

import asyncio
import concurrent.futures as cf
import contextlib
import contextvars
import inspect
import logging
import multiprocessing
import os
import pickle
import random
import sys
import time
import traceback
import uuid
import weakref
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeVar

import numpy as np

from streamlens.config import Backpressure, RuntimeConfig
from streamlens.core.context import Context
from streamlens.core.processor import AppScope, BoundProcessor, Stage, StreamDefinition, Style
from streamlens.core.types import AudioChunk, Conversion, InputItem, convert_input
from streamlens.errors import (
    ConfigurationError,
    InferenceTimeoutError,
    ProcessorCrashedError,
    SessionClosedError,
    StreamLensError,
)
from streamlens.outputs.normalize import merge_chunks, normalize_output
from streamlens.runtime.queue import BoundedQueue, QueueClosed
from streamlens.schemas.records import Counters, ErrorInfo, FrameStatus, Timing
from streamlens.utils import new_id, now, redact

T = TypeVar("T")
logger = logging.getLogger("streamlens.runtime")

_SENTINEL = object()
_SEQ_MEMORY = 4096


class State(Enum):
    CREATED = "created"
    RUNNING = "running"
    CLOSING = "closing"
    CLOSED = "closed"


@dataclass(slots=True)
class WorkItem:
    seq: int
    trace_id: str
    timestamp: float
    accepted: float
    value: Any
    label: Any = None
    encoded: tuple[str, bytes] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    #: The client's own clock, echoed back unchanged and never compared with server time.
    client_ts: float | None = None


@dataclass(slots=True)
class ItemResult:
    status: FrameStatus
    output: Any = None
    chunks: int = 0
    timing: Timing = field(default_factory=Timing)
    error: ErrorInfo | None = None
    annotations: list[tuple[str, Any]] = field(default_factory=list)


class EventSink:
    """Receives engine events in order. Override what you need.

    Sinks are awaited, so a slow sink exerts backpressure instead of losing data silently.
    """

    async def on_start(self, session: StreamSession) -> None: ...

    async def on_input(self, item: WorkItem) -> None: ...

    async def on_dropped(self, item: WorkItem, reason: str) -> None: ...

    async def on_ignored(self, seq: int, reason: str, client_ts: float | None) -> None:
        """An input was not accepted: ``sampled_out`` or ``out_of_order``."""

    async def on_chunk(self, item: WorkItem, index: int, value: Any, elapsed_ms: float) -> None: ...

    async def on_result(self, item: WorkItem, result: ItemResult) -> None: ...

    async def on_close(self, session: StreamSession) -> None: ...


class Executors:
    """Lazily created worker pools shared by the sessions of an application."""

    def __init__(self, max_threads: int | None = None, max_processes: int | None = None) -> None:
        self._max_threads = max_threads or min(32, (os.cpu_count() or 1) + 4)
        self._max_processes = max_processes or max(1, (os.cpu_count() or 2) - 1)
        self._threads: cf.ThreadPoolExecutor | None = None
        self._processes: cf.ProcessPoolExecutor | None = None
        self._warm: dict[int, tuple[Any, list[cf.Future[None]]]] = {}
        #: Pools whose workers were killed on purpose, so their other items deserve a retry.
        self._killed: weakref.WeakSet[cf.ProcessPoolExecutor] = weakref.WeakSet()

    @property
    def threads(self) -> cf.ThreadPoolExecutor:
        if self._threads is None:
            self._threads = cf.ThreadPoolExecutor(self._max_threads, "streamlens-worker")
        return self._threads

    @property
    def processes(self) -> cf.ProcessPoolExecutor:
        if self._processes is None:
            # "spawn" behaves the same everywhere and is safe when the parent has threads.
            self._processes = cf.ProcessPoolExecutor(
                self._max_processes, mp_context=multiprocessing.get_context("spawn")
            )
        return self._processes

    async def prepare_processes(self, target: Any) -> None:
        """Start the workers and import ``target`` there, so that no item's time limit pays."""
        pool = self.processes
        if id(target) not in self._warm:
            tries = [pool.submit(_import_target, target) for _ in range(self._max_processes)]
            self._warm[id(target)] = (target, tries)
        _, tries = self._warm[id(target)]
        if all(future.done() and future.exception() is None for future in tries):
            return
        await asyncio.to_thread(cf.wait, tries)
        if any(isinstance(future.exception(), BrokenProcessPool) for future in tries):
            if self.was_killed(pool):
                await self.prepare_processes(target)
                return
            self.retire_processes(pool)
            raise ConfigurationError(
                "The worker processes for executor='process' could not start.",
                hint="Protect the start of your script with `if __name__ == '__main__':` and "
                "define the function in a module.",
            )

    def retire_processes(self, pool: cf.ProcessPoolExecutor, *, kill: bool = False) -> None:
        """Replace a pool that broke or, with ``kill``, one that holds a stuck worker."""
        if self._processes is pool:
            self._processes = None
            self._warm.clear()
        if kill and pool not in self._killed:
            self._killed.add(pool)
            # Python 3.14 has pool.kill_workers(); earlier versions offer no public way.
            for process in list((getattr(pool, "_processes", None) or {}).values()):
                process.kill()
        pool.shutdown(wait=False)

    def was_killed(self, pool: cf.ProcessPoolExecutor) -> bool:
        return pool in self._killed

    def shutdown(self, *, wait: bool = True) -> None:
        if self._threads is not None:
            self._threads.shutdown(wait=wait, cancel_futures=True)
            self._threads = None
        if self._processes is not None:
            self._processes.shutdown(wait=wait, cancel_futures=True)
            self._processes = None
            self._warm.clear()


class _TurnGate:
    """Releases results in ticket order when several workers finish out of order."""

    def __init__(self) -> None:
        self._next = 0
        self._condition = asyncio.Condition()

    async def wait(self, ticket: int) -> None:
        if self._next == ticket:
            return
        async with self._condition:
            await self._condition.wait_for(lambda: self._next == ticket)

    async def advance(self) -> None:
        async with self._condition:
            self._next += 1
            self._condition.notify_all()


@dataclass(slots=True)
class _Outcome:
    """Mutable timing scratchpad, filled in wherever the work actually runs."""

    started: float = 0.0
    preprocess: float = 0.0
    inference: float = 0.0
    postprocess: float = 0.0
    first_output: float | None = None
    finished: bool = False


class StreamSession:
    """Runs one stream for one client, source, or replay."""

    def __init__(
        self,
        definition: StreamDefinition,
        *,
        config: RuntimeConfig | None = None,
        sinks: Iterable[EventSink] = (),
        executors: Executors | None = None,
        app_scope: AppScope | None = None,
        session_id: str | None = None,
    ) -> None:
        self.definition = definition
        self.config = config or RuntimeConfig.build()
        self.id = session_id or new_id("s-")
        self.counters = Counters()
        self.sinks = list(sinks)
        self.state = State.CREATED
        self.started_at = 0.0
        self.queue: BoundedQueue[WorkItem] = BoundedQueue(
            self.config.queue_size, self.config.backpressure
        )
        self.context_state: dict[str, Any] = {}
        self.sample_rate: int | None = None
        self._processor = BoundProcessor(definition, app_scope)
        self._executors = executors or Executors()
        self._owns_executors = executors is None
        self._workers: list[asyncio.Task[None]] = []
        self._active: dict[int, tuple[asyncio.Task[Any], Context]] = {}
        self._abandoned: dict[int, cf.Future[Any]] = {}
        self._ticket_lock = asyncio.Lock()
        self._submit_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._tickets = 0
        self._gate = _TurnGate()
        self._idle = asyncio.Condition()
        self._outstanding = 0
        self._last_seq = -1
        self._seen: deque[int] = deque(maxlen=_SEQ_MEMORY)
        self._seen_set: set[int] = set()
        self._last_accept = float("-inf")
        self._resumed = asyncio.Event()
        self._resumed.set()
        self._failure: BaseException | None = None

    # -- lifecycle -----------------------------------------------------------------------

    async def __aenter__(self) -> StreamSession:
        await self.start()
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        await self.close(drain=exc_type is None)

    async def start(self) -> None:
        if self.state is not State.CREATED:
            raise SessionClosedError(
                f"Session {self.id} was already started.", hint="Create a new session per run."
            )
        _apply_seed(self.config.seed)
        started: list[EventSink] = []
        try:
            await asyncio.to_thread(self._processor.open)
            if self.config.executor == "process":
                self._check_process_support()
                await self._executors.prepare_processes(self.definition.target)
            self.started_at = now()
            for sink in self.sinks:
                started.append(sink)
                await sink.on_start(self)
        except BaseException as exc:
            self.state = State.CLOSED
            self._failure = exc
            for sink in started:  # a recorder must not stay open because a later sink failed
                with contextlib.suppress(Exception):
                    await sink.on_close(self)
            await asyncio.to_thread(self._processor.close)
            if self._owns_executors:
                self._executors.shutdown(wait=False)
            raise
        self.state = State.RUNNING
        self._workers = [
            asyncio.create_task(self._worker(index), name=f"streamlens-{self.id}-{index}")
            for index in range(self.config.concurrency)
        ]

    async def close(self, *, drain: bool = True, timeout: float = 5.0) -> None:
        """Stop the session and release its resources. Safe to call more than once.

        With ``drain`` queued items finish first; otherwise they are counted as dropped and
        in-flight work is cancelled. ``timeout`` bounds the wait for uninterruptible threads.
        """
        async with self._close_lock:
            if self.state in (State.CLOSED, State.CREATED):
                self.state = State.CLOSED
                return
            self.state = State.CLOSING
            self._resumed.set()
            remaining = await self.queue.close(discard=not drain)
            for item in remaining:
                await self._drop(item, "session_closed")
            if not drain:
                self.cancel()
            await asyncio.gather(*self._workers, return_exceptions=True)
            self._workers.clear()
            async with self._submit_lock:
                pass  # a producer that was waiting reports its dropped input before sinks close
            stuck = [future for future in self._abandoned.values() if not future.done()]
            if stuck:
                await asyncio.wait([asyncio.wrap_future(f) for f in stuck], timeout=timeout)
            still_running = any(not future.done() for future in stuck)
            try:
                if still_running:
                    logger.warning(
                        "Session %s: a processor is still running %.1fs after close; its teardown "
                        "was skipped. Check ctx.cancelled in long loops.",
                        self.id,
                        timeout,
                    )
                else:
                    await asyncio.to_thread(self._processor.close)
            finally:
                try:
                    for sink in self.sinks:
                        await sink.on_close(self)
                finally:
                    self.state = State.CLOSED
                    if self._owns_executors:
                        self._executors.shutdown(wait=False)

    def pause(self) -> None:
        """Stop reading from the source. Items already queued are still processed."""
        self._resumed.clear()

    def resume(self) -> None:
        self._resumed.set()

    @property
    def paused(self) -> bool:
        return not self._resumed.is_set()

    def cancel(self) -> int:
        """Cancel items being processed now; the session keeps running. Returns the count."""
        for task, context in self._active.values():
            context._cancelled.set()
            task.cancel()
        return len(self._active)

    @property
    def elapsed(self) -> float:
        return now() - self.started_at if self.started_at else 0.0

    # -- input ---------------------------------------------------------------------------

    async def submit(
        self,
        value: Any,
        *,
        seq: int | None = None,
        timestamp: float | None = None,
        label: Any = None,
        encoded: tuple[str, bytes] | None = None,
        meta: dict[str, Any] | None = None,
        client_ts: float | None = None,
        trace_id: str | None = None,
    ) -> bool:
        """Offer one input. Returns ``True`` if it was queued.

        ``False`` means it was sampled out, a duplicate, late, or rejected by ``drop_newest``;
        `counters` says which.
        """
        async with self._submit_lock:  # keeps recorded order identical to queue order
            self._raise_if_unusable()
            self.counters.received += 1
            if seq is None:
                seq = self._last_seq + 1
            elif not self._check_sequence(seq):
                if seq not in self._seen_set:  # a duplicate shares the result of the original
                    await self._ignore(seq, "out_of_order", client_ts)
                return False
            self._remember(seq)
            if self._sampled_out(seq):
                self.counters.sampled_out += 1
                await self._ignore(seq, "sampled_out", client_ts)
                return False
            if isinstance(value, AudioChunk):
                self.sample_rate = value.sample_rate
            accepted = now()
            item = WorkItem(
                seq=seq,
                trace_id=trace_id or uuid.uuid4().hex[:16],
                timestamp=timestamp if timestamp is not None else accepted - self.started_at,
                accepted=accepted,
                value=value,
                label=label,
                encoded=encoded,
                meta=meta or {},
                client_ts=client_ts,
            )
            self.counters.accepted += 1
            for sink in self.sinks:
                await sink.on_input(item)
            self._outstanding += 1
            try:
                dropped = await self.queue.put(item)
            except (QueueClosed, asyncio.CancelledError) as exc:
                await self._finish_one()
                await self._drop(item, "session_closed", outstanding=False)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                if self._failure is not None:
                    raise self._failure from exc
                raise SessionClosedError(f"Session {self.id} closed while waiting.") from exc
            for victim in dropped:
                reason = (
                    "queue_full_newest"
                    if self.config.backpressure is Backpressure.DROP_NEWEST
                    else "queue_full_oldest"
                )
                await self._drop(victim, reason)
            return all(victim is not item for victim in dropped)

    async def run(
        self, items: AsyncIterator[InputItem], *, realtime: bool = False, speed: float = 1.0
    ) -> None:
        """Feed a source to exhaustion, then wait for the queue to empty.

        With ``realtime`` items are released according to their timestamps divided by ``speed``.
        """
        origin: float | None = None
        first_ts = 0.0
        async for item in items:
            if not self._resumed.is_set():
                paused_at = now()
                await self._resumed.wait()
                if origin is not None:
                    origin += now() - paused_at
            if self.state is not State.RUNNING:
                break
            if realtime and item.timestamp is not None:
                if origin is None:
                    origin, first_ts = now(), item.timestamp
                due = origin + (item.timestamp - first_ts) / speed
                # A sleep may end one clock tick early, which is 16 ms on Windows.
                while (delay := due - now()) > 0:  # noqa: ASYNC110 - waits for a time
                    await asyncio.sleep(delay)
            await self.submit(
                item.value,
                seq=item.meta.get("seq"),
                timestamp=item.timestamp,
                label=item.label,
                encoded=item.encoded,
                meta={k: v for k, v in item.meta.items() if k not in ("seq", "trace_id")},
                trace_id=item.meta.get("trace_id"),
            )
        await self.drain()

    async def drain(self) -> None:
        """Wait until every accepted item has a result."""
        async with self._idle:
            await self._idle.wait_for(lambda: self._outstanding == 0 or self._failure is not None)
        if self._failure is not None:
            raise self._failure

    def _raise_if_unusable(self) -> None:
        if self._failure is not None:
            raise self._failure
        if self.state is not State.RUNNING:
            raise SessionClosedError(
                f"Session {self.id} is {self.state.value}, not running.",
                hint="Use 'async with session:' or call start() first.",
            )

    def _check_sequence(self, seq: int) -> bool:
        if seq > self._last_seq:
            self.counters.gaps += seq - self._last_seq - 1
            return True
        if seq in self._seen_set:
            self.counters.duplicates += 1
        else:
            self.counters.out_of_order += 1
        return False

    def _remember(self, seq: int) -> None:
        if len(self._seen) == self._seen.maxlen:
            self._seen_set.discard(self._seen[0])
        self._seen.append(seq)
        self._seen_set.add(seq)
        self._last_seq = seq

    def _sampled_out(self, seq: int) -> bool:
        if self.config.sample_every > 1 and seq % self.config.sample_every != 0:
            return True
        if self.config.max_fps is not None:
            current = now()
            if current - self._last_accept < 1.0 / self.config.max_fps:
                return True
            self._last_accept = current
        return False

    async def _ignore(self, seq: int, reason: str, client_ts: float | None) -> None:
        for sink in self.sinks:
            await sink.on_ignored(seq, reason, client_ts)

    async def _drop(self, item: WorkItem, reason: str, *, outstanding: bool = True) -> None:
        self.counters.dropped += 1
        if outstanding:
            await self._finish_one()
        for sink in self.sinks:
            await sink.on_dropped(item, reason)

    async def _finish_one(self) -> None:
        async with self._idle:
            self._outstanding -= 1
            if self._outstanding == 0:
                self._idle.notify_all()

    # -- processing ----------------------------------------------------------------------

    async def _worker(self, index: int) -> None:
        try:
            while True:
                async with self._ticket_lock:
                    item = await self.queue.get()
                    ticket = self._tickets
                    self._tickets += 1
                try:
                    result = await self._process(index, ticket, item)
                    await self._gate.wait(ticket)
                    self._count(result)
                    for sink in self.sinks:
                        await sink.on_result(item, result)
                finally:
                    await self._gate.wait(ticket)
                    await self._gate.advance()
                    await self._finish_one()
        except QueueClosed:
            return
        except Exception as exc:
            # User errors become results, so anything here is a sink or engine failure.
            # Stop accepting work and surface it to submit() and drain().
            logger.exception("Session %s stopped: %s", self.id, exc)
            self._failure = exc
            await self.queue.close(discard=True)
            async with self._idle:
                self._idle.notify_all()

    def _count(self, result: ItemResult) -> None:
        name = {"ok": "completed", "error": "errors", "timeout": "timeouts"}.get(
            result.status, "cancelled"
        )
        setattr(self.counters, name, getattr(self.counters, name) + 1)

    async def _process(self, index: int, ticket: int, item: WorkItem) -> ItemResult:
        leftover = self._abandoned.pop(index, None)
        if leftover is not None and not leftover.done():
            # A timed-out thread still runs. Waiting keeps processors free of unexpected
            # concurrent calls; the delay is visible as queue time.
            await asyncio.wait([asyncio.wrap_future(leftover)])
        if self.config.executor == "process":
            await self._executors.prepare_processes(self.definition.target)
        context = Context(
            session_id=self.id,
            stream=self.definition.name,
            seq=item.seq,
            trace_id=item.trace_id,
            timestamp=item.timestamp,
            state=self.context_state,
            sample_rate=self.sample_rate,
        )
        outcome = _Outcome()
        chunks: list[Any] = []

        async def emit(value: Any) -> None:
            if outcome.first_output is None:
                outcome.first_output = now()
            await self._gate.wait(ticket)
            chunks.append(value)
            elapsed = (now() - outcome.started) * 1000.0
            for sink in self.sinks:
                await sink.on_chunk(item, len(chunks) - 1, value, elapsed)

        task = asyncio.create_task(self._execute(index, item, context, outcome, emit))
        self._active[index] = (task, context)
        status: FrameStatus = "ok"
        output: Any = None
        error: ErrorInfo | None = None
        try:
            async with asyncio.timeout(self.config.timeout):
                output = await task
        except TimeoutError as exc:
            context._cancelled.set()
            if task.done() and not task.cancelled() and task.exception() is exc:
                status, error = "error", _error_info(exc)  # raised by user code, not our limit
            else:
                status = "timeout"
                error = _error_info(
                    InferenceTimeoutError(
                        f"Processing item {item.seq} exceeded {self.config.timeout}s.",
                        hint="Raise the 'timeout' option or make the processor check "
                        "ctx.cancelled.",
                    )
                )
        except asyncio.CancelledError:
            if not context.cancelled:  # the worker itself is being cancelled
                task.cancel()
                raise
            status = "cancelled"
        except Exception as exc:
            status, error = "error", _error_info(exc)
        finally:
            self._active.pop(index, None)
        if outcome.first_output is not None:
            output = merge_chunks(self.definition.output, chunks)
        return ItemResult(
            status=status,
            output=output,
            chunks=len(chunks),
            timing=self._timing(item, outcome, context),
            error=error,
            annotations=list(context._annotations),
        )

    def _timing(self, item: WorkItem, outcome: _Outcome, context: Context) -> Timing:
        finished = now()
        started = outcome.started or finished
        first = outcome.first_output
        return Timing(
            queue_ms=max(0.0, (started - item.accepted) * 1000.0),
            preprocess_ms=outcome.preprocess * 1000.0,
            inference_ms=outcome.inference * 1000.0,
            postprocess_ms=outcome.postprocess * 1000.0,
            total_ms=(finished - item.accepted) * 1000.0,
            first_output_ms=(first - started) * 1000.0 if first is not None else None,
            stages=dict(context._stages),
        )

    async def _execute(
        self,
        index: int,
        item: WorkItem,
        context: Context,
        outcome: _Outcome,
        emit: Callable[[Any], Awaitable[None]],
    ) -> Any:
        if self.config.executor == "process":
            return await self._execute_in_process(item, outcome)

        async def offload(fn: Callable[..., T], *args: Any) -> T:
            if self.config.executor == "inline":
                return fn(*args)
            return await self._in_thread(index, fn, *args)

        style = self._processor.style
        if style in (Style.SYNC, Style.GENERATOR):
            value = await offload(self._sync_pipeline, item, context, outcome)
        else:
            if self.definition.preprocess or self._processor.conversion is not Conversion.NONE:
                prepared = await offload(self._prepare, item, outcome)
            else:
                outcome.started = now()
                prepared = item.value
            begun = now()
            value = self._processor.invoke(prepared, context)
            if inspect.isawaitable(value):
                value = await value
            outcome.inference += now() - begun

        if inspect.isawaitable(value):  # a plain function that returned a coroutine
            begun = now()
            value = await value
            outcome.inference += now() - begun
        if isinstance(value, Iterator):
            try:
                while True:
                    begun = now()
                    chunk = await offload(next, value, _SENTINEL)
                    outcome.inference += now() - begun
                    if chunk is _SENTINEL:
                        return None
                    await emit(await offload(self._finish, chunk, outcome))
            finally:
                close = getattr(value, "close", None)
                if close is not None and self._abandoned.get(index) is None:
                    close()
        if isinstance(value, AsyncIterator):
            try:
                begun = now()
                async for chunk in value:
                    outcome.inference += now() - begun
                    await emit(self._finish(chunk, outcome))
                    begun = now()
                outcome.inference += now() - begun
                return None
            finally:
                aclose = getattr(value, "aclose", None)
                if aclose is not None:
                    await aclose()
        if style is Style.ASYNC and self.definition.postprocess:
            return await offload(self._finish, value, outcome)
        if outcome.finished:
            return value  # already normalized inside the worker thread
        return self._finish(value, outcome)

    def _prepare(self, item: WorkItem, outcome: _Outcome) -> Any:
        outcome.started = begun = now()
        value = item.value
        for stage in self.definition.preprocess:
            value = stage(value)
        value = convert_input(value, self._processor.conversion)
        outcome.preprocess += now() - begun
        return value

    def _sync_pipeline(self, item: WorkItem, context: Context, outcome: _Outcome) -> Any:
        """Run every stage in one worker hop so timings exclude thread hand-offs."""
        value = self._prepare(item, outcome)
        begun = now()
        value = self._processor.invoke(value, context)
        outcome.inference += now() - begun
        if inspect.isawaitable(value) or isinstance(value, (Iterator, AsyncIterator)):
            return value
        value = self._finish(value, outcome)
        outcome.finished = True
        return value

    def _finish(self, value: Any, outcome: _Outcome) -> Any:
        begun = now()
        for stage in self.definition.postprocess:
            value = stage(value)
        value = normalize_output(self.definition.output, value, sample_rate=self.sample_rate)
        outcome.postprocess += now() - begun
        return value

    async def _in_thread(self, index: int, fn: Callable[..., T], *args: Any) -> T:
        context = contextvars.copy_context()
        future = self._executors.threads.submit(context.run, fn, *args)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            # wrap_future cancelled the future if it had not started. A running thread cannot
            # be interrupted, so remember it instead of pretending it stopped.
            if not future.done():
                self._abandoned[index] = future
            raise

    async def _execute_in_process(self, item: WorkItem, outcome: _Outcome) -> Any:
        definition = self.definition
        while True:
            pool = self._executors.processes
            outcome.started = now()
            try:
                future = pool.submit(
                    _process_entry,
                    definition.target,
                    definition.preprocess,
                    definition.postprocess,
                    self._processor.conversion,
                    definition.output,
                    self.sample_rate,
                    item.value,
                )
                value, durations = await asyncio.wrap_future(future)
                break
            except asyncio.CancelledError:
                if not future.done():  # unlike a thread, a process can be stopped
                    self._executors.retire_processes(pool, kill=True)
                raise
            except BrokenProcessPool as exc:
                if self._executors.was_killed(pool):
                    continue  # another item was stopped; this one did nothing wrong
                self._executors.retire_processes(pool)
                raise ProcessorCrashedError(
                    f"The worker process died while processing item {item.seq}.",
                    hint="Typical causes are a crash in native code and running out of memory.",
                ) from exc
        outcome.preprocess, outcome.inference, outcome.postprocess = durations
        return value

    def _check_process_support(self) -> None:
        processor = self._processor
        if (
            processor.style is not Style.SYNC
            or processor.needs_context
            or processor.has_dependencies
            or processor._instance is not None
        ):
            raise ConfigurationError(
                f"Stream '{self.definition.name}' cannot use executor='process'.",
                hint="Process execution supports plain synchronous functions without Context, "
                "Depends, generators, or per-session state. Use executor='thread' instead.",
            )
        try:
            pickle.dumps(
                (self.definition.target, self.definition.preprocess, self.definition.postprocess)
            )
        except Exception as exc:
            raise ConfigurationError(
                f"Stream '{self.definition.name}' cannot be sent to a worker process: {exc}",
                hint="Define the function at module level; lambdas and closures do not pickle.",
            ) from exc


def _import_target(target: Any) -> None:
    """Unpickling the argument imported it. Linger, so that every worker gets one of these."""
    time.sleep(0.02)


def _process_entry(
    target: Callable[[Any], Any],
    preprocess: tuple[Stage, ...],
    postprocess: tuple[Stage, ...],
    conversion: Conversion,
    output: str,
    sample_rate: int | None,
    value: Any,
) -> tuple[Any, tuple[float, float, float]]:
    t0 = now()
    for stage in preprocess:
        value = stage(value)
    value = convert_input(value, conversion)
    t1 = now()
    value = target(value)
    t2 = now()
    for stage in postprocess:
        value = stage(value)
    value = normalize_output(output, value, sample_rate=sample_rate)
    return value, (t1 - t0, t2 - t1, now() - t2)


def _error_info(exc: BaseException) -> ErrorInfo:
    # Drop the frames that belong to the engine; users care about their own code.
    frames = [
        frame
        for frame in traceback.extract_tb(exc.__traceback__)
        if os.path.join("streamlens", "runtime") not in frame.filename
        and "concurrent" + os.sep + "futures" not in frame.filename
    ]
    text = "".join(traceback.format_list(frames[-20:]))
    return ErrorInfo(
        code=exc.code if isinstance(exc, StreamLensError) else "processor_error",
        message=redact(str(exc) or type(exc).__name__)[:4000],
        exception=type(exc).__name__,
        traceback=redact(text)[-8000:] or None,
    )


def _apply_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
