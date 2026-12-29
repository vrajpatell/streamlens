from __future__ import annotations

import asyncio
import gc
import os
import random
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.config import RuntimeConfig
from streamlens.core.app import definition_of
from streamlens.errors import ConfigurationError, SessionClosedError
from streamlens.recording import Recorder
from streamlens.replay.engine import MemoryRecorder
from streamlens.runtime.engine import EventSink, Executors, ItemResult, StreamSession, WorkItem


def make(processor: Any, *, output: str = "json", **config: Any) -> tuple[Any, MemoryRecorder]:
    sink = MemoryRecorder()
    session = StreamSession(
        definition_of(processor, output=output),
        config=RuntimeConfig.build(**config),
        sinks=[sink],
    )
    return session, sink


async def feed(processor: Any, values: list[Any], **options: Any) -> MemoryRecorder:
    options.setdefault("backpressure", "block")
    session, sink = make(processor, **options)
    async with session:
        for value in values:
            await session.submit(value)
        await session.drain()
    return sink


def outputs(sink: MemoryRecorder) -> list[Any]:
    return [frame.output for frame in sink.frames]


# -- execution styles --------------------------------------------------------------------


def double(value: int) -> int:
    return value * 2


async def double_async(value: int) -> int:
    await asyncio.sleep(0)
    return value * 2


class CallableDouble:
    def __call__(self, value: int) -> int:
        return value * 2


class AsyncCallableDouble:
    async def __call__(self, value: int) -> int:
        return value * 2


class Stateful:
    def setup(self) -> None:
        self.factor = 2

    def process(self, value: int) -> int:
        return value * self.factor


@pytest.mark.parametrize(
    "processor",
    [double, double_async, CallableDouble(), AsyncCallableDouble(), Stateful, Stateful(),
     lambda v: v * 2, lambda v: double_async(v)],
    ids=["sync", "async", "callable", "async-callable", "class", "instance", "lambda",
         "returns-coroutine"],
)  # fmt: skip
async def test_every_callable_style_produces_the_same_result(processor: Any) -> None:
    assert outputs(await feed(processor, [1, 2, 3])) == [2, 4, 6]


def words(text: str) -> Iterator[str]:
    yield from text.split()


async def words_async(text: str) -> AsyncIterator[str]:
    for word in text.split():
        yield word


@pytest.mark.parametrize("processor", [words, words_async, lambda t: words(t)])
async def test_generators_stream_chunks_and_join_text(processor: Any) -> None:
    chunks: list[tuple[int, str]] = []

    class Watch(EventSink):
        async def on_chunk(self, item: WorkItem, index: int, value: Any, elapsed: float) -> None:
            chunks.append((index, value))
            assert elapsed >= 0

    session, sink = make(processor, output="text")
    session.sinks.append(Watch())
    async with session:
        await session.submit("a bc d")
        await session.drain()
    assert chunks == [(0, "a"), (1, "bc"), (2, "d")]
    [frame] = sink.frames
    assert frame.output == "abcd"
    assert frame.record.chunks == 3
    assert frame.timing is not None and frame.timing.first_output_ms is not None


async def test_empty_generator_completes_without_output() -> None:
    def nothing(_: str) -> Iterator[str]:
        yield from ()

    [frame] = (await feed(nothing, ["x"], output="text")).frames
    assert (frame.status, frame.output) == ("ok", None)


async def test_process_executor_runs_in_another_process() -> None:
    sink = await feed(worker_pid, [1], executor="process")
    import os

    assert sink.frames[0].output != os.getpid()


def worker_pid(_: int) -> int:
    import os

    return os.getpid()


def misbehave(value: str) -> str:
    if value == "hang":
        time.sleep(60)
    if value == "crash":
        os._exit(1)
    return value


async def test_hanging_and_crashing_processes_are_replaced() -> None:
    started = time.monotonic()
    sink = await feed(misbehave, ["a", "hang", "b", "crash", "c"], executor="process", timeout=1.0)
    assert [f.status for f in sink.ordered()] == ["ok", "timeout", "ok", "error", "ok"]
    assert sink.ordered()[3].error.code == "processor_crashed"
    assert time.monotonic() - started < 20  # did not wait for the hanging call


async def test_stopping_a_process_does_not_fail_other_sessions() -> None:
    executors = Executors(max_processes=2)
    recorders = [MemoryRecorder(), MemoryRecorder()]
    config = RuntimeConfig.build(executor="process", timeout=1.0, backpressure="block")
    definition = definition_of(misbehave, input="json", output="json")
    sessions = [
        StreamSession(definition, config=config, sinks=[sink], executors=executors)
        for sink in recorders
    ]
    try:
        async with sessions[0] as stuck, sessions[1] as healthy:
            await stuck.submit("hang")
            for index in range(300):
                await healthy.submit(str(index))
                await asyncio.sleep(0.005)
    finally:
        executors.shutdown()
    assert [f.status for f in recorders[0].ordered()] == ["timeout"]
    assert [f.output for f in recorders[1].ordered()] == [str(i) for i in range(300)]


def test_script_without_main_guard_gets_a_useful_error(tmp_path: Path) -> None:
    script = tmp_path / "script.py"
    script.write_text(
        "import streamlens as sl\n"
        "def f(v): return v\n"
        "result = sl.benchmark(f, [1], input='json', executor='process')\n"
    )
    done = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=60)
    assert done.returncode != 0
    assert "__name__ == '__main__'" in done.stderr


async def test_process_executor_rejects_unsupported_processors() -> None:
    for processor in (words, Stateful, lambda v: v):
        session, _ = make(processor, executor="process", output="json")
        with pytest.raises(ConfigurationError, match=r"process|worker"):
            await session.start()


async def test_sync_processors_do_not_block_the_event_loop() -> None:
    session, _ = make(lambda v: time.sleep(0.2))
    ticks = 0
    async with session:
        await session.submit(1)
        drain = asyncio.create_task(session.drain())
        while not drain.done():
            await asyncio.sleep(0.005)
            ticks += 1
    assert ticks >= 10


# -- context and dependencies ------------------------------------------------------------


async def test_context_carries_metadata_state_and_timings() -> None:
    def processor(value: int, ctx: sl.Context) -> dict[str, Any]:
        ctx.state["total"] = ctx.state.get("total", 0) + value
        with ctx.stage("custom"):
            pass
        ctx.annotate("seen", value)
        return {"seq": ctx.seq, "total": ctx.state["total"]}

    sink = await feed(processor, [5, 6])
    assert outputs(sink) == [{"seq": 0, "total": 5}, {"seq": 1, "total": 11}]
    assert "custom" in sink.frames[0].timing.stages  # type: ignore[union-attr]


async def test_state_is_isolated_between_concurrent_sessions() -> None:
    app = sl.App()

    @app.stream
    def accumulate(value: int, ctx: sl.Context) -> int:
        ctx.state["sum"] = ctx.state.get("sum", 0) + value
        return int(ctx.state["sum"])

    async def client(step: int) -> list[Any]:
        sink = MemoryRecorder()
        async with app.open_session(sinks=[sink], backpressure="block") as session:
            for _ in range(20):
                await session.submit(step)
                await asyncio.sleep(0)
            await session.drain()
        return outputs(sink)

    results = await asyncio.gather(*(client(step) for step in range(1, 9)))
    for step, result in enumerate(results, start=1):
        assert result == [step * n for n in range(1, 21)]
    app.close()


async def test_stateful_classes_get_one_instance_per_session_and_teardown() -> None:
    events: list[str] = []

    class Tracked:
        def setup(self) -> None:
            events.append("setup")

        def process(self, value: int) -> int:
            return id(self)

        def teardown(self) -> None:
            events.append("teardown")

    first, second = await feed(Tracked, [1, 2]), await feed(Tracked, [1])
    assert outputs(first)[0] == outputs(first)[1]
    assert events == ["setup", "teardown"] * 2
    assert len(second.frames) == 1


async def test_dependency_scopes_and_teardown() -> None:
    log: list[str] = []

    def per_session() -> Iterator[object]:
        log.append("open")
        yield object()
        log.append("close")

    def per_app() -> object:
        log.append("app")
        return object()

    app = sl.App()

    @app.stream
    def processor(
        value: int,
        a: object = sl.Depends(per_session),
        b: object = sl.Depends(per_app, scope="app"),
    ) -> list[int]:
        return [id(a), id(b)]

    seen = []
    for _ in range(2):
        sink = MemoryRecorder()
        async with app.open_session(sinks=[sink]) as session:
            await session.submit(1)
            await session.drain()
        seen.append(sink.frames[0].output)
    assert log == ["open", "app", "close", "open", "close"]
    assert seen[0][1] == seen[1][1]
    app.close()


# -- errors, timeouts, cancellation ------------------------------------------------------


async def test_errors_are_results_and_do_not_stop_the_stream() -> None:
    def fragile(value: int) -> float:
        return 10 / value

    sink = await feed(fragile, [5, 0, 2])
    assert [frame.status for frame in sink.frames] == ["ok", "error", "ok"]
    error = sink.frames[1].error
    assert error is not None
    assert error.exception == "ZeroDivisionError"
    assert error.traceback is not None and "fragile" in error.traceback
    assert "runtime/engine.py" not in error.traceback


async def test_error_messages_are_redacted() -> None:
    def leaky(_: int) -> None:
        raise RuntimeError("401 for hf_abcdefghijklmnop and api_key=supersecret")

    [frame] = (await feed(leaky, [1])).frames
    assert frame.error is not None
    assert "abcdefgh" not in frame.error.message
    assert "supersecret" not in frame.error.message


async def test_invalid_output_reports_how_to_fix_it() -> None:
    [frame] = (await feed(lambda v: object(), [1], output="image")).frames
    assert frame.error is not None and "How to fix it" in frame.error.message


@pytest.mark.parametrize("kind", ["async", "thread"])
async def test_timeout_marks_the_item_and_continues(kind: str) -> None:
    async def slow_async(value: int) -> int:
        await asyncio.sleep(5 if value else 0)
        return value

    def slow_thread(value: int) -> int:
        time.sleep(0.25 if value else 0)
        return value

    processor = slow_async if kind == "async" else slow_thread
    sink = await feed(processor, [1, 0], timeout=0.05)
    assert [frame.status for frame in sink.frames] == ["timeout", "ok"]


async def test_timed_out_thread_never_overlaps_the_next_call() -> None:
    active = peak = 0

    def slow(value: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        time.sleep(0.1)
        active -= 1
        return value

    await feed(slow, [1, 2, 3], timeout=0.02)
    assert peak == 1


async def test_user_timeout_error_is_not_mistaken_for_ours() -> None:
    def raises(_: int) -> None:
        raise TimeoutError("upstream")

    [frame] = (await feed(raises, [1], timeout=5)).frames
    assert (frame.status, frame.error.message) == ("error", "upstream")  # type: ignore[union-attr]


async def test_cancel_stops_current_item_only() -> None:
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def generate(prompt: str) -> AsyncIterator[str]:
        try:
            yield "first"
            started.set()
            await asyncio.sleep(30 if prompt == "long" else 0)
            yield "last"
        finally:
            cleaned.set()

    session, sink = make(generate, output="text")
    async with session:
        await session.submit("long")
        await started.wait()
        assert session.cancel() == 1
        await session.submit("short")
        await session.drain()
    assert cleaned.is_set()
    assert [(f.status, f.output) for f in sink.frames] == [
        ("cancelled", "first"),
        ("ok", "firstlast"),
    ]


async def test_context_cancelled_lets_threads_stop_early() -> None:
    running, stopped = threading.Event(), threading.Event()

    def loop(_: int, ctx: sl.Context) -> None:
        running.set()
        while not ctx.cancelled:
            time.sleep(0.005)
        stopped.set()

    session, _ = make(loop)
    await session.start()
    await session.submit(1)
    await asyncio.to_thread(running.wait, 5)
    await session.close(drain=False)
    assert stopped.is_set()


# -- ordering and flow control -----------------------------------------------------------


async def test_concurrent_workers_keep_output_order() -> None:
    async def jitter(value: int) -> int:
        await asyncio.sleep(random.random() * 0.01)
        return value

    session, sink = make(jitter, concurrency=8, queue_size=64, backpressure="block")
    async with session:
        for value in range(60):
            await session.submit(value)
        await session.drain()
    assert outputs(sink) == list(range(60))


async def test_overload_drops_are_counted_and_bounded() -> None:
    depth = 0

    class Watch(EventSink):
        async def on_input(self, item: WorkItem) -> None:
            nonlocal depth
            depth = max(depth, len(session.queue))

    session, sink = make(lambda v: time.sleep(0.01) or v, queue_size=4)
    session.sinks.append(Watch())
    async with session:
        for value in range(100):
            await session.submit(value)
            await asyncio.sleep(0.001)
        await session.drain()
    c = session.counters
    assert depth <= 4 and session.queue.high_watermark <= 4
    assert c.accepted == 100 == c.completed + c.dropped
    assert c.dropped == sum(f.status == "dropped" for f in sink.frames) > 0
    assert sink.frames[-1].output == 99  # drop_oldest keeps the freshest frame


async def test_sequence_problems_are_observable() -> None:
    session, _ = make(lambda v: v)
    async with session:
        assert await session.submit("a", seq=0)
        assert await session.submit("b", seq=5)
        assert not await session.submit("b", seq=5)
        assert not await session.submit("late", seq=3)
        await session.drain()
    c = session.counters
    assert (c.gaps, c.duplicates, c.out_of_order, c.completed) == (4, 1, 1, 2)


async def test_sampling_by_count_and_rate() -> None:
    sink = await feed(lambda v: v, list(range(10)), sample_every=3)
    assert outputs(sink) == [0, 3, 6, 9]
    session, _ = make(lambda v: v, max_fps=1)
    async with session:
        for value in range(5):
            await session.submit(value)
        await session.drain()
    assert session.counters.sampled_out == 4


async def test_pause_holds_the_source() -> None:
    async def source() -> AsyncIterator[sl.InputItem]:
        for value in range(5):
            yield sl.InputItem(value)

    session, _ = make(lambda v: v, backpressure="block")
    async with session:
        session.pause()
        run = asyncio.create_task(session.run(source()))
        await asyncio.sleep(0.02)
        assert session.counters.received == 0 and session.paused
        session.resume()
        await run
    assert session.counters.completed == 5


async def test_realtime_pacing_follows_timestamps() -> None:
    async def source() -> AsyncIterator[sl.InputItem]:
        for index in range(5):
            yield sl.InputItem(index, timestamp=index * 0.1)

    for speed, expected in ((1.0, 0.4), (4.0, 0.1)):
        session, _ = make(lambda v: v)
        async with session:
            started = time.perf_counter()
            await session.run(source(), realtime=True, speed=speed)
            elapsed = time.perf_counter() - started
        assert expected <= elapsed < expected + 0.15


# -- lifecycle ---------------------------------------------------------------------------


async def test_lifecycle_misuse_is_reported() -> None:
    session, _ = make(lambda v: v)
    with pytest.raises(SessionClosedError, match="not running"):
        await session.submit(1)
    await session.start()
    with pytest.raises(SessionClosedError, match="already started"):
        await session.start()
    await session.close()
    await session.close()
    with pytest.raises(SessionClosedError):
        await session.submit(1)


async def test_close_without_drain_accounts_for_queued_items() -> None:
    gate = threading.Event()
    session, sink = make(lambda v: gate.wait(5), queue_size=8)
    await session.start()
    for value in range(5):
        await session.submit(value)
    await asyncio.sleep(0.05)
    asyncio.get_running_loop().call_later(0.05, gate.set)
    await session.close(drain=False)
    assert session.counters.cancelled == 1
    assert session.counters.dropped == 4
    assert {f.record.drop_reason for f in sink.frames if f.status == "dropped"} == {
        "session_closed"
    }


async def test_failing_sink_stops_the_session_loudly() -> None:
    class Broken(EventSink):
        async def on_result(self, item: WorkItem, result: ItemResult) -> None:
            raise OSError("disk full")

    session, _ = make(lambda v: v)
    session.sinks.append(Broken())
    await session.start()
    await session.submit(1)
    with pytest.raises(OSError, match="disk full"):
        await session.drain()
    with pytest.raises(OSError, match="disk full"):
        await session.submit(2)
    await session.close()


async def test_failed_setup_releases_everything() -> None:
    class Broken:
        def setup(self) -> None:
            raise RuntimeError("no weights")

        def process(self, value: int) -> int:
            return value

    session, _ = make(Broken)
    before = threading.active_count()
    with pytest.raises(RuntimeError, match="no weights"):
        await session.start()
    assert threading.active_count() <= before + 1  # asyncio's own helper thread


async def test_closed_sessions_are_garbage_collected() -> None:
    async def once() -> weakref.ref[Any]:
        session, _ = make(double)
        async with session:
            await session.submit(np.zeros(10))
            await session.drain()
        return weakref.ref(session)

    reference = await once()
    gc.collect()
    assert reference() is None


async def test_seed_makes_random_processors_repeatable() -> None:
    runs = [
        outputs(await feed(lambda v: [random.random(), float(np.random.rand())], [1, 2], seed=3))
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


async def test_sinks_are_closed_when_a_later_one_cannot_start(store: sl.Store) -> None:
    class Unavailable(EventSink):
        async def on_start(self, session: StreamSession) -> None:
            raise RuntimeError("no connection")

    recorder = Recorder(store, "half-started")
    session = StreamSession(definition_of(double, input="json"), sinks=[recorder, Unavailable()])
    with pytest.raises(RuntimeError, match="no connection"):
        await session.start()
    assert store.resolve("half-started").status == "failed"


async def test_closing_while_a_producer_waits_records_every_input(store: sl.Store) -> None:
    release = asyncio.Event()

    async def wait(value: int) -> int:
        await release.wait()
        return value

    class SlowToHearAboutDrops(EventSink):
        async def on_dropped(self, item: WorkItem, reason: str) -> None:
            await asyncio.sleep(0.2 if item.seq == 2 else 0)

    recorder = Recorder(store, "closing")
    config = RuntimeConfig.build(backpressure="block", queue_size=1)
    session = StreamSession(
        definition_of(wait, input="json"),
        config=config,
        sinks=[SlowToHearAboutDrops(), recorder],
    )
    await session.start()
    producers = [asyncio.create_task(session.submit(i)) for i in range(3)]
    await asyncio.sleep(0.05)
    await session.close(drain=False)
    results = await asyncio.gather(*producers, return_exceptions=True)
    assert results[:2] == [True, True]
    assert isinstance(results[2], SessionClosedError)
    recorded = sl.load_session("closing", store=store)
    assert [f.status for f in recorded.frames()] == ["cancelled", "dropped", "dropped"]
    assert recorded.verify().ok


async def test_pausing_a_source_keeps_the_original_spacing() -> None:
    session, sink = make(double)
    arrivals: list[float] = []

    async def source() -> AsyncIterator[sl.InputItem]:
        for index in range(4):
            yield sl.InputItem(index, timestamp=index * 0.05)

    class Clock(EventSink):
        async def on_input(self, item: WorkItem) -> None:
            arrivals.append(time.perf_counter())
            if item.seq == 1:
                session.pause()

    session.sinks.append(Clock())
    async with session:
        running = asyncio.create_task(session.run(source(), realtime=True))
        await asyncio.sleep(0.3)
        assert len(arrivals) == 2 and session.paused
        session.resume()
        await running
    gaps = np.diff(arrivals)
    assert gaps[1] > 0.15  # the pause
    assert gaps[2] > 0.03  # no rush to catch up afterwards
    assert len(sink.frames) == 4


async def test_closing_ends_a_paused_source() -> None:
    session, sink = make(double)

    async def endless() -> AsyncIterator[sl.InputItem]:
        while True:
            yield sl.InputItem(1)

    await session.start()
    session.pause()
    running = asyncio.create_task(session.run(endless()))
    await asyncio.sleep(0.02)
    await session.close()
    await asyncio.wait_for(running, 2)
    assert sink.frames == []


async def test_stuck_thread_does_not_block_closing(caplog: pytest.LogCaptureFixture) -> None:
    release = threading.Event()
    torn_down: list[bool] = []

    class Stuck:
        def process(self, value: int) -> int:
            release.wait(10)
            return value

        def teardown(self) -> None:
            torn_down.append(True)

    session, _ = make(Stuck, timeout=0.05)
    await session.start()
    await session.submit(1)
    await session.drain()
    started = time.perf_counter()
    try:
        await session.close(timeout=0.1)
        assert time.perf_counter() - started < 2
        assert "still running" in caplog.text
        assert not torn_down  # the thread may still use what teardown would release
    finally:
        release.set()


async def test_inline_generators_and_async_postprocessing() -> None:
    sink = await feed(words, ["a b"], output="text", executor="inline")
    assert outputs(sink) == ["".join(words("a b"))]
    app = sl.App()
    app.stream(double_async, name="next", postprocess=[lambda v: v + 1])
    recorder = MemoryRecorder()
    async with StreamSession(app.get("next"), sinks=[recorder]) as session:
        await session.submit(1)
    assert outputs(recorder) == [3]


async def test_rate_limit_accepts_again_after_the_interval() -> None:
    session, _ = make(double, max_fps=20)
    async with session:
        assert await session.submit(1)
        accepted = time.perf_counter()
        assert not await session.submit(2)
        # Sleeping is up to 16 ms too short on Windows, so ask the clock that the limit uses.
        while time.perf_counter() - accepted < 0.05:
            await asyncio.sleep(0.01)
        assert await session.submit(3)
    assert session.counters.sampled_out == 1
