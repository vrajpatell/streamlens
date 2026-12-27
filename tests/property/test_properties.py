from __future__ import annotations

import asyncio
import itertools
import tempfile
from typing import Any

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import streamlens as sl
from streamlens.config import Backpressure, RuntimeConfig
from streamlens.core.app import definition_of
from streamlens.errors import PayloadError
from streamlens.outputs.codec import decode_array, digest, encode_array, encode_png
from streamlens.outputs.normalize import normalize_output, to_jsonable
from streamlens.profiling.stats import summarize
from streamlens.replay import compare_outputs
from streamlens.replay.engine import MemoryRecorder
from streamlens.runtime.engine import StreamSession
from streamlens.runtime.queue import BoundedQueue

scalars = st.none() | st.booleans() | st.integers(-(2**53), 2**53) | st.text(max_size=20)
json_values = st.recursive(
    scalars | st.floats(allow_nan=False, allow_infinity=False),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=8), inner),
    max_leaves=15,
)
arrays = hnp.arrays(
    dtype=st.sampled_from([np.uint8, np.int32, np.float32, np.float64, np.bool_]),
    shape=hnp.array_shapes(min_dims=0, max_dims=4, min_side=0, max_side=6),
)


@given(arrays)
def test_array_encoding_round_trips(array: np.ndarray) -> None:
    decoded = decode_array(encode_array(array))
    assert decoded.dtype == array.dtype and decoded.shape == array.shape
    np.testing.assert_array_equal(decoded, array)
    assert digest(decoded) == digest(array)


@given(st.binary(max_size=200))
def test_garbage_never_decodes_into_something_else(data: bytes) -> None:
    try:
        decode_array(data)
    except PayloadError:
        return
    raise AssertionError("garbage was accepted")


@given(json_values)
def test_jsonable_is_idempotent_and_equal_to_itself(value: Any) -> None:
    converted = to_jsonable(value)
    assert to_jsonable(converted) == converted
    assert compare_outputs("json", converted, converted)[0] is None


@given(
    hnp.arrays(np.uint8, st.tuples(st.integers(1, 9), st.integers(1, 9), st.just(3))),
)
def test_png_writer_matches_pillow(image: np.ndarray) -> None:
    import io

    from PIL import Image

    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(encode_png(image)))), image)


@given(st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=200))
def test_statistics_match_their_definitions(samples: list[float]) -> None:
    result = summarize(samples)
    assert result is not None
    assert result.count == len(samples)
    assert result.min == min(samples) and result.max == max(samples)
    tolerance = 1e-6 * max(1.0, abs(result.max), abs(result.min))
    ordered = [result.min, result.p50, result.p90, result.p95, result.p99, result.max]
    assert all(a <= b + tolerance for a, b in itertools.pairwise(ordered))
    assert abs(result.mean - np.mean(samples)) <= tolerance
    assert result.median == result.p50
    assert summarize([]) is None


@given(
    capacity=st.integers(1, 5),
    policy=st.sampled_from([Backpressure.DROP_NEWEST, Backpressure.DROP_OLDEST]),
    actions=st.lists(st.sampled_from(["put", "get"]), max_size=60),
)
def test_queue_invariants(capacity: int, policy: Backpressure, actions: list[str]) -> None:
    async def scenario() -> None:
        queue = BoundedQueue[int](capacity, policy)
        served: list[int] = []
        dropped: list[int] = []
        offered = 0
        for action in actions:
            if action == "put":
                dropped += await queue.put(offered)
                offered += 1
            elif len(queue):
                served.append(await queue.get())
            assert len(queue) <= capacity
            assert offered == len(served) + len(dropped) + len(queue)
        rest = await queue.close(discard=True)
        assert sorted(served + dropped + rest) == list(range(offered))
        assert served == sorted(served)

    asyncio.run(scenario())


@settings(deadline=None, max_examples=40)
@given(
    sequence=st.lists(st.integers(0, 30), max_size=40),
    capacity=st.integers(1, 6),
    policy=st.sampled_from(list(Backpressure)),
    concurrency=st.integers(1, 4),
    failing=st.sets(st.integers(0, 30)),
)
def test_every_input_is_accounted_for_once(
    sequence: list[int],
    capacity: int,
    policy: Backpressure,
    concurrency: int,
    failing: set[int],
) -> None:
    async def processor(value: int) -> int:
        await asyncio.sleep(0)
        if value in failing:
            raise ValueError(value)
        return value

    async def scenario() -> None:
        sink = MemoryRecorder()
        session = StreamSession(
            definition_of(processor),
            config=RuntimeConfig.build(
                queue_size=capacity, backpressure=policy, concurrency=concurrency
            ),
            sinks=[sink],
        )
        async with session:
            for value in sequence:
                await session.submit(value, seq=value)
            await session.drain()
        c = session.counters
        assert c.received == len(sequence) == c.accepted + c.duplicates + c.out_of_order
        assert c.accepted == c.completed + c.errors + c.dropped
        results = [f for f in sink.frames if f.status != "dropped"]
        assert [f.seq for f in results] == sorted(f.seq for f in results)
        assert len({f.seq for f in sink.frames}) == len(sink.frames) == c.accepted
        assert session.queue.high_watermark <= capacity
        for frame in results:
            assert frame.status == ("error" if frame.seq in failing else "ok")

    asyncio.run(scenario())


@settings(deadline=None, max_examples=15, suppress_health_check=[HealthCheck.too_slow])
@given(values=st.lists(json_values, min_size=1, max_size=8), seqs=st.data())
def test_recorded_sessions_replay_in_order(values: list[Any], seqs: Any) -> None:
    gaps = seqs.draw(st.lists(st.integers(1, 5), min_size=len(values), max_size=len(values)))
    numbers = [sum(gaps[: i + 1]) for i in range(len(gaps))]
    items = [sl.InputItem(v, meta={"seq": n}) for v, n in zip(values, numbers, strict=True)]
    with tempfile.TemporaryDirectory() as directory:
        store = sl.Store(directory)
        with sl.record("property", store=store) as recording:
            session = recording.run(lambda v: v, source=items, input="json")
        result = session.replay(lambda v: v)
        assert [f.seq for f in result] == numbers
        assert result.outputs == [normalize_output("json", v) for v in values]
        assert result.report.verdict == "match"
