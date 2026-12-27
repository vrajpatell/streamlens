from __future__ import annotations

import asyncio

import pytest

from streamlens.config import Backpressure
from streamlens.runtime.queue import BoundedQueue, QueueClosed


async def test_drop_oldest_returns_the_evicted_item() -> None:
    queue = BoundedQueue[int](2, Backpressure.DROP_OLDEST)
    assert await queue.put(1) == []
    assert await queue.put(2) == []
    assert await queue.put(3) == [1]
    assert [await queue.get(), await queue.get()] == [2, 3]
    assert queue.high_watermark == 2


async def test_drop_newest_rejects_the_incoming_item() -> None:
    queue = BoundedQueue[int](1, Backpressure.DROP_NEWEST)
    await queue.put(1)
    assert await queue.put(2) == [2]
    assert await queue.get() == 1


async def test_block_waits_for_space() -> None:
    queue = BoundedQueue[int](1, Backpressure.BLOCK)
    await queue.put(1)
    waiting = asyncio.create_task(queue.put(2))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    assert await queue.get() == 1
    assert await waiting == []
    assert await queue.get() == 2


async def test_cancelled_put_leaves_the_queue_usable() -> None:
    queue = BoundedQueue[int](1, Backpressure.BLOCK)
    await queue.put(1)
    waiting = asyncio.create_task(queue.put(2))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert await queue.get() == 1
    await queue.put(3)
    assert await queue.get() == 3


async def test_close_serves_remaining_items_then_signals_the_end() -> None:
    queue = BoundedQueue[int](4)
    await queue.put(1)
    await queue.close()
    assert await queue.get() == 1
    with pytest.raises(QueueClosed):
        await queue.get()
    with pytest.raises(QueueClosed):
        await queue.put(2)


async def test_close_wakes_blocked_producers_and_consumers() -> None:
    full, empty = BoundedQueue[int](1, Backpressure.BLOCK), BoundedQueue[int](1)
    await full.put(1)
    producer, consumer = asyncio.create_task(full.put(2)), asyncio.create_task(empty.get())
    await asyncio.sleep(0)
    assert await full.close(discard=True) == [1]
    await empty.close()
    for task in (producer, consumer):
        with pytest.raises(QueueClosed):
            await task


def test_capacity_must_be_positive() -> None:
    with pytest.raises(ValueError, match="capacity"):
        BoundedQueue[int](0)
