"""A bounded asyncio queue with explicit overflow behaviour."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Generic, TypeVar

from streamlens.config import Backpressure

T = TypeVar("T")


class QueueClosed(Exception):
    """Raised by ``get`` once the queue is closed and empty, and by ``put`` after closing."""


class BoundedQueue(Generic[T]):
    """FIFO queue that never holds more than ``capacity`` items.

    ``put`` returns the items that were discarded, so callers can account for every drop.
    The queue belongs to a single event loop and is not thread-safe.
    """

    def __init__(self, capacity: int, policy: Backpressure = Backpressure.DROP_OLDEST) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.policy = Backpressure(policy)
        self.high_watermark = 0
        self._items: deque[T] = deque()
        self._closed = False
        lock = asyncio.Lock()
        self._readable = asyncio.Condition(lock)
        self._writable = asyncio.Condition(lock)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def closed(self) -> bool:
        return self._closed

    async def put(self, item: T) -> list[T]:
        """Add ``item``; return discarded items (possibly ``item`` itself)."""
        async with self._readable:
            if self._closed:
                raise QueueClosed
            dropped: list[T] = []
            if len(self._items) >= self.capacity:
                if self.policy is Backpressure.DROP_NEWEST:
                    return [item]
                if self.policy is Backpressure.DROP_OLDEST:
                    dropped.append(self._items.popleft())
                else:
                    await self._writable.wait_for(
                        lambda: self._closed or len(self._items) < self.capacity
                    )
                    if self._closed:
                        raise QueueClosed
            self._items.append(item)
            self.high_watermark = max(self.high_watermark, len(self._items))
            self._readable.notify()
            return dropped

    async def get(self) -> T:
        async with self._readable:
            await self._readable.wait_for(lambda: self._items or self._closed)
            if not self._items:
                raise QueueClosed
            item = self._items.popleft()
            self._writable.notify()
            return item

    async def close(self, *, discard: bool = False) -> list[T]:
        """Stop accepting items. With ``discard`` the remaining items are returned, not served."""
        async with self._readable:
            self._closed = True
            remaining = list(self._items) if discard else []
            if discard:
                self._items.clear()
            self._readable.notify_all()
            self._writable.notify_all()
            return remaining
