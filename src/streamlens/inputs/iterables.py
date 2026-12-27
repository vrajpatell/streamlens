from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
from typing import Any, cast

from streamlens.core.types import InputItem


class IterableSource:
    """Wrap a Python iterable or async iterable.

    Elements may be plain values or :class:`InputItem` objects. ``fps`` adds timestamps for
    sources that have none.
    """

    def __init__(
        self,
        values: Iterable[Any] | AsyncIterable[Any],
        *,
        kind: str = "json",
        fps: float | None = None,
        description: str | None = None,
    ) -> None:
        self.values = values
        self.kind = kind
        self.fps = fps
        self.description = description or f"iterable:{type(values).__name__}"
        #: Lists and tuples are cheap to advance, so they skip the worker thread.
        self.in_memory = isinstance(values, (list, tuple))

    def items(self) -> Iterator[InputItem] | AsyncIterator[InputItem]:
        if hasattr(self.values, "__aiter__"):
            return self._aitems()
        return self._items()

    def _wrap(self, index: int, value: Any) -> InputItem:
        if isinstance(value, InputItem):
            return value
        return InputItem(value, timestamp=index / self.fps if self.fps else None)

    def _items(self) -> Iterator[InputItem]:
        for index, value in enumerate(cast("Iterable[Any]", self.values)):
            yield self._wrap(index, value)

    async def _aitems(self) -> AsyncIterator[InputItem]:
        index = 0
        async for value in cast("AsyncIterable[Any]", self.values):
            yield self._wrap(index, value)
            index += 1
