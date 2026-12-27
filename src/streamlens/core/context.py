"""Per-item context and dependency injection for processors."""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from streamlens.utils import now

T = TypeVar("T")


@dataclass(slots=True)
class Context:
    """Information about the item being processed.

    Declare a parameter annotated with ``streamlens.Context`` to receive it.
    """

    session_id: str
    stream: str
    seq: int
    trace_id: str
    #: Seconds since the session started, on the input timeline.
    timestamp: float
    #: Mutable storage private to the session. Use it instead of module globals.
    state: dict[str, Any] = field(default_factory=dict)
    sample_rate: int | None = None
    _stages: dict[str, float] = field(default_factory=dict)
    _annotations: list[tuple[str, Any]] = field(default_factory=list)
    _cancelled: threading.Event = field(default_factory=threading.Event)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a named section; it appears next to the built-in pipeline stages."""
        started = now()
        try:
            yield
        finally:
            self._stages[name] = self._stages.get(name, 0.0) + (now() - started) * 1000.0

    def annotate(self, text: str, value: Any = None) -> None:
        """Attach a note to this item. Notes are stored when the session is recorded."""
        self._annotations.append((text, value))

    @property
    def cancelled(self) -> bool:
        """True once the caller stopped waiting. Long loops should check it and return early."""
        return self._cancelled.is_set()


@dataclass(frozen=True, slots=True)
class Dependency(Generic[T]):
    factory: Callable[[], T | Generator[T, None, None]]
    scope: Literal["session", "app"] = "session"


def Depends(factory: Callable[[], Any], *, scope: Literal["session", "app"] = "session") -> Any:
    """Declare a value created once per session (default) or once per application.

    ``factory`` may be a generator function; code after ``yield`` runs at teardown::

        def load():
            model = open_model()
            yield model
            model.close()

        @sl.stream(input="webcam", output="predictions")
        def predict(frame, model=sl.Depends(load, scope="app")):
            return model(frame)
    """
    return Dependency(factory, scope)
