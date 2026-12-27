"""The input source protocol and the shorthand accepted wherever a source is expected."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np

from streamlens.core.types import InputItem
from streamlens.errors import ConfigurationError

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}


@runtime_checkable
class InputSource(Protocol):
    """Anything that yields `InputItem` objects.

    ``items`` may return a regular or an async iterator. Regular iterators are advanced on a
    worker thread, so decoding does not block the event loop.
    """

    #: Input kind delivered to the processor, e.g. ``"video"``.
    kind: str
    #: Human-readable origin stored with recordings.
    description: str

    def items(self) -> Iterator[InputItem] | AsyncIterator[InputItem]: ...


def supports_source(value: Any) -> bool:
    return isinstance(value, InputSource)


def resolve_source(source: Any, *, kind: str = "json") -> InputSource:
    """Convert a path, ``"synthetic"``, an iterable, or an ``InputSource`` to a source."""
    from streamlens.inputs.files import AudioFile, VideoFile
    from streamlens.inputs.iterables import IterableSource
    from streamlens.inputs.synthetic import synthetic_from_spec

    if isinstance(source, InputSource):
        return source
    if isinstance(source, (str, Path)):
        text = str(source)
        if text == "synthetic" or text.startswith("synthetic:"):
            return cast(InputSource, synthetic_from_spec(text, kind))
        if text in ("webcam", "microphone"):
            raise ConfigurationError(
                f"'{text}' is captured by the browser, not by Python.",
                hint="Start the dashboard with streamlens.launch(), or pass a file, an iterable, "
                'or source="synthetic".',
            )
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in VIDEO_SUFFIXES or suffix in AUDIO_SUFFIXES:
            if not path.is_file():
                raise ConfigurationError(f"Input file not found: {path}")
            return VideoFile(path) if suffix in VIDEO_SUFFIXES else AudioFile(path)
        if kind == "text":
            return IterableSource([text], kind="text", description="text")
        raise ConfigurationError(
            f"Cannot use {text!r} as an input source.",
            hint="Pass a video or audio file, an iterable of items, or 'synthetic'.",
        )
    if isinstance(source, np.ndarray) and kind in ("image", "webcam") and source.ndim < 4:
        source = [source]
    if isinstance(source, (Iterable, AsyncIterator)) or hasattr(source, "__aiter__"):
        return IterableSource(source, kind=kind)
    raise ConfigurationError(
        f"{type(source).__name__} is not an input source.",
        hint="Pass an iterable, an async iterable, a file path, or an InputSource.",
    )


async def iterate(source: InputSource) -> AsyncGenerator[InputItem, None]:
    """Iterate any source asynchronously and close it afterwards."""
    iterator = source.items()
    if isinstance(iterator, AsyncIterator):
        try:
            async for item in iterator:
                yield item
        finally:
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                await aclose()
        return
    in_memory = getattr(source, "in_memory", False)

    def advance() -> InputItem | None:
        return next(iterator, None)

    try:
        while True:
            upcoming = advance() if in_memory else await asyncio.to_thread(advance)
            if upcoming is None:
                return
            yield upcoming
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
