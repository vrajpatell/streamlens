"""Module-level shortcuts that act on the current application."""

from __future__ import annotations

from typing import Any

from streamlens.core.app import current_app
from streamlens.core.types import InputKind, OutputKind


def stream(
    target: Any = None,
    /,
    *,
    input: InputKind = "json",
    output: OutputKind = "json",
    **options: Any,
) -> Any:
    """Register a processor on the current application. See :meth:`streamlens.App.stream`::

    @sl.stream(input="webcam", output="image")
    def process(frame):
        return frame
    """
    return current_app().stream(target, input=input, output=output, **options)


def launch(**options: Any) -> Any:
    """Serve the current application. See :meth:`streamlens.App.launch`."""
    return current_app().launch(**options)
