"""StreamLens: build, observe, record, replay, and benchmark real-time ML applications.

The public API is exactly what ``__all__`` lists. Names load lazily, so ``import streamlens``
stays fast and never imports a machine-learning framework.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from streamlens._version import __version__

if TYPE_CHECKING:
    from streamlens.api import (
        launch,
        stream,
    )
    from streamlens.config import Backpressure, RuntimeConfig, ServerConfig
    from streamlens.core.app import App, current_app, reset, use_app
    from streamlens.core.context import Context, Depends
    from streamlens.core.types import AudioChunk, InputItem
    from streamlens.errors import StreamLensError
    from streamlens.evaluation import ComparisonReport, compare
    from streamlens.inputs import (
        AudioFile,
        IterableSource,
        SyntheticAudio,
        SyntheticFrames,
        SyntheticText,
        VideoFile,
    )
    from streamlens.profiling import BenchmarkResult, benchmark
    from streamlens.recording import Frame, Session, Store, import_bundle, load_session, record
    from streamlens.recording.session import list_sessions
    from streamlens.replay import Investigation, ReplayResult, Tolerance
    from streamlens.replay.divergence import Difference
    from streamlens.runtime import StreamSession
    from streamlens.schemas.records import RegressionReport

_EXPORTS = {
    "App": "core.app",
    "AudioChunk": "core.types",
    "AudioFile": "inputs",
    "Backpressure": "config",
    "BenchmarkResult": "profiling",
    "ComparisonReport": "evaluation",
    "Context": "core.context",
    "Depends": "core.context",
    "Difference": "replay.divergence",
    "Frame": "recording",
    "InputItem": "core.types",
    "Investigation": "replay",
    "IterableSource": "inputs",
    "RegressionReport": "schemas.records",
    "ReplayResult": "replay",
    "RuntimeConfig": "config",
    "ServerConfig": "config",
    "Session": "recording",
    "Store": "recording",
    "StreamLensError": "errors",
    "StreamSession": "runtime",
    "SyntheticAudio": "inputs",
    "SyntheticFrames": "inputs",
    "SyntheticText": "inputs",
    "Tolerance": "replay",
    "VideoFile": "inputs",
    "benchmark": "profiling",
    "compare": "evaluation",
    "current_app": "core.app",
    "import_bundle": "recording",
    "launch": "api",
    "list_sessions": "recording.session",
    "load_session": "recording",
    "record": "recording",
    "reset": "core.app",
    "stream": "api",
    "use_app": "core.app",
}

__all__ = [
    "__version__",
    "App",
    "AudioChunk",
    "AudioFile",
    "Backpressure",
    "BenchmarkResult",
    "ComparisonReport",
    "Context",
    "Depends",
    "Difference",
    "Frame",
    "InputItem",
    "Investigation",
    "IterableSource",
    "RegressionReport",
    "ReplayResult",
    "RuntimeConfig",
    "ServerConfig",
    "Session",
    "Store",
    "StreamLensError",
    "StreamSession",
    "SyntheticAudio",
    "SyntheticFrames",
    "SyntheticText",
    "Tolerance",
    "VideoFile",
    "benchmark",
    "compare",
    "current_app",
    "import_bundle",
    "launch",
    "list_sessions",
    "load_session",
    "record",
    "reset",
    "stream",
    "use_app",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'streamlens' has no attribute {name!r}")
    value = getattr(importlib.import_module(f"streamlens.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return __all__
