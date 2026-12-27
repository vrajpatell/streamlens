"""Small shared helpers with no third-party dependencies."""

from __future__ import annotations

import asyncio
import importlib
import re
import secrets
import sys
import threading
import time
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any, TypeVar

from streamlens.errors import MissingDependencyError

T = TypeVar("T")

#: Monotonic, high-resolution clock used for every latency measurement.
now = time.perf_counter

_SECRET_PATTERNS = [
    re.compile(r"\bhf_[A-Za-z0-9]{8,}"),
    re.compile(r"\b(?:sk|pk|ghp|gho|ghs|github_pat|xox[abp])[-_][A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(
        r"(?i)(\b[\w-]*(?:token|secret|password|passwd|api[_-]?key)[\w-]*[\"']?\s*[=:]\s*[\"']?)"
        r"[^\s\"'&,;}]{4,}"
    ),
]


def redact(text: str) -> str:
    """Mask credentials that commonly leak into error messages and logs."""
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(lambda m: (m.group(1) if m.lastindex else "") + "[redacted]", text)
    return text


def echo(text: str) -> None:
    """Print, escaping characters that the terminal's encoding lacks (common on Windows)."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(encoding, "backslashreplace").decode(encoding))


def new_id(prefix: str = "") -> str:
    """Return a sortable, filesystem-safe identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}{stamp}-{secrets.token_hex(4)}"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def require(module: str, *, extra: str, feature: str, package: str | None = None) -> Any:
    """Import an optional dependency or raise an actionable error."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        # Only translate "not installed". A broken install must surface its own error.
        if exc.name is not None and exc.name.split(".")[0] == module.split(".")[0]:
            raise MissingDependencyError(package or module.split(".")[0], extra, feature) from exc
        raise


def _loop_is_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _run(coro: Coroutine[Any, Any, T]) -> T:
    # asyncio.run() unsets the thread's current event loop when it returns, which breaks
    # libraries that look it up later (Gradio 5 does). An explicit factory leaves it alone.
    with asyncio.Runner(loop_factory=asyncio.new_event_loop) as runner:
        return runner.run(coro)


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion from synchronous code.

    Inside a running loop (notebooks, async applications) the coroutine runs on a helper
    thread, so the synchronous API works everywhere without nesting event loops.
    """
    if not _loop_is_running():
        return _run(coro)

    outcome: list[T] = []
    failure: list[BaseException] = []

    def target() -> None:
        try:
            outcome.append(_run(coro))
        except BaseException as exc:  # re-raised in the caller's thread
            failure.append(exc)

    thread = threading.Thread(target=target, name="streamlens-sync")
    thread.start()
    thread.join()
    if failure:
        raise failure[0]
    return outcome[0]
