"""A tracker that appends metrics to one JSON Lines file per session."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from streamlens.plugins import Plugin


class JsonLinesTracker:
    """Files go to ``STREAMLENS_JSONL_DIR``, by default ``./metrics/<project>/``."""

    def __init__(self, project: str) -> None:
        root = Path(os.environ.get("STREAMLENS_JSONL_DIR", "metrics"))
        self.directory = root / _safe(project)
        self._file: Any = None

    def start(self, name: str, config: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._file = (self.directory / f"{_safe(name)}.jsonl").open("a", encoding="utf-8")
        self._write({"event": "start", "config": config})

    def log(self, metrics: dict[str, float], step: int) -> None:
        self._write({"event": "metrics", "step": step, **metrics})

    def finish(self) -> None:
        if self._file is not None:
            self._write({"event": "finish"})
            self._file.close()
            self._file = None

    def _write(self, record: dict[str, Any]) -> None:
        self._file.write(json.dumps({"time": time.time(), **record}, default=str) + "\n")
        self._file.flush()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "unnamed"


plugin = Plugin(
    name="jsonl",
    version="0.1.0",
    description="Write session metrics to JSON Lines files",
    trackers={"jsonl": JsonLinesTracker},
)
