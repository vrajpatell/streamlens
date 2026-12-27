"""A bounded in-memory log for the developer console."""

from __future__ import annotations

import itertools
import logging
import threading
from collections import deque
from typing import Any, Literal

from pydantic import BaseModel, Field

from streamlens.utils import redact, utc_now

Level = Literal["debug", "info", "warning", "error"]


class LogEntry(BaseModel):
    id: int
    time: str
    level: Level
    event: str
    message: str
    session_id: str | None = None
    trace_id: str | None = None
    seq: int | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class EventLog:
    def __init__(self, capacity: int = 2000) -> None:
        self._entries: deque[LogEntry] = deque(maxlen=capacity)
        self._ids = itertools.count()
        self._lock = threading.Lock()

    def add(self, event: str, message: str, level: Level = "info", **fields: Any) -> None:
        known = {k: fields.pop(k) for k in ("session_id", "trace_id", "seq") if k in fields}
        with self._lock:
            self._entries.append(
                LogEntry(
                    id=next(self._ids),
                    time=utc_now(),
                    level=level,
                    event=event,
                    message=redact(message)[:4000],
                    data=fields,
                    **known,
                )
            )

    def query(
        self,
        *,
        after: int = -1,
        level: str | None = None,
        session_id: str | None = None,
        limit: int = 500,
    ) -> list[LogEntry]:
        with self._lock:
            entries = [
                e
                for e in self._entries
                if e.id > after
                and (level is None or e.level == level)
                and (session_id is None or e.session_id == session_id)
            ]
        return entries[-limit:]


class LogHandler(logging.Handler):
    """Copy library warnings into the console."""

    def __init__(self, log: EventLog) -> None:
        super().__init__(logging.WARNING)
        self._log = log

    def emit(self, record: logging.LogRecord) -> None:
        level: Level = "error" if record.levelno >= logging.ERROR else "warning"
        self._log.add(record.name, record.getMessage(), level)
