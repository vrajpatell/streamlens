"""The versioned event protocol spoken over WebSocket.

This module is the single source of truth: ``scripts/generate_types.py`` derives the JSON Schema
and the TypeScript types and validators from it.

Text frames carry one JSON message. Binary frames carry a JSON header plus raw bytes::

    offset  size  content
    0       3     ASCII "SLN"
    3       1     framing version (1)
    4       4     header length N, unsigned big-endian
    8       N     UTF-8 JSON message
    8+N     rest  body (image, audio, or array bytes)

Timestamps named ``client_ts`` belong to the client's clock and are only echoed. All server times
are milliseconds since the session started on a monotonic clock. The two clocks are not
synchronized, so no one-way network latency is ever derived from them; use ``ping``/``pong`` to
measure round trips.
"""

from __future__ import annotations

import re
import struct
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from streamlens.errors import PayloadTooLargeError, ProtocolError
from streamlens.schemas.records import Counters, ErrorInfo, MetricsSnapshot, Timing

_MAGIC = b"SLN\x01"
_MAX_HEADER = 1024 * 1024

ProtocolVersion = Literal["1.0"]
PROTOCOL_VERSION: ProtocolVersion = "1.0"


class _ClientModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# -- client to server --------------------------------------------------------------------


class SourceSpec(_ClientModel):
    """Where inputs come from: the connected client, or a source running on the server."""

    type: Literal["client", "synthetic", "session", "plugin"] = "client"
    #: Session id for ``session``; plugin input name for ``plugin``.
    name: str | None = Field(None, max_length=200)
    options: dict[str, float | int | str | bool] = Field(default_factory=dict)
    #: Follow source timestamps. ``False`` runs as fast as possible.
    realtime: bool = True


class RecordSpec(_ClientModel):
    name: str = Field(min_length=1, max_length=200)
    #: The person being recorded agreed that raw camera or microphone data is stored.
    consent: bool = False


class StartMessage(_ClientModel):
    type: Literal["start"]
    schema_version: ProtocolVersion = PROTOCOL_VERSION
    stream: str = Field(max_length=100)
    source: SourceSpec = Field(default_factory=SourceSpec)
    #: Overrides for RuntimeConfig fields that are safe to change remotely.
    options: dict[str, Any] = Field(default_factory=dict)
    record: RecordSpec | None = None


class ResumeMessage(_ClientModel):
    type: Literal["resume"]
    schema_version: ProtocolVersion = PROTOCOL_VERSION
    session_id: str = Field(max_length=100)
    token: str = Field(max_length=200)
    last_event_id: int = -1


class InputMessage(_ClientModel):
    """One input. Media travels in the binary body; text and JSON travel in ``data``."""

    type: Literal["input"]
    seq: int = Field(ge=0, le=2**53)
    client_ts: float | None = None
    media_type: str | None = Field(None, max_length=100)
    data: Any = None
    sample_rate: int | None = Field(None, ge=1000, le=768_000)
    channels: int = Field(1, ge=1, le=32)


class ControlMessage(_ClientModel):
    type: Literal["control"]
    action: Literal["pause", "resume", "cancel"]


class StopMessage(_ClientModel):
    type: Literal["stop"]
    #: Finish queued items before ending. Otherwise they are dropped.
    drain: bool = True


class PingMessage(_ClientModel):
    type: Literal["ping"]
    id: int
    client_ts: float


ClientMessage = Annotated[
    StartMessage | ResumeMessage | InputMessage | ControlMessage | StopMessage | PingMessage,
    Field(discriminator="type"),
]


# -- server to client --------------------------------------------------------------------


class Event(BaseModel):
    """Metadata shared by every server event."""

    schema_version: ProtocolVersion = PROTOCOL_VERSION
    session_id: str
    #: Name of the stream that produced the event.
    stream_id: str
    #: Increases by one per event; lets a reconnecting client resume without gaps.
    event_id: int = -1
    #: Milliseconds since the session started when the event was created.
    server_ms: float = 0.0


class StreamInfo(BaseModel):
    name: str
    input: str
    output: str
    description: str = ""
    rendered: bool = False
    model: dict[str, Any] = Field(default_factory=dict)


class ReadyEvent(Event):
    type: Literal["ready"] = "ready"
    token: str
    resumed: bool = False
    stream: StreamInfo
    config: dict[str, Any]
    recording: bool = False
    #: Whether raw inputs are being stored.
    recording_inputs: bool = False
    heartbeat_interval: float
    next_seq: int = 0


class ItemEvent(Event):
    """Events about one input."""

    seq: int
    trace_id: str
    client_ts: float | None = None


class InputEvent(ItemEvent):
    """Preview of an input produced on the server. The binary body holds the media."""

    type: Literal["input"] = "input"
    payload_type: str
    media_type: str | None = None
    payload: Any = None


class ChunkEvent(ItemEvent):
    """A partial result of a streaming processor."""

    type: Literal["chunk"] = "chunk"
    index: int
    elapsed_ms: float
    payload_type: str
    media_type: str | None = None
    payload: Any = None


class OutputEvent(ItemEvent):
    """The final result of one input, successful or not."""

    type: Literal["output"] = "output"
    status: Literal["ok", "error", "timeout", "cancelled"]
    payload_type: str
    media_type: str | None = None
    payload: Any = None
    chunks: int = 0
    timing: Timing
    #: Server time at which processing started and finished.
    started_ms: float
    finished_ms: float
    error: ErrorInfo | None = None


class DroppedEvent(ItemEvent):
    type: Literal["dropped"] = "dropped"
    reason: str


class MetricsEvent(Event):
    type: Literal["metrics"] = "metrics"
    metrics: MetricsSnapshot
    #: Events discarded because this client reads too slowly.
    undelivered: int = 0


class ErrorEvent(Event):
    type: Literal["error"] = "error"
    error: ErrorInfo
    #: The input that could not be read, if the error is about one.
    seq: int | None = None
    #: The server closes the connection after a fatal error.
    fatal: bool = False


class PongEvent(Event):
    type: Literal["pong"] = "pong"
    id: int
    client_ts: float


class HeartbeatEvent(Event):
    type: Literal["heartbeat"] = "heartbeat"


class EndedEvent(Event):
    type: Literal["ended"] = "ended"
    reason: str
    counters: Counters
    #: Id of the stored session, if it was recorded.
    recorded_session_id: str | None = None


ServerEvent = Annotated[
    ReadyEvent
    | InputEvent
    | ChunkEvent
    | OutputEvent
    | DroppedEvent
    | MetricsEvent
    | ErrorEvent
    | PongEvent
    | HeartbeatEvent
    | EndedEvent,
    Field(discriminator="type"),
]

_client_adapter: TypeAdapter[Any] = TypeAdapter(ClientMessage)
_server_adapter: TypeAdapter[Any] = TypeAdapter(ServerEvent)


# -- framing -----------------------------------------------------------------------------


def encode_frame(message: BaseModel, body: bytes | None = None) -> str | bytes:
    """Serialize a message; the result is binary only when there is a body."""
    if body is None:
        return message.model_dump_json()
    header = message.model_dump_json().encode()
    return b"".join((_MAGIC, struct.pack(">I", len(header)), header, body))


def split_frame(data: bytes) -> tuple[bytes, bytes]:
    """Return ``(header, body)`` of a binary frame."""
    if len(data) < 8 or data[:3] != _MAGIC[:3]:
        raise ProtocolError("Binary frame does not start with the StreamLens marker.")
    if data[3] != _MAGIC[3]:
        raise ProtocolError(f"Unsupported framing version {data[3]}.")
    (length,) = struct.unpack_from(">I", data, 4)
    if length > _MAX_HEADER or 8 + length > len(data):
        raise ProtocolError("Binary frame header is truncated or too large.")
    return data[8 : 8 + length], data[8 + length :]


def input_seq(data: str | bytes) -> int | None:
    """Sequence number of a message that is too large to parse, if it starts like an input."""
    start: str | bytes = data[:200]
    if isinstance(start, bytes):
        start = start[8:].decode("utf-8", "replace")
    found = re.match(r'\s*{\s*"type"\s*:\s*"input"\s*,\s*"seq"\s*:\s*(\d{1,15})\b', start)
    return int(found[1]) if found else None


def _decode(
    adapter: TypeAdapter[Any], data: str | bytes, max_bytes: int | None
) -> tuple[Any, bytes | None]:
    if max_bytes is not None and len(data) > max_bytes:
        raise PayloadTooLargeError(
            f"Message of {len(data)} bytes exceeds the limit of {max_bytes} bytes.",
            hint="Send smaller frames or raise max_payload_bytes on the server.",
        )
    header, body = (data, None) if isinstance(data, str) else split_frame(data)
    try:
        return adapter.validate_json(header), body
    except ValidationError as exc:
        first = exc.errors(include_url=False, include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"])
        raise ProtocolError(
            f"Invalid message: {where + ': ' if where else ''}{first['msg']}"
        ) from exc


def decode_client(data: str | bytes, *, max_bytes: int | None = None) -> tuple[Any, bytes | None]:
    """Validate a message from a client."""
    return _decode(_client_adapter, data, max_bytes)


def decode_server(data: str | bytes) -> tuple[Any, bytes | None]:
    """Validate a server event; used by Python clients and contract tests."""
    return _decode(_server_adapter, data, None)
