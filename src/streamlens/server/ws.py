"""WebSocket endpoint: ``/ws``."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from streamlens.errors import (
    CapacityError,
    PayloadError,
    PayloadTooLargeError,
    ProtocolError,
    SessionClosedError,
    StreamLensError,
)
from streamlens.schemas.protocol import (
    ControlMessage,
    ErrorEvent,
    HeartbeatEvent,
    InputMessage,
    PingMessage,
    PongEvent,
    ResumeMessage,
    StartMessage,
    StopMessage,
    decode_client,
    encode_frame,
    input_seq,
)
from streamlens.server.live import LiveSession, SessionHub, error_info

HEADER_ALLOWANCE = 64 * 1024

# Application close codes, documented in docs/reference/protocol.md
CLOSE_PROTOCOL, CLOSE_CAPACITY, CLOSE_GONE, CLOSE_IDLE, CLOSE_REPLACED = (
    4400, 4429, 4410, 4408, 4409,
)  # fmt: skip


async def websocket_endpoint(socket: WebSocket, hub: SessionHub) -> None:
    await socket.accept()
    session: LiveSession | None = None
    connection: object | None = None
    try:
        try:
            session, connection = await _handshake(socket, hub)
        except StreamLensError as exc:
            await _refuse(socket, exc)
            return
        except TimeoutError:
            await socket.close(CLOSE_IDLE, "no start message received")
            return
        except (WebSocketDisconnect, KeyError):
            return
        except Exception as exc:  # user setup code failed
            hub.log.add("session.start_failed", str(exc), "error")
            await _refuse(socket, exc)
            return
        await _converse(socket, hub, session, connection)
    finally:
        if session is not None and connection is not None:
            await hub.detach(session, connection)


async def _receive(socket: WebSocket) -> str | bytes:
    message = await socket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1005))
    text = message.get("text")
    return text if text is not None else message["bytes"]


async def _handshake(socket: WebSocket, hub: SessionHub) -> tuple[LiveSession, object]:
    async with asyncio.timeout(hub.config.idle_timeout):
        data = await _receive(socket)
    message, _ = decode_client(data, max_bytes=HEADER_ALLOWANCE)
    if isinstance(message, StartMessage):
        session = await hub.open(message)
        return session, hub.attach(session)
    if isinstance(message, ResumeMessage):
        session, connection = await hub.resume(
            message.session_id, message.token, message.last_event_id
        )
        try:
            await _send(socket, session.ready(resumed=True))
        except BaseException:
            await hub.detach(session, connection)
            raise
        return session, connection
    raise ProtocolError("The first message must be 'start' or 'resume'.")


async def _refuse(socket: WebSocket, exc: Exception) -> None:
    code = CLOSE_PROTOCOL
    if isinstance(exc, CapacityError):
        code = CLOSE_CAPACITY
    elif isinstance(exc, SessionClosedError):
        code = CLOSE_GONE
    with suppress(WebSocketDisconnect, RuntimeError):
        await _send(
            socket, ErrorEvent(session_id="", stream_id="", error=error_info(exc), fatal=True)
        )
        await socket.close(code, type(exc).__name__)


async def _send(socket: WebSocket, event: Any) -> None:
    await _send_raw(socket, encode_frame(event))


async def _send_raw(socket: WebSocket, data: str | bytes) -> None:
    if isinstance(data, str):
        await socket.send_text(data)
    else:
        await socket.send_bytes(data)


async def _converse(
    socket: WebSocket, hub: SessionHub, session: LiveSession, connection: object
) -> None:
    lock = asyncio.Lock()  # heartbeats, pongs, and events share one socket

    def current() -> bool:
        return session.connection is connection

    async def send(event: Any) -> None:
        async with lock:
            await _send(socket, event)

    async def deliver() -> None:
        while (data := await session.outbox.take(current)) is not None:
            async with lock:
                await _send_raw(socket, data)
        if current():
            await socket.close(1000, "session ended")
        else:
            await socket.close(CLOSE_REPLACED, "another connection resumed this session")

    async def heartbeat() -> None:
        while True:
            await asyncio.sleep(hub.config.heartbeat_interval)
            await send(session.event(HeartbeatEvent))

    async def listen() -> None:
        limit = hub.config.max_payload_bytes + HEADER_ALLOWANCE
        while True:
            try:
                async with asyncio.timeout(hub.config.idle_timeout):
                    data = await _receive(socket)
            except TimeoutError:
                await socket.close(CLOSE_IDLE, "client was silent for too long")
                return
            message = None
            try:
                message, body = decode_client(data, max_bytes=limit)
                await _dispatch(session, hub, message, body, send)
            except (PayloadTooLargeError, PayloadError, SessionClosedError) as exc:
                if session._ended and not isinstance(exc, PayloadTooLargeError):
                    continue  # inputs already in flight when the session ended
                seq = message.seq if isinstance(message, InputMessage) else input_seq(data)
                await send(session.event(ErrorEvent, error=error_info(exc), seq=seq))
            except StreamLensError as exc:
                await send(session.event(ErrorEvent, error=error_info(exc), fatal=True))
                hub.log.add("protocol.error", exc.message, "error", session_id=session.id)
                await socket.close(CLOSE_PROTOCOL, "protocol error")
                return

    tasks = [
        asyncio.create_task(coroutine, name=f"streamlens-ws-{name}")
        for name, coroutine in (("deliver", deliver()), ("heartbeat", heartbeat()),
                                ("listen", listen()))
    ]  # fmt: skip
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            error = task.exception()
            if error is not None and not _is_disconnect(error, socket):
                hub.log.add("connection.error", str(error), "error", session_id=session.id)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _is_disconnect(error: BaseException, socket: WebSocket) -> bool:
    return isinstance(error, (WebSocketDisconnect, ConnectionError)) or (
        isinstance(error, RuntimeError)
        and (
            socket.client_state is not WebSocketState.CONNECTED
            or socket.application_state is not WebSocketState.CONNECTED
        )
    )


async def _dispatch(
    session: LiveSession, hub: SessionHub, message: Any, body: bytes | None, send: Any
) -> None:
    if isinstance(message, InputMessage):
        await session.receive(message, body)
    elif isinstance(message, PingMessage):
        await send(session.event(PongEvent, id=message.id, client_ts=message.client_ts))
    elif isinstance(message, ControlMessage):
        if message.action == "pause":
            session.engine.pause()
        elif message.action == "resume":
            session.engine.resume()
        else:
            session.engine.cancel()
    elif isinstance(message, StopMessage):
        hub.spawn(session.end("client_stopped", drain=message.drain))
    else:
        raise ProtocolError(f"'{message.type}' is only valid as the first message.")
