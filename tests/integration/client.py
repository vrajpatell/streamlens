"""A small Python client for protocol tests, on top of the ``websockets`` library."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from streamlens.outputs import codec
from streamlens.schemas.protocol import InputMessage, decode_server, encode_frame


class Client:
    def __init__(self, socket: ClientConnection) -> None:
        self.socket = socket
        self.events: list[Any] = []
        self.bodies: dict[int, bytes | None] = {}
        #: Like a real client, answer heartbeats. Otherwise the server gives up on a client that
        #: only waits, e.g. for a recording to be finished on a slow disk.
        self.answers_heartbeats = True
        self._ping: asyncio.Task[None] | None = None

    @classmethod
    async def open(cls, url: str, first: dict[str, Any], **options: Any) -> Client:
        import json

        socket = await connect(
            url.replace("http", "ws") + "/ws", max_size=None, proxy=None, **options
        )
        client = cls(socket)
        await socket.send(json.dumps(first))
        return client

    async def next(self, *kinds: str, timeout: float = 10) -> Any:
        """The next event of one of the given types; others are kept in ``events``."""
        async with asyncio.timeout(timeout):
            while True:
                event, body = decode_server(await self.socket.recv())
                self.events.append(event)
                self.bodies[event.event_id] = body
                if event.type == "heartbeat" and self.answers_heartbeats:
                    self._ping = asyncio.create_task(self._answer(self._ping))
                if not kinds or event.type in kinds:
                    return event

    async def _answer(self, previous: asyncio.Task[None] | None) -> None:
        """Runs as a task: a closing connection sends only once ``next`` has read everything."""
        if previous is None or previous.done():
            with contextlib.suppress(ConnectionClosed):
                await self.send({"type": "ping", "id": 0, "client_ts": 0.0})

    async def send(self, message: dict[str, Any]) -> None:
        import json

        await self.socket.send(json.dumps(message))

    async def send_image(self, seq: int, image: Any, ts: float = 0.0) -> None:
        media_type, body = codec.encode_image(image)
        header = InputMessage(type="input", seq=seq, client_ts=ts, media_type=media_type)
        await self.socket.send(encode_frame(header, body))

    async def finish(self) -> Any:
        await self.send({"type": "stop"})
        return await self.next("ended")

    def of(self, kind: str) -> list[Any]:
        return [e for e in self.events if e.type == kind]
