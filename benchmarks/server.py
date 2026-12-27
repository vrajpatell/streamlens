"""The server process measured by ``benchmarks/run.py``."""

from __future__ import annotations

import sys
from typing import Any

from starlette.applications import Starlette
from starlette.routing import WebSocketRoute

import streamlens as sl
from streamlens.config import ServerConfig
from streamlens.demo import classify_shapes
from streamlens.server import create_app


async def bare_echo(socket: Any) -> None:
    """A WebSocket without StreamLens: the floor for any protocol on this stack."""
    await socket.accept()
    while True:
        message = await socket.receive()
        if message["type"] == "websocket.disconnect":
            return
        if (data := message.get("bytes")) is not None:
            await socket.send_bytes(data)
        else:
            await socket.send_text(message["text"])


def echo(value: Any) -> Any:
    return value


def main() -> None:
    import uvicorn

    app = sl.App("benchmark", store=sys.argv[2])
    app.stream(echo, input="json", output="json", name="echo", backpressure="block")
    app.stream(classify_shapes, input="image", output="predictions", name="shapes")
    app.stream(lambda frame: frame, input="image", output="image", name="frames")
    config = ServerConfig.build(port=int(sys.argv[1]), max_sessions=64)
    host = Starlette(routes=[WebSocketRoute("/bare", bare_echo)], lifespan=None)
    server = create_app(app, config)
    server.router.routes.insert(0, host.routes[0])
    uvicorn.run(server, port=config.port, log_level="error")


if __name__ == "__main__":
    main()
