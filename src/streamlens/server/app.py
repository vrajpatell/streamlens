"""Assemble the ASGI application."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from streamlens.config import ServerConfig
from streamlens.errors import (
    CapacityError,
    ConfigurationError,
    PayloadError,
    PayloadTooLargeError,
    RecordingError,
    SessionNotFoundError,
    StreamLensError,
)
from streamlens.utils import require

if TYPE_CHECKING:
    from fastapi import FastAPI

    from streamlens.core.app import App

STATIC = Path(__file__).parent / "static"

_MISSING_UI = """<!doctype html><title>StreamLens</title>
<body style="font:16px system-ui;max-width:40rem;margin:4rem auto;padding:0 1rem">
<h1>The dashboard is not built</h1>
<p>The API works, but this source checkout has no compiled dashboard. Run
<code>npm ci &amp;&amp; npm run build</code> in the repository and restart.</p>"""


def create_app(
    app: App, config: ServerConfig | None = None, *, tracker_factory: Any = None
) -> FastAPI:
    """Create the FastAPI application that serves ``app``."""
    require("fastapi", extra="ui", feature="The StreamLens server")
    from fastapi import FastAPI, Request, WebSocket
    from fastapi.responses import HTMLResponse, JSONResponse
    from starlette.routing import WebSocketRoute
    from starlette.staticfiles import StaticFiles

    from streamlens._version import __version__
    from streamlens.server.jobs import JobRunner
    from streamlens.server.live import SessionHub, error_info
    from streamlens.server.logs import EventLog, LogHandler
    from streamlens.server.routes import create_router
    from streamlens.server.security import CSP, SecurityMiddleware
    from streamlens.server.ws import websocket_endpoint

    settings = config or ServerConfig.build()
    log = EventLog()
    hub = SessionHub(app, settings, log, tracker_factory)
    jobs = JobRunner()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        handler = LogHandler(log)
        logger = logging.getLogger("streamlens")
        logger.addHandler(handler)
        log.add("server.started", f"{app.name} is ready with {len(app.streams)} stream(s)")
        try:
            yield
        finally:
            await jobs.close()
            await hub.close()
            logger.removeHandler(handler)

    server = FastAPI(
        title=app.name,
        version=__version__,
        lifespan=lifespan,
        docs_url=None,  # it would load scripts from a public server
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    server.state.hub = hub
    server.include_router(create_router(hub, jobs))

    async def stream_socket(socket: WebSocket) -> None:
        await websocket_endpoint(socket, hub)

    # A plain route: FastAPI cannot resolve the annotation of a lazily imported type.
    server.router.routes.append(WebSocketRoute("/ws", stream_socket))

    def status_of(exc: Exception) -> int:
        for kind, status in (
            (SessionNotFoundError, 404),
            (PayloadTooLargeError, 413),
            (CapacityError, 429),
            (PermissionError, 403),
            (ConfigurationError, 422),
            (PayloadError, 422),
            (RecordingError, 409),
        ):
            if isinstance(exc, kind):
                return status
        return 500

    async def handle(_: Request, exc: Exception) -> JSONResponse:
        info = error_info(exc)
        if isinstance(exc, PermissionError):
            info.code = "read_only"
        return JSONResponse(
            {"error": info.model_dump(include={"code", "message"})}, status_code=status_of(exc)
        )

    server.add_exception_handler(StreamLensError, handle)
    server.add_exception_handler(PermissionError, handle)

    if settings.allowed_origins:
        from starlette.middleware.cors import CORSMiddleware

        server.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["authorization", "content-type"],
        )
    server.add_middleware(SecurityMiddleware, config=settings)

    index = STATIC / "index.html"

    @server.get("/", include_in_schema=False)
    def dashboard() -> HTMLResponse:
        if not index.is_file():
            return HTMLResponse(_MISSING_UI, status_code=503)
        return HTMLResponse(
            index.read_text(encoding="utf-8"),
            headers={"content-security-policy": CSP, "cache-control": "no-cache"},
        )

    if index.is_file():
        server.mount("/", StaticFiles(directory=STATIC), name="static")
    return server
