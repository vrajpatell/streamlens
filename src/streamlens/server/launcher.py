"""Run the server with uvicorn, in the foreground or on a background thread."""

from __future__ import annotations

import secrets
import socket
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

from streamlens.config import ServerConfig
from streamlens.errors import ConfigurationError, StreamLensError
from streamlens.utils import _loop_is_running, require

if TYPE_CHECKING:
    from streamlens.core.app import App


class ServerHandle:
    """A running background server."""

    def __init__(self, server: Any, thread: threading.Thread, url: str, app: App) -> None:
        self._server = server
        self._thread = thread
        self._app = app
        self.url = url

    def __repr__(self) -> str:
        return f"ServerHandle(url={self.url!r})"

    def __enter__(self) -> ServerHandle:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def wait(self) -> None:
        """Block until the server stops."""
        try:
            while self._thread.is_alive():
                self._thread.join(0.5)
        except KeyboardInterrupt:
            self.close()

    def close(self, timeout: float = 10.0) -> None:
        """Stop the server and release the application's resources."""
        self._server.should_exit = True
        self._thread.join(timeout)
        if self._thread.is_alive():
            self._server.force_exit = True
            self._thread.join(timeout)
        self._app.close()


def _secure(config: ServerConfig) -> ServerConfig:
    from streamlens.server.security import is_loopback

    if is_loopback(config.host):
        return config
    if not config.allow_public:
        raise ConfigurationError(
            f"Binding to {config.host} exposes the server to other machines.",
            hint="Pass allow_public=True (--allow-public) if that is intended. An access token "
            "is generated unless you set auth_token.",
        )
    if config.auth_token is None and not config.public_without_auth:
        return config.model_copy(update={"auth_token": secrets.token_urlsafe(24)})
    return config


def _bind(config: ServerConfig) -> socket.socket:
    family = socket.AF_INET6 if ":" in config.host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    if sys.platform != "win32":  # there it would allow two servers on one port
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((config.host, config.port))
    except OSError as exc:
        sock.close()
        raise ConfigurationError(
            f"Cannot listen on {config.host}:{config.port}: {exc.strerror or exc}.",
            hint="Choose another port with port=... or --port; port 0 picks a free one.",
        ) from exc
    return sock


def launch(
    app: App,
    config: ServerConfig | None = None,
    *,
    tracking: Any = None,
    open_browser: bool | None = None,
    block: bool = True,
) -> ServerHandle | None:
    """Serve ``app``. See :meth:`streamlens.App.launch`."""
    uvicorn = require("uvicorn", extra="ui", feature="The StreamLens server")
    from streamlens.server.app import create_app
    from streamlens.tracking import resolve_tracker

    settings = _secure(config or ServerConfig.build())
    asgi = create_app(app, settings, tracker_factory=resolve_tracker(tracking, app.name))
    sock = _bind(settings)
    port = sock.getsockname()[1]
    shown = "localhost" if settings.host in ("0.0.0.0", "::") else settings.host  # noqa: S104
    shown = f"[{shown}]" if ":" in shown else shown
    url = f"http://{shown}:{port}"
    entry = f"{url}/?token={settings.auth_token}" if settings.auth_token else url

    server = uvicorn.Server(
        uvicorn.Config(
            asgi,
            log_level="warning",
            # The application enforces max_payload_bytes with a readable error; this is the
            # hard limit that closes the connection.
            ws_max_size=settings.max_payload_bytes * 2 + 1024 * 1024,
            timeout_graceful_shutdown=5,
        )
    )
    print(f"{app.name} is running at {entry}", file=sys.stderr, flush=True)
    if settings.auth_token:
        print("Anyone with this link can use the server. Keep it private.", file=sys.stderr)

    interactive = sys.stdout.isatty()
    if open_browser if open_browser is not None else (block and interactive):
        import webbrowser

        threading.Timer(0.8, webbrowser.open, args=(entry,)).start()

    if block and not _loop_is_running():
        try:
            server.run(sockets=[sock])
        except KeyboardInterrupt:
            pass
        finally:
            app.close()
        return None

    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, name="streamlens-server", daemon=True
    )
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise StreamLensError("The server did not start.", hint="Check the log output above.")
        time.sleep(0.01)
    handle = ServerHandle(server, thread, url, app)
    if block:
        handle.wait()
        return None
    return handle
