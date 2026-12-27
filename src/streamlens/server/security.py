"""Request guards: Host and Origin checks, token authentication, and response headers."""

from __future__ import annotations

import hmac
import ipaddress
from http.cookies import SimpleCookie
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

from starlette.responses import JSONResponse, RedirectResponse, Response

from streamlens.config import ServerConfig

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

COOKIE = "streamlens_token"

HEADERS = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cross-origin-resource-policy": "same-origin",
}
#: Applied to the dashboard document only; recorded data is never served as HTML.
CSP = (
    "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
    "style-src 'self' 'unsafe-inline'; connect-src 'self' ws: wss:; worker-src 'self' blob:; "
    "object-src 'none'; base-uri 'none'; form-action 'none'"
)


def is_loopback(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _hostname(value: str) -> str:
    return urlsplit(f"//{value}").hostname or ""


class SecurityMiddleware:
    """Rejects cross-site requests, DNS rebinding, and unauthenticated access."""

    def __init__(self, app: ASGIApp, config: ServerConfig) -> None:
        self.app = app
        self.config = config
        self._local = is_loopback(config.host)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        problem = self._check(scope, headers)
        if problem is not None:
            await _reject(scope, receive, send, *problem)
            return
        redirect = self._login(scope)
        if redirect is not None:
            await redirect(scope, receive, send)
            return

        limit = self._body_limit(scope["path"])
        if (declared := headers.get("content-length", "0")).isdigit() and int(declared) > limit:
            problem = (413, "payload_too_large", f"The request exceeds {limit} bytes.")
            await _reject(scope, receive, send, *problem)
            return
        received = 0

        async def bounded() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:  # no Content-Length: stop reading before the disk fills up
                    return {"type": "http.disconnect"}
            return message

        async def guarded(message: Message) -> None:
            if message["type"] == "http.response.start":
                present = {k.lower() for k, _ in message["headers"]}
                message["headers"] = [
                    *message["headers"],
                    *(
                        (k.encode(), v.encode())
                        for k, v in HEADERS.items()
                        if k.encode() not in present
                    ),
                ]
            await send(message)

        await self.app(scope, bounded, guarded)

    def _check(self, scope: Scope, headers: dict[str, str]) -> tuple[int, str, str] | None:
        host = headers.get("host", "")
        if not self._host_allowed(host):
            return (
                421,
                "host_not_allowed",
                f"Host '{host}' is not allowed. Add it to allowed_hosts.",
            )
        unsafe = scope["type"] == "websocket" or scope["method"] not in ("GET", "HEAD", "OPTIONS")
        origin = headers.get("origin")
        if unsafe and origin is not None and not self._origin_allowed(origin, host):
            return (
                403,
                "origin_not_allowed",
                f"Origin '{origin}' is not allowed. Add it to allowed_origins.",
            )
        path = scope["path"].removeprefix(scope.get("root_path", ""))
        if scope["type"] == "http" and path == "/api/health":
            return None  # says only that the server is up; container health checks have no token
        if (
            self.config.allowed_origins
            and scope["type"] == "http"
            and scope["method"] == "OPTIONS"
            and "access-control-request-method" in headers
        ):
            return None  # browsers send preflights without credentials; the CORS layer answers
        if self.config.auth_token is not None and not self._authenticated(scope, headers):
            return 401, "unauthorized", "A valid access token is required."
        return None

    def _body_limit(self, path: str) -> int:
        """Largest HTTP request body. WebSocket messages have their own limit."""
        if path.endswith("/api/sessions/import") and not self.config.read_only:
            return self.config.max_import_bytes + 64 * 1024  # room for the multipart envelope
        return 1024 * 1024

    def _host_allowed(self, host: str) -> bool:
        allowed = self.config.allowed_hosts
        if "*" in allowed or not self._local:
            return True
        name = _hostname(host)
        return is_loopback(name) or name in allowed or host in allowed or name == "testserver"

    def _origin_allowed(self, origin: str, host: str) -> bool:
        if origin in self.config.allowed_origins or "*" in self.config.allowed_origins:
            return True
        return urlsplit(origin).netloc.lower() == host.lower()

    def _authenticated(self, scope: Scope, headers: dict[str, str]) -> bool:
        expected = (self.config.auth_token or "").encode()
        scheme, _, bearer = headers.get("authorization", "").partition(" ")
        cookie = SimpleCookie(headers.get("cookie", "")).get(COOKIE)
        candidates = [
            bearer if scheme.lower() == "bearer" else "",
            cookie.value if cookie else "",
            _query_token(scope) or "",
        ]
        return any(hmac.compare_digest(c.encode(), expected) for c in candidates if c)

    def _login(self, scope: Scope) -> Response | None:
        """Exchange ``/?token=...`` for a cookie so the token leaves the address bar."""
        if (
            self.config.auth_token is None
            or scope["type"] != "http"
            or scope["path"] != "/"
            or _query_token(scope) is None
        ):
            return None
        response = RedirectResponse(scope.get("root_path", "") + "/", status_code=303)
        response.set_cookie(
            COOKIE,
            self.config.auth_token,
            httponly=True,
            samesite="strict",
            secure=scope.get("scheme") == "https",
        )
        return response


def _query_token(scope: Scope) -> str | None:
    values = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("token")
    return values[0] if values else None


async def _reject(
    scope: Scope, receive: Receive, send: Send, status: int, code: str, message: str
) -> None:
    if scope["type"] == "websocket":
        await receive()  # websocket.connect
        await send({"type": "websocket.close", "code": 1008, "reason": message[:120]})
        return
    body: dict[str, Any] = {"error": {"code": code, "message": message}}
    await JSONResponse(body, status_code=status)(scope, receive, send)
