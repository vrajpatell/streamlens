"""Hub helpers against a local HTTP server that speaks the two endpoints they use."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from streamlens.errors import ConfigurationError
from streamlens.integrations import hub

from .conftest import need

huggingface_hub = need("huggingface_hub")

COMMIT = "a" * 40
MODEL = {
    "_id": "1", "id": "acme/tiny", "modelId": "acme/tiny", "sha": COMMIT, "private": False,
    "gated": False, "downloads": 42, "likes": 0, "pipeline_tag": "image-classification",
    "library_name": "transformers", "tags": ["transformers", "license:apache-2.0"],
    "createdAt": "2025-01-01T00:00:00.000Z",
    "siblings": [
        {"rfilename": "config.json", "size": 100},
        {"rfilename": "model.safetensors", "size": 5000},
    ],
}  # fmt: skip


@pytest.fixture
def endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, list[Any]]]:
    seen: list[Any] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlparse(self.path)
            seen.append((url.path, parse_qs(url.query), self.headers.get("authorization")))
            status, body = 200, b""
            headers: dict[str, str] = {}
            if url.path == "/api/models":
                body = json.dumps([{**MODEL, "siblings": None}]).encode()
            elif url.path.startswith("/api/models/acme/tiny"):
                body = json.dumps(MODEL).encode()
            else:
                status = 403 if "gated" in url.path else 404
                headers["X-Error-Code"] = "GatedRepo" if status == 403 else "RepoNotFound"
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: Any) -> None: ...

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()


def test_find_models(endpoint: tuple[str, list[Any]]) -> None:
    url, seen = endpoint
    [model] = hub.find_models("image-classification", limit=1, endpoint=url)
    assert model.id == "acme/tiny"
    assert model.license == "apache-2.0"
    assert model.safetensors is None  # unknown is not reported as "no"
    query = seen[0][1]
    assert query["pipeline_tag"] == ["image-classification"]
    assert query["filter"] == ["transformers"]


def test_describe_model(endpoint: tuple[str, list[Any]]) -> None:
    model = hub.describe_model("acme/tiny", endpoint=endpoint[0])
    assert model.commit == COMMIT
    assert model.size_bytes == 5100
    assert model.safetensors is True
    assert model.custom_code is False


def test_hub_errors_are_explained(endpoint: tuple[str, list[Any]]) -> None:
    with pytest.raises(ConfigurationError, match="gated"):
        hub.describe_model("acme/gated", endpoint=endpoint[0])
    with pytest.raises(ConfigurationError, match="not found"):
        hub.describe_model("acme/missing", endpoint=endpoint[0])


def test_offline_cache(tmp_path: Path) -> None:
    assert hub.cached_models(cache_dir=tmp_path / "missing") == []
    repo = tmp_path / "hub" / "models--acme--tiny"
    snapshot = repo / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT)
    (snapshot / "config.json").write_text("{}")
    cache = tmp_path / "hub"
    [cached] = hub.cached_models(cache_dir=cache)
    assert cached == {"id": "acme/tiny", "size_bytes": 2, "commits": [COMMIT]}
    resolved = hub.resolve_model("acme/tiny", offline=True, cache_dir=cache)
    assert (resolved.commit, Path(resolved.path)) == (COMMIT, snapshot)
    with pytest.raises(ConfigurationError, match="not in the local cache"):
        hub.resolve_model("acme/other", offline=True, cache_dir=cache)


def test_fingerprint_notices_changes(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    first = hub.fingerprint(tmp_path)
    assert first == hub.fingerprint(tmp_path)
    (tmp_path / "config.json").write_text("[]")
    assert hub.fingerprint(tmp_path) != first
