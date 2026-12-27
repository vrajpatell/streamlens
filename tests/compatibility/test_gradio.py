"""The Gradio interface, driven through Gradio's own HTTP client."""

from __future__ import annotations

import asyncio
import itertools
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.demo import create_demo_app, seed_demo_sessions
from streamlens.errors import ConfigurationError
from streamlens.utils import run_sync

from .conftest import need

gr = need("gradio")

from streamlens.integrations import gradio as panels  # noqa: E402
from streamlens.integrations._bridge import Bridge  # noqa: E402


@pytest.fixture
def app(tmp_path: Path) -> Iterator[sl.App]:
    app = create_demo_app(store=tmp_path / "store")
    yield app
    app.close()


def _handlers(blocks: Any) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for fn in blocks.fns.values():
        found.setdefault(fn.fn.__name__, fn.fn)
    return found


async def _collect(generator: Any) -> list[Any]:
    return [item async for item in generator]


def test_live_panel_streams_and_measures(app: sl.App) -> None:
    async def run() -> None:
        with gr.Blocks(analytics_enabled=False) as blocks:
            panels.live_panel(app, "shapes-baseline")
        handler = _handlers(blocks)["run"]
        frame = np.zeros((60, 60, 3), np.uint8)
        frame[10:40, 10:40] = 255
        [(shown, drawn, rows, bridge)] = await _collect(handler(frame, None))
        assert max(shown, key=shown.get) == "square"
        assert drawn.shape == frame.shape
        assert dict(rows)["Errors"] == "0.0%"
        [(_, _, _, same)] = await _collect(handler(frame, bridge))
        assert same is bridge
        assert bridge.engine.counters.accepted == 2
        panels._close(bridge)
        await asyncio.sleep(0.1)
        assert bridge.engine.state.name == "CLOSED"

    run_sync(run())


def test_text_output_grows(app: sl.App) -> None:
    async def run() -> None:
        with gr.Blocks(analytics_enabled=False) as blocks:
            panels.live_panel(app, "word-stream")
        updates = await _collect(_handlers(blocks)["run"]("one two", None))
        texts = [u[0] for u in updates]
        assert len(texts) > 3
        assert all(later.startswith(earlier) for earlier, later in itertools.pairwise(texts))
        await updates[-1][3].close()

    run_sync(run())


def test_processor_errors_are_shown(app: sl.App) -> None:
    app.stream(lambda v: 1 / v, input="json", output="json", name="divide")

    async def run() -> None:
        with gr.Blocks(analytics_enabled=False) as blocks:
            panels.live_panel(app, "divide")
        with pytest.raises(gr.Error, match="division"):
            await _collect(_handlers(blocks)["run"]("0", None))

    run_sync(run())


def test_audio_and_json_values() -> None:
    chunk = panels.from_gradio("audio", (8000, np.array([0, 16384, -32768], np.int16)))
    np.testing.assert_allclose(chunk.samples, [0, 0.5, -1])
    assert panels.from_gradio("json", '{"a": 1}') == {"a": 1}
    with pytest.raises(gr.Error, match="not valid JSON"):
        panels.from_gradio("json", "{")


def test_sessions_and_comparison(app: sl.App) -> None:
    seed_demo_sessions(app)
    session_id = app.store.resolve("demo-regression").id
    handlers = _handlers(panels.create_blocks(app))
    summary, rows, _ = handlers["open_session"](session_id)
    assert summary["status"] == "complete"
    assert len(rows) == panels.MAX_ROWS
    picture, details = handlers["show_frame"](session_id, 120)
    assert details["frame"] == 120
    assert picture.shape[2] == 3
    report = run_sync(handlers["compare"](session_id, "shapes-baseline", "shapes-candidate"))
    assert "regression" in report


def test_mounted_in_an_existing_application(app: sl.App) -> None:
    fastapi = need("fastapi")
    client_module = need("gradio_client")
    import uvicorn

    host = fastapi.FastAPI()

    @host.get("/hello")
    def hello() -> dict[str, str]:
        return {"from": "host"}

    seed_demo_sessions(app)
    panels.mount(app, host, "/lens")
    config = uvicorn.Config(host, port=0, log_level="error")
    server = uvicorn.Server(config)
    import threading

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        import httpx

        url = f"http://127.0.0.1:{port}"
        with httpx.Client(trust_env=False) as http:
            assert http.get(f"{url}/hello").json() == {"from": "host"}
            assert "gradio" in http.get(f"{url}/lens/").text
        client = client_module.Client(
            f"{url}/lens/", verbose=False, httpx_kwargs={"trust_env": False}
        )
        session_id = app.store.resolve("demo-regression").id
        summary, table, _ = client.predict(session_id, api_name="/open_session")
        assert summary["stream"] == "shapes-baseline"
        assert table["headers"] == panels.FRAME_HEADERS
        assert json.dumps(table["data"][0])
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_dropped_requests_do_not_hang(app: sl.App) -> None:
    def slow(value: Any) -> Any:
        time.sleep(0.05)
        return value

    app.stream(slow, input="json", output="json", name="slow", queue_size=1)

    async def run() -> None:
        bridge = await Bridge(app, "slow").open()
        results = await asyncio.wait_for(asyncio.gather(*(bridge.request(i) for i in range(6))), 5)
        assert results[-1] is not None
        assert None in results
        await bridge.close()

    run_sync(run())


def test_empty_application() -> None:
    with pytest.raises(ConfigurationError, match="no streams"):
        panels.create_blocks(sl.App())


def test_comparison_offers_only_streams_that_fit_the_session(app: sl.App) -> None:
    seed_demo_sessions(app)
    with gr.Blocks(analytics_enabled=False) as blocks:
        panels.comparison_panel(app)
    boxes = {b.label: b for b in blocks.blocks.values() if isinstance(b, gr.Dropdown)}
    names = ["shapes-baseline", "shapes-candidate"]
    assert [value for _, value in boxes["Baseline"].choices] == names
    assert [boxes["Baseline"].value, boxes["Candidate"].value] == names
