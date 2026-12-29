from __future__ import annotations

import asyncio
import contextlib
import json
import struct
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from starlette.requests import ClientDisconnect
from websockets.asyncio.server import ServerConnection
from websockets.asyncio.server import serve as serve_websocket
from websockets.exceptions import ConnectionClosed, InvalidStatus

import streamlens as sl
from streamlens.config import ServerConfig
from streamlens.demo import REGRESSION_FRAME, create_demo_app, seed_demo_sessions
from streamlens.errors import ConfigurationError
from streamlens.schemas.protocol import encode_frame, split_frame
from streamlens.server import launch
from tests.fixtures import SlowConsumer, baseline
from tests.integration.client import Client


def build_app() -> sl.App:
    app = create_demo_app(store=None)

    @app.stream(input="json", output="json")
    async def echo(value: Any) -> Any:
        return value

    @app.stream(input="json", output="json", timeout=0.1)
    async def fragile(value: Any) -> Any:
        if value == "slow":
            await asyncio.sleep(5)
        return 1 / value

    @app.stream(input="text", output="text", backpressure="block")
    async def flood(prompt: str) -> AsyncIterator[str]:
        for index in range(int(prompt)):
            yield f"{index} "

    @app.stream(input="microphone", output="audio")
    def louder(chunk: sl.AudioChunk) -> sl.AudioChunk:
        return sl.AudioChunk(chunk.samples * 2, chunk.sample_rate)

    @app.stream(input="tensor", output="tensor")
    def negate(array: np.ndarray) -> np.ndarray:
        return -array

    class Broken:
        def setup(self) -> None:
            raise RuntimeError("weights missing, token=abcdef123456")

        def process(self, value: Any) -> Any:
            return value

    app.stream(Broken, name="broken")
    app.stream(SlowConsumer(0.02), name="slow", input="webcam", output="predictions", queue_size=4)
    return app


CONFIG: dict[str, Any] = {
    "port": 0,
    "metrics_interval": 0.05,
    "reconnect_grace": 0.6,
    "heartbeat_interval": 0.1,
    "idle_timeout": 1.0,
    "max_payload_bytes": 1024 * 1024,
    "outbox_size": 32,
    "max_sessions": 4,
}


@pytest.fixture
def server() -> Iterator[Any]:
    with launch(build_app(), ServerConfig.build(**CONFIG), block=False) as handle:  # type: ignore[union-attr]
        yield handle


def start(stream: str, **extra: Any) -> dict[str, Any]:
    return {"type": "start", "stream": stream, **extra}


@pytest.fixture
def api(server: Any) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=server.url, trust_env=False, timeout=20) as client:
        yield client


async def wait_until(condition: Any, timeout: float = 5) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


# -- streaming ---------------------------------------------------------------------------


async def test_browser_style_video_stream(server: Any) -> None:
    client = await Client.open(server.url, start("shapes-baseline"))
    ready = await client.next()
    assert ready.type == "ready" and ready.schema_version == "1.0" and not ready.resumed
    source = sl.SyntheticFrames(10, seed=1)
    for item in range(10):
        await client.send_image(item, source.frame(item), ts=1000.0 + item)
        output = await client.next("output")
        assert (output.seq, output.client_ts, output.status) == (item, 1000.0 + item, "ok")
        assert output.payload[0]["label"] == source.label(item)
        assert output.stream_id == "shapes-baseline" and output.trace_id
        assert 0 <= output.started_ms <= output.finished_ms <= output.server_ms
        body = client.bodies[output.event_id]
        assert output.media_type == "image/jpeg" and body is not None and body[:2] == b"\xff\xd8"
    ended = await client.finish()
    assert ended.counters.completed == 10 and ended.reason == "client_stopped"
    ids = [e.event_id for e in client.events if e.event_id >= 0]
    assert ids == list(range(len(ids)))
    metrics = client.of("metrics")[-1].metrics
    assert metrics.latency["serialization"].count == 10
    with pytest.raises(ConnectionClosed):
        await client.next()


async def test_text_json_audio_and_tensor_inputs(server: Any) -> None:
    client = await Client.open(server.url, start("echo"))
    await client.send({"type": "input", "seq": 0, "data": {"a": [1, None]}})
    assert (await client.next("output")).payload == {"a": [1, None]}
    await client.finish()

    client = await Client.open(server.url, start("louder"))
    pcm = np.array([1000, -1000], "<i2").tobytes()
    header = {"type": "input", "seq": 0, "sample_rate": 16000}
    await client.socket.send(_frame(header, pcm))
    output = await client.next("output")
    assert output.payload["sample_rate"] == 16000
    body = client.bodies[output.event_id]
    assert body is not None
    assert abs(np.frombuffer(body, "<i2") - [2000, -2000]).max() <= 1
    await client.finish()

    client = await Client.open(server.url, start("negate"))
    from streamlens.outputs.codec import decode_array, encode_array

    for seq, size in enumerate((3, 5000)):
        await client.socket.send(
            _frame({"type": "input", "seq": seq}, encode_array(np.arange(size)))
        )
        output = await client.next("output")
        body = client.bodies[output.event_id]
        values = decode_array(body) if body else np.array(output.payload["data"])
        np.testing.assert_array_equal(values, -np.arange(size))
    await client.finish()


def _frame(header: dict[str, Any], body: bytes) -> bytes:
    raw = json.dumps(header).encode()
    return b"SLN\x01" + struct.pack(">I", len(raw)) + raw + body


async def test_tokens_stream_in_order_and_can_be_cancelled(server: Any) -> None:
    client = await Client.open(server.url, start("word-stream"))
    await client.send({"type": "input", "seq": 0, "data": "hello"})
    await client.next("chunk")
    await client.next("chunk")
    await client.send({"type": "control", "action": "cancel"})
    output = await client.next("output")
    assert output.status == "cancelled" and output.chunks < 20
    await client.send({"type": "input", "seq": 1, "data": "again"})
    output = await client.next("output")
    chunks = [c for c in client.of("chunk") if c.seq == 1]
    assert [c.index for c in chunks] == list(range(output.chunks))
    assert "".join(c.payload for c in chunks) == output.payload
    assert output.timing.first_output_ms > 0
    ended = await client.finish()
    assert ended.counters.cancelled == 1


async def test_server_side_source_sends_input_previews(server: Any) -> None:
    source = {"type": "synthetic", "options": {"frames": 12, "seed": 2}, "realtime": False}
    client = await Client.open(
        server.url, start("edges", source=source, options={"backpressure": "block"})
    )
    ended = await client.next("ended")
    assert ended.reason == "source_finished" and ended.counters.completed == 12
    assert [e.seq for e in client.of("input")] == list(range(12))
    assert all(client.bodies[e.event_id] for e in client.of("input") + client.of("output"))


async def test_pause_and_resume_a_server_source(server: Any) -> None:
    source = {"type": "synthetic", "options": {"frames": 100000, "fps": 100}}
    client = await Client.open(server.url, start("shapes-baseline", source=source))
    await client.next("output")
    await client.send({"type": "control", "action": "pause"})
    await asyncio.sleep(0.15)
    await client.send({"type": "ping", "id": 1, "client_ts": 5.5})
    pong = await client.next("pong")
    assert (pong.id, pong.client_ts) == (1, 5.5)
    before = [e.metrics.counters.accepted for e in client.of("metrics")][-1]
    first = (await client.next("metrics")).metrics.counters.accepted
    await asyncio.sleep(0.1)
    assert (await client.next("metrics")).metrics.counters.accepted == first >= before
    await client.send({"type": "control", "action": "resume"})
    await client.next("output")
    await client.send({"type": "stop", "drain": False})
    await client.next("ended")


async def test_overload_is_reported_to_the_client(server: Any) -> None:
    client = await Client.open(server.url, start("slow"))
    await client.next("ready")
    frame = sl.SyntheticFrames(1).frame(0)
    for seq in range(60):
        await client.send_image(seq, frame)
    ended = await client.finish()
    c = ended.counters
    assert c.accepted == 60 == c.completed + c.dropped and c.dropped > 0
    metrics = client.of("metrics")[-1].metrics
    assert metrics.queue_high_watermark <= metrics.queue_capacity == 4
    assert metrics.dropped_ratio == pytest.approx(c.dropped / 60)


async def test_duplicates_and_late_inputs_are_counted(server: Any) -> None:
    client = await Client.open(server.url, start("echo"))
    for seq in (0, 1, 1, 5, 3):
        await client.send({"type": "input", "seq": seq, "data": seq})
    c = (await client.finish()).counters
    assert (c.completed, c.duplicates, c.out_of_order, c.gaps) == (3, 1, 1, 3)


async def test_processor_errors_and_timeouts_keep_the_session_alive(
    server: Any, api: httpx.Client
) -> None:
    client = await Client.open(server.url, start("fragile"))
    for seq, value in enumerate([0, "slow", 4]):
        await client.send({"type": "input", "seq": seq, "data": value})
        await client.next("output")
    outputs = client.of("output")
    assert [o.status for o in outputs] == ["error", "timeout", "ok"]
    assert outputs[0].error.exception == "ZeroDivisionError"
    await client.finish()
    logs = api.get("/api/logs", params={"level": "error"}).json()
    assert {(e["event"], e["seq"]) for e in logs} >= {
        ("inference.error", 0),
        ("inference.error", 1),
    }
    assert logs[0]["trace_id"] == outputs[0].trace_id
    after = api.get("/api/logs", params={"after": logs[-1]["id"], "level": "error"}).json()
    assert after == []


# -- slow and vanishing clients ----------------------------------------------------------


async def test_slow_reader_loses_no_text(server: Any) -> None:
    client = await Client.open(server.url, start("flood"), max_queue=1)
    await client.send({"type": "input", "seq": 0, "data": "3000"})
    await asyncio.sleep(0.3)  # let every buffer between server and client fill up
    output = await client.next("output", timeout=20)
    assert "".join(c.payload for c in client.of("chunk")) == output.payload
    assert output.chunks == 3000
    await client.finish()


async def test_reconnect_resumes_without_losing_or_repeating_events(server: Any) -> None:
    client = await Client.open(server.url, start("word-stream"))
    ready = await client.next("ready")
    await client.send({"type": "input", "seq": 0, "data": "hello there"})
    for _ in range(3):
        last = await client.next("chunk")
    client.socket.transport.abort()  # simulate a lost network without a closing handshake

    resumed = await Client.open(
        server.url,
        {
            "type": "resume",
            "session_id": ready.session_id,
            "token": ready.token,
            "last_event_id": last.event_id,
        },
    )
    again = await resumed.next("ready")
    assert again.resumed and again.next_seq == 1
    output = await resumed.next("output")
    text = "".join(c.payload for c in client.of("chunk") + resumed.of("chunk"))
    assert text == output.payload
    await resumed.finish()


async def test_newer_connection_replaces_the_old_one(server: Any) -> None:
    client = await Client.open(server.url, start("echo"))
    ready = await client.next("ready")
    resume = {"type": "resume", "session_id": ready.session_id, "token": ready.token}
    second = await Client.open(server.url, resume)
    await second.next("ready")
    await second.send({"type": "input", "seq": 0, "data": 1})
    assert (await second.next("output")).payload == 1
    with pytest.raises(ConnectionClosed):
        while True:
            await client.next(timeout=3)
    assert client.socket.close_code == 4409
    await second.finish()


async def test_abandoned_sessions_are_reaped(server: Any, api: httpx.Client) -> None:
    client = await Client.open(server.url, start("word-stream"))
    ready = await client.next("ready")
    await client.send({"type": "input", "seq": 0, "data": "x"})
    client.socket.transport.abort()
    live = lambda: api.get("/api/live").json()["active"]  # noqa: E731
    assert live() == 1
    await wait_until(lambda: live() == 0)
    resume = {"type": "resume", "session_id": ready.session_id, "token": ready.token}
    late = await Client.open(server.url, resume)
    assert (await late.next("error")).error.code == "session_closed"


async def test_resume_requires_the_token(server: Any) -> None:
    client = await Client.open(server.url, start("echo"))
    ready = await client.next("ready")
    thief = await Client.open(
        server.url, {"type": "resume", "session_id": ready.session_id, "token": "guess"}
    )
    assert (await thief.next("error")).fatal
    await client.finish()


async def test_waiting_clients_stay_connected_by_answering_heartbeats(server: Any) -> None:
    client = await Client.open(server.url, start("echo"))
    with pytest.raises(TimeoutError):
        await client.next("ended", timeout=1.6)  # longer than the idle timeout
    await client.send({"type": "input", "seq": 0, "data": 1})
    assert (await client.next("output")).payload == 1
    await client.finish()


async def test_inputs_without_a_result_are_reported(server: Any) -> None:
    """A client that waits for the result of an input must always hear about it."""
    client = await Client.open(server.url, start("shapes-baseline", options={"sample_every": 5}))
    await client.send_image(5, sl.SyntheticFrames(1).frame(0))
    assert (await client.next("output")).seq == 5
    for seq, reason in ((6, "sampled_out"), (3, "out_of_order")):
        await client.send_image(seq, sl.SyntheticFrames(1).frame(0), ts=7.0)
        event = await client.next("dropped", "output")
        assert (event.type, event.seq, event.reason, event.client_ts) == (
            "dropped", seq, reason, 7.0,
        )  # fmt: skip
    await client.send_image(5, sl.SyntheticFrames(1).frame(0))  # a duplicate already has a result
    await client.socket.send(_frame({"type": "input", "seq": 10}, b"not a jpeg"))
    assert (await client.next("error", "dropped")).seq == 10
    await client.socket.send(_frame({"type": "input", "seq": 15}, b"x" * (1024 * 1024 + 70_000)))
    event = await client.next("error", "dropped")
    assert (event.error.code, event.seq) == ("payload_too_large", 15)
    await client.finish()


async def test_the_test_client_reads_on_while_the_connection_closes() -> None:
    """A ping must not hold up reading: a closing connection sends it only once all is read."""
    beat = {"type": "heartbeat", "schema_version": "1.0", "session_id": "s", "stream_id": "s",
            "server_ms": 0.0}  # fmt: skip

    async def handler(socket: ServerConnection) -> None:
        await socket.recv()
        for index in range(20):
            await socket.send(json.dumps({**beat, "event_id": index}))

    async with serve_websocket(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        client = await Client.open(f"http://127.0.0.1:{port}", {}, max_queue=1)
        await asyncio.sleep(0.1)  # everything has arrived, including the closing handshake
        for index in range(20):
            assert (await client.next(timeout=3)).event_id == index


async def test_silent_clients_time_out_but_heartbeats_flow(server: Any) -> None:
    client = await Client.open(server.url, start("echo"))
    client.answers_heartbeats = False
    await client.next("heartbeat")
    with pytest.raises(ConnectionClosed):
        while True:
            await client.next(timeout=4)
    assert client.socket.close_code == 4408


async def test_sessions_are_isolated_and_limited(server: Any) -> None:
    clients = [await Client.open(server.url, start("echo")) for _ in range(4)]
    ids = {(await c.next("ready")).session_id for c in clients}
    assert len(ids) == 4
    extra = await Client.open(server.url, start("echo"))
    assert (await extra.next("error")).error.code == "capacity_exceeded"
    for index, client in enumerate(clients):
        await client.send({"type": "input", "seq": 0, "data": index})
    for index, client in enumerate(clients):
        assert (await client.next("output")).payload == index
        await client.finish()


async def test_rapid_reconnects_leave_nothing_behind(server: Any, api: httpx.Client) -> None:
    for _ in range(15):
        client = await Client.open(server.url, start("echo"))
        await client.next("ready")
        await client.send({"type": "stop", "drain": False})
        client.socket.transport.abort()
        await wait_until(lambda: api.get("/api/live").json()["active"] < 4)
    await wait_until(lambda: api.get("/api/live").json()["active"] == 0)


# -- invalid messages --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "code"),
    [
        ({"type": "input", "seq": 0}, "protocol_error"),
        ({"type": "launch"}, "protocol_error"),
        ({"type": "start"}, "protocol_error"),
        ({"type": "start", "stream": "x", "schema_version": "9.9"}, "protocol_error"),
        ({"type": "start", "stream": "x", "extra": 1}, "protocol_error"),
        ({"type": "start", "stream": "missing"}, "configuration_error"),
        ({"type": "start", "stream": "echo", "options": {"executor": "process"}},
         "configuration_error"),
        ({"type": "start", "stream": "echo", "options": {"queue_size": 5000}},
         "configuration_error"),
        ({"type": "start", "stream": "echo", "source": {"type": "synthetic"}},
         "configuration_error"),
        ({"type": "start", "stream": "echo", "source": {"type": "session"}},
         "configuration_error"),
        ({"type": "start", "stream": "echo", "source": {"type": "plugin", "name": "x"}},
         "plugin_error"),
        ({"type": "start", "stream": "broken"}, "internal_error"),
    ],
)  # fmt: skip
async def test_bad_first_messages(server: Any, first: dict[str, Any], code: str) -> None:
    client = await Client.open(server.url, first)
    event = await client.next("error")
    assert (event.error.code, event.fatal) == (code, True)
    assert "abcdef" not in event.error.message
    with pytest.raises(ConnectionClosed):
        await client.next()


async def test_payload_problems_do_not_end_the_session(server: Any) -> None:
    client = await Client.open(server.url, start("shapes-baseline"))
    await client.socket.send(_frame({"type": "input", "seq": 0}, b"not a jpeg"))
    assert (await client.next("error")).error.code == "payload_error"
    await client.socket.send(_frame({"type": "input", "seq": 1}, b"x" * (1024 * 1024 + 70_000)))
    event = await client.next("error")
    assert event.error.code == "payload_too_large" and not event.fatal
    await client.send_image(2, sl.SyntheticFrames(1).frame(0))
    assert (await client.next("output")).status == "ok"
    await client.finish()


@pytest.mark.parametrize(
    "bad",
    ["{", '{"type":"start","stream":"echo"}', b"XXXX", b"SLN\x02\0\0\0\0", b"SLN\x01\0\1\0\0{"],
)
async def test_protocol_violations_close_the_connection(server: Any, bad: str | bytes) -> None:
    client = await Client.open(server.url, start("echo"))
    await client.socket.send(bad)
    event = await client.next("error")
    assert event.fatal and event.error.code == "protocol_error"
    with pytest.raises(ConnectionClosed):
        while True:
            await client.next()
    assert client.socket.close_code == 4400


def test_binary_framing_round_trip() -> None:
    from streamlens.schemas.protocol import InputMessage

    data = encode_frame(InputMessage(type="input", seq=3), b"\0body")
    assert isinstance(data, bytes)
    header, body = split_frame(data)
    assert json.loads(header)["seq"] == 3 and body == b"\0body"


# -- recording, replay, and comparison over HTTP -----------------------------------------


async def _record(server: Any, *, consent: bool, count: int = 20) -> str:
    client = await Client.open(
        server.url,
        start("shapes-baseline", record={"name": "browser run", "consent": consent},
              options={"backpressure": "block"}),
    )  # fmt: skip
    ready = await client.next("ready")
    assert ready.recording and ready.recording_inputs is consent
    source = sl.SyntheticFrames(count, seed=3)
    for seq in range(count):
        await client.send_image(seq, source.frame(seq))
    ended = await client.finish()
    return str(ended.recorded_session_id)


def finish_job(api: httpx.Client, response: httpx.Response) -> dict[str, Any]:
    assert response.status_code == 202, response.text
    job = response.json()
    deadline = time.monotonic() + 30
    while job["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
        job = api.get(f"/api/jobs/{job['id']}").json()
    return dict(job)


async def test_record_replay_compare_and_export_over_http(
    server: Any, api: httpx.Client, tmp_path: Path
) -> None:
    session_id = await _record(server, consent=True)
    record = api.get(f"/api/sessions/{session_id}").json()
    assert (record["frames"], record["kind"], record["consent"]) == (20, "live", True)
    frames = api.get(f"/api/sessions/{session_id}/frames", params={"start": 5, "limit": 3}).json()
    assert [f["seq"] for f in frames] == [5, 6, 7]
    assert frames[0]["input"]["media_type"] == "image/jpeg"  # stored exactly as received
    image = api.get(f"/api/sessions/{session_id}/frames/5/input")
    assert image.headers["content-type"] == "image/jpeg" and image.content[:2] == b"\xff\xd8"
    assert api.get(f"/api/sessions/{session_id}/frames/5/output").json()[0]["label"]

    job = finish_job(
        api, api.post(f"/api/sessions/{session_id}/replays", json={"stream": "shapes-baseline"})
    )
    assert job["status"] == "succeeded" and job["done"] == 20
    assert job["result"]["verdict"] == "match" and job["result"]["input_mismatches"] == 0
    replayed = job["session_id"]
    assert api.get("/api/sessions", params={"parent_id": session_id}).json()["total"] == 1
    report = api.get("/api/compare", params={"baseline": session_id, "candidate": replayed}).json()
    assert report["compared"] == 20
    markdown = api.get(
        "/api/compare/report.md", params={"baseline": session_id, "candidate": replayed}
    )
    assert (
        "Verdict: match" in markdown.text
        and "attachment" in markdown.headers["content-disposition"]
    )
    assert "Compared frames" in api.get(f"/api/jobs/{job['id']}/report.md").text

    note = api.post(f"/api/sessions/{session_id}/annotations", json={"text": "hm", "seq": 4})
    assert note.status_code == 201
    timeline = api.get(f"/api/sessions/{session_id}/timeline").json()
    assert len(timeline["points"]) == 20 and timeline["annotations"][0]["text"] == "hm"
    assert timeline["points"][0]["label"] in ("circle", "square", "triangle")

    bundle = api.get(f"/api/sessions/{session_id}/export").content
    uploaded = api.post("/api/sessions/import", files={"file": ("x.slens", bundle)})
    assert uploaded.status_code == 201 and uploaded.json()["kind"] == "import"
    assert api.get(f"/api/sessions/{uploaded.json()['id']}/verify").json()["ok"]
    bad = api.post("/api/sessions/import", files={"file": ("x.slens", b"junk")})
    assert (bad.status_code, bad.json()["error"]["code"]) == (409, "bundle_error")
    assert api.delete(f"/api/sessions/{session_id}").status_code == 204
    assert api.get(f"/api/sessions/{session_id}").status_code == 404


async def test_recording_without_consent_keeps_no_media(server: Any, api: httpx.Client) -> None:
    session_id = await _record(server, consent=False, count=3)
    [first, *_] = api.get(f"/api/sessions/{session_id}/frames").json()
    assert first["input"] is None and first["output"]["inline"]
    assert api.get(f"/api/sessions/{session_id}/frames/0/input").status_code == 409
    response = api.post(f"/api/sessions/{session_id}/replays", json={"stream": "edges"})
    assert response.status_code == 409 and "consent" in response.json()["error"]["message"]


def test_seeded_demo_and_model_comparison(api: httpx.Client, server: Any) -> None:
    app = server._app
    baseline_id, candidate_id = seed_demo_sessions(app)
    assert seed_demo_sessions(app) == []
    report = api.get(
        "/api/compare", params={"baseline": baseline_id, "candidate": candidate_id}
    ).json()
    assert report["first_divergence"]["seq"] == REGRESSION_FRAME
    assert report["verdict"] == "regression"
    pair = {"baseline": baseline_id, "candidate": candidate_id}
    why = api.get("/api/investigate", params=pair).json()
    assert why["suspicions"][0]["factor"] == "brightness"
    assert why["suspicions"][0]["testable"] and why["suspicions"][0]["experiment"] is None
    text = api.get("/api/investigate/report.md", params=pair)
    assert "treats dark images differently" in text.text
    assert "investigation.md" in text.headers["content-disposition"]
    labels = {**pair, "labels_above": 0.5}
    report = api.get("/api/compare", params=labels).json()
    assert report["tolerance"]["labels_above"] == 0.5 and report["divergent"] == 180
    for path in ("compare", "investigate"):
        assert "score above 0.5 were" in api.get(f"/api/{path}/report.md", params=labels).text
    job = finish_job(api, api.post("/api/investigations", json=labels))
    assert job["result"]["labels_above"] == 0.5
    assert api.get("/api/compare", params={**pair, "labels_above": -1}).status_code == 422
    job = finish_job(api, api.post("/api/investigations", json=pair))
    assert job["result"]["suspicions"][0]["experiment"]["outcome"] == "supported"
    assert "Test: supported" in api.get(f"/api/jobs/{job['id']}/report.md").text
    page = api.get("/api/sessions", params={"query": "demo-reg", "sort": "name"}).json()
    assert page["total"] == 2
    job = finish_job(
        api,
        api.post(
            "/api/comparisons",
            json={"streams": ["shapes-baseline", "shapes-candidate"], "session_id": baseline_id},
        ),
    )
    assert job["result"]["models"]["shapes-baseline"]["accuracy"] == 1.0
    assert job["result"]["regressions"]["shapes-candidate"]["divergent"] > 0
    assert "# Model comparison" in api.get(f"/api/jobs/{job['id']}/report.md").text
    failed = finish_job(
        api,
        api.post("/api/comparisons", json={"streams": ["shapes-baseline", "edges"],
                                           "synthetic_frames": 2}),
    )  # fmt: skip
    assert failed["status"] == "failed" and "different kinds" in failed["error"]["message"]
    assert api.get("/api/jobs/nope").status_code == 404


async def test_stored_sessions_can_drive_a_live_stream(server: Any) -> None:
    session_id = await _record(server, consent=True, count=6)
    source = {"type": "session", "name": session_id, "realtime": False}
    client = await Client.open(
        server.url, start("edges", source=source, options={"backpressure": "block"})
    )
    assert (await client.next("ended")).counters.completed == 6


def test_info_live_and_errors(api: httpx.Client) -> None:
    info = api.get("/api/info").json()
    assert info["protocol_version"] == "1.0" and "shapes-baseline" in {
        s["name"] for s in info["streams"]
    }
    live = api.get("/api/live").json()
    assert live["active"] == 0 and live["capacity"] == 4 and live["resources"]["memory_mb"] > 10
    assert api.get("/api/sessions/none").json()["error"]["code"] == "session_not_found"
    assert api.get("/api/sessions", params={"limit": 10**6}).status_code == 422
    assert api.get("/api/health").headers["x-content-type-options"] == "nosniff"


# -- security ----------------------------------------------------------------------------


async def test_cross_site_requests_are_rejected(server: Any, api: httpx.Client) -> None:
    evil = {"origin": "https://evil.example"}
    assert api.delete("/api/sessions/x", headers=evil).status_code == 403
    assert api.delete("/api/sessions/x", headers={"origin": server.url}).status_code == 404
    rebinding = api.get("/api/info", headers={"host": "evil.example"})
    assert rebinding.status_code == 421
    with pytest.raises(InvalidStatus) as caught:
        await Client.open(server.url, start("echo"), additional_headers=evil)
    assert caught.value.response.status_code == 403


def serve(**options: Any) -> Any:
    app = sl.App()
    app.stream(baseline, name="s", input="webcam", output="predictions")
    return launch(app, ServerConfig.build(**{**CONFIG, **options}), block=False)


async def test_token_authentication() -> None:
    with serve(auth_token="s3cret-token") as handle:
        with httpx.Client(base_url=handle.url, trust_env=False) as client:
            assert client.get("/api/info").status_code == 401
            assert client.get("/api/info", params={"token": "wrong"}).status_code == 401
            bearer = {"authorization": "Bearer s3cret-token"}
            assert client.get("/api/info", headers=bearer).status_code == 200
            login = client.get("/", params={"token": "s3cret-token"})
            assert login.status_code == 303 and "HttpOnly" in login.headers["set-cookie"]
            assert client.get("/api/info").status_code == 200  # cookie from the login
        with pytest.raises(InvalidStatus):
            await Client.open(handle.url, start("s"))
        client2 = await Client.open(handle.url, start("s"), additional_headers=bearer)
        await client2.next("ready")
        await client2.finish()


async def test_read_only_mode() -> None:
    with serve(read_only=True) as handle:
        with httpx.Client(base_url=handle.url, trust_env=False) as client:
            assert client.delete("/api/sessions/x").json()["error"]["code"] == "read_only"
            assert client.post("/api/comparisons", json={"streams": ["s"]}).status_code == 403
            pair = {"baseline": "a", "candidate": "b"}
            assert client.post("/api/investigations", json=pair).status_code == 403
            assert client.get("/api/investigate", params=pair).status_code == 404
        recording = await Client.open(handle.url, start("s", record={"name": "x"}))
        assert "read-only" in (await recording.next("error")).error.message
        watching = await Client.open(handle.url, start("s"))
        await watching.next("ready")
        await watching.finish()


def test_public_binding_needs_an_explicit_choice(capfd: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ConfigurationError, match="allow_public"):
        serve(host="0.0.0.0")
    with serve(host="0.0.0.0", allow_public=True) as handle:
        port = handle.url.rsplit(":", 1)[1]
        response = httpx.get(f"http://127.0.0.1:{port}/api/info", trust_env=False)
        assert response.status_code == 401
    assert "token=" in capfd.readouterr().err


def test_port_conflicts_are_explained() -> None:
    with serve() as handle:
        port = int(handle.url.rsplit(":", 1)[1])
        with pytest.raises(ConfigurationError, match="Choose another port"):
            serve(port=port)


async def test_tracking_receives_live_metrics() -> None:
    logged: list[dict[str, float]] = []

    class Tracker:
        def start(self, name: str, config: dict[str, Any]) -> None: ...

        def log(self, metrics: dict[str, float], step: int) -> None:
            logged.append(metrics)

        def finish(self) -> None: ...

    app = sl.App()
    app.stream(lambda v: v, name="echo")
    with launch(app, ServerConfig.build(**CONFIG), tracking=Tracker, block=False) as handle:  # type: ignore[union-attr]
        client = await Client.open(handle.url, start("echo"))
        await client.send({"type": "input", "seq": 0, "data": 1})
        await client.finish()
    assert logged[-1]["throughput"] > 0


async def test_shutdown_with_connected_clients_is_prompt() -> None:
    handle = serve()
    client = await Client.open(handle.url, start("s"))
    await client.next("ready")
    started = time.monotonic()
    await asyncio.to_thread(handle.close)
    assert time.monotonic() - started < 8
    assert not handle._thread.is_alive()


async def test_embedding_in_another_asgi_application() -> None:
    from fastapi import FastAPI

    app = sl.App()
    app.stream(lambda v: v, name="echo")
    outer = FastAPI()
    outer.mount("/lens", app.asgi(allowed_hosts=("*",)))
    transport = httpx.ASGITransport(outer)
    async with httpx.AsyncClient(transport=transport, base_url="http://any.example") as client:
        assert (await client.get("/lens/api/info")).json()["streams"][0]["name"] == "echo"
    app.close()


# -- regressions found in review -----------------------------------------------------------


async def test_half_open_connection_does_not_swallow_events(server: Any) -> None:
    """After a network change the old socket looks alive to the server for a while."""
    client = await Client.open(server.url, start("flood"))
    ready = await client.next("ready")
    await client.next("metrics")  # the server now waits for the next event on this socket
    resumed = await Client.open(
        server.url,
        {"type": "resume", "session_id": ready.session_id, "token": ready.token,
         "last_event_id": client.events[-1].event_id},
    )  # fmt: skip
    await resumed.next("ready")
    await resumed.send({"type": "input", "seq": 0, "data": "50"})
    await resumed.next("output")
    ids = [e.event_id for e in resumed.events if e.event_id >= 0 and e.type != "ready"]
    assert (
        ids == list(range(ids[0], ids[0] + len(ids))) and ids[0] <= client.events[-1].event_id + 1
    )
    assert [e.index for e in resumed.of("chunk")] == list(range(50))


async def test_client_that_vanishes_while_stopping_leaves_nothing_behind(
    server: Any, api: httpx.Client
) -> None:
    message = start("flood", record={"name": "vanished"})
    client = await Client.open(server.url, message, max_queue=1)
    await client.next("ready")
    await client.send({"type": "input", "seq": 0, "data": "200000"})
    await client.next("chunk")
    await client.send({"type": "stop"})
    await asyncio.sleep(0.3)  # results no longer fit into the outbox
    client.socket.transport.abort()

    def recorded() -> str:
        page = api.get("/api/sessions", params={"query": "vanished"}).json()
        return page["sessions"][0]["status"] if page["total"] else ""

    await wait_until(lambda: recorded() == "complete", timeout=15)
    assert api.get("/api/live").json()["active"] == 0


async def test_clients_cannot_loosen_limits_set_by_the_developer(server: Any) -> None:
    async def config(stream: str, **options: Any) -> dict[str, Any]:
        client = await Client.open(server.url, start(stream, options=options))
        ready = await client.next("ready")
        await client.finish()
        return dict(ready.config)

    assert (await config("fragile", timeout=60))["timeout"] == 0.1
    assert (await config("fragile", timeout=None))["timeout"] == 0.1
    assert (await config("fragile", timeout=0.05))["timeout"] == 0.05
    assert (await config("echo", timeout=60))["timeout"] == 60


def test_uploads_are_refused_before_they_fill_the_disk() -> None:
    app = build_app()
    config = ServerConfig.build(**CONFIG, max_import_bytes=2048)
    with launch(app, config, block=False) as handle:  # type: ignore[union-attr]
        url = f"{handle.url}/api/sessions/import"
        big = b"x" * 10_000_000
        with httpx.Client(trust_env=False, timeout=20) as client:
            assert client.post(url, files={"file": ("a.slens", big)}).status_code == 413
            assert client.post(url, files={"file": ("a.slens", b"no")}).status_code != 413


async def test_uploads_without_a_length_are_cut_off() -> None:
    from streamlens.server.app import create_app

    read = 0
    replies: list[Any] = []

    async def receive() -> dict[str, Any]:
        nonlocal read
        read += 1
        return {"type": "http.request", "body": b"x" * 65536, "more_body": read < 1000}

    async def send(message: Any) -> None:
        replies.append(message)

    scope = {
        "type": "http", "method": "POST", "path": "/api/sessions/import", "query_string": b"",
        "headers": [(b"host", b"localhost"), (b"transfer-encoding", b"chunked"),
                    (b"content-type", b"multipart/form-data; boundary=b")],
        "http_version": "1.1", "scheme": "http", "client": None, "server": None, "root_path": "",
    }  # fmt: skip
    server = create_app(build_app(), ServerConfig.build(**CONFIG, max_import_bytes=2048))
    with contextlib.suppress(ClientDisconnect):
        await server(scope, receive, send)
    assert read <= 3
    assert not any(m.get("status", 500) < 400 for m in replies)


def test_cross_origin_clients_work_together_with_a_token() -> None:
    origin = "https://app.example"
    config = ServerConfig.build(**CONFIG, auth_token="secret-token", allowed_origins=(origin,))
    handle = launch(build_app(), config, block=False)
    assert handle is not None
    with handle, httpx.Client(base_url=handle.url, trust_env=False) as client:
        ask = {"origin": origin, "access-control-request-method": "GET",
               "access-control-request-headers": "authorization"}  # fmt: skip
        preflight = client.options("/api/info", headers=ask)
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == origin
        assert client.options("/api/info", headers={"origin": origin}).status_code == 401
        assert client.get("/api/info", headers={"origin": origin}).status_code == 401
        health = client.get("/api/health")
        assert (health.status_code, health.json()) == (200, {"status": "ok"})
        assert client.get("/api/health", headers={"host": "x"}).status_code == 421


def test_no_page_loads_scripts_from_elsewhere(api: httpx.Client) -> None:
    assert api.get("/api/docs").status_code == 404
    assert "//" not in api.get("/").text.replace("http://www.w3.org", "")
