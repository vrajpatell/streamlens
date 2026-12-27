"""A real peer connection (aiortc) against a stream mounted in FastAPI."""

from __future__ import annotations

import asyncio
import fractions
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.demo import create_demo_app
from streamlens.errors import ConfigurationError

from .conftest import need

need("fastrtc")
aiortc = need("aiortc")
av = need("av")
fastapi = need("fastapi")
httpx = need("httpx")

from streamlens.integrations.fastrtc import create_stream, rtc_configuration  # noqa: E402


class Camera(aiortc.VideoStreamTrack):
    async def recv(self) -> Any:
        pts, base = await self.next_timestamp()
        pixels = np.zeros((120, 160, 3), np.uint8)
        pixels[20:100, 20:100] = 255
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        frame.pts, frame.time_base = pts, base
        return frame


class Microphone(aiortc.AudioStreamTrack):
    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self.position = 0

    async def recv(self) -> Any:
        await asyncio.sleep(0.02)
        t = (np.arange(960) + self.position) / 48_000
        samples = (np.sin(2 * np.pi * 440 * t) * 12_000).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(samples[None, :], format="s16", layout="mono")
        frame.sample_rate = 48_000
        frame.pts, frame.time_base = self.position, fractions.Fraction(1, 48_000)
        self.position += 960
        return frame


async def _connect(host: Any, track: Any, name: str) -> tuple[Any, asyncio.Queue[Any]]:
    peer = aiortc.RTCPeerConnection()
    received: asyncio.Queue[Any] = asyncio.Queue()
    peer.on("track", received.put_nowait)
    peer.addTrack(track)
    peer.createDataChannel("text")
    await peer.setLocalDescription(await peer.createOffer())
    transport = httpx.ASGITransport(app=host)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        answer = await http.post(
            "/webrtc/offer",
            json={"sdp": peer.localDescription.sdp, "type": "offer", "webrtc_id": name},
        )
    body = answer.json()
    assert "sdp" in body, body
    await peer.setRemoteDescription(aiortc.RTCSessionDescription(body["sdp"], body["type"]))
    return peer, received


def test_video_is_annotated_measured_and_recorded(tmp_path: Path) -> None:
    async def run() -> None:
        app = create_demo_app(store=tmp_path)
        seen: list[Any] = []
        stream = create_stream(
            app, "shapes-baseline", record="rtc",
            on_result=lambda connection, item, result: seen.append((connection, result.output)),
        )  # fmt: skip
        host = fastapi.FastAPI()
        stream.mount(host)
        peer, tracks = await _connect(host, Camera(), "camera-1")
        try:
            track = await asyncio.wait_for(tracks.get(), 5)
            coloured = False
            for _ in range(90):
                pixels = (await asyncio.wait_for(track.recv(), 5)).to_ndarray(format="rgb24")
                spread = pixels.max(axis=2).astype(int) - pixels.min(axis=2)
                if coloured := bool((spread > 60).any()):  # the box is drawn in colour
                    break
            assert coloured
            assert seen[-1][0] == "camera-1"
            assert seen[-1][1][0]["label"] == "square"
            assert stream.metrics()["camera-1"].counters.completed > 0
        finally:
            await peer.close()
        for _ in range(100):
            if not stream.metrics():
                break
            await asyncio.sleep(0.05)
        assert stream.metrics() == {}
        await asyncio.sleep(0.3)
        session = sl.load_session("rtc", store=tmp_path)
        assert session.status == "complete"
        assert session.record.inputs_recorded is False
        assert len(session) > 0

    asyncio.run(run())


def test_audio_results_and_playback(tmp_path: Path) -> None:
    async def run() -> None:
        app = sl.App(store=tmp_path)
        app.stream(lambda chunk: chunk, input="microphone", output="audio", name="echo")
        stream = create_stream(app, "echo")
        host = fastapi.FastAPI()
        stream.mount(host)
        peer, tracks = await _connect(host, Microphone(), "mic-1")
        try:
            track = await asyncio.wait_for(tracks.get(), 5)
            loudest = 0
            for _ in range(200):
                frame = await asyncio.wait_for(track.recv(), 5)
                loudest = max(loudest, int(np.abs(frame.to_ndarray().astype(int)).max()))
                if loudest > 3000:
                    break
            assert loudest > 3000
        finally:
            await peer.close()

    asyncio.run(run())


def test_connection_limit(tmp_path: Path) -> None:
    async def run() -> None:
        app = create_demo_app(store=tmp_path)
        stream = create_stream(app, "shapes-baseline", max_connections=1)
        host = fastapi.FastAPI()
        stream.mount(host)
        peer, _ = await _connect(host, Camera(), "a")
        try:
            with pytest.raises(AssertionError, match="concurrency_limit_reached"):
                await _connect(host, Camera(), "b")
        finally:
            await peer.close()

    asyncio.run(run())


def test_configuration(tmp_path: Path) -> None:
    assert rtc_configuration() is None
    assert rtc_configuration("hosted", turn={"iceServers": []}) == {"iceServers": []}
    with pytest.raises(ConfigurationError, match="TURN"):
        rtc_configuration("hosted")
    with pytest.raises(ConfigurationError, match="Unknown mode"):
        rtc_configuration("cloud")
    app = create_demo_app(store=tmp_path)
    with pytest.raises(ConfigurationError, match="audio and video only"):
        create_stream(app, "word-stream")
