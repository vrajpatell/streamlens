"""WebRTC transport through FastRTC (``pip install "streamlens-ml[webrtc]"``).

WebRTC suits high-rate audio and video over real networks: it adapts the bitrate and skips late
packets. The built-in WebSocket transport needs no extra packages and delivers every result.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from streamlens.core.types import AudioChunk
from streamlens.errors import ConfigurationError
from streamlens.integrations._bridge import Bridge
from streamlens.outputs.normalize import to_jsonable
from streamlens.runtime.engine import ItemResult, WorkItem
from streamlens.schemas.records import MetricsSnapshot
from streamlens.utils import require

if TYPE_CHECKING:
    from streamlens.core.app import App

_MAX_WAITING = 8


def rtc_configuration(
    mode: str = "local", *, turn: dict[str, Any] | Callable[..., Any] | None = None
) -> Any:
    """Connection settings for the browser.

    ``"local"`` needs none: peers on one machine or network connect directly. ``"hosted"``
    servers (containers, Spaces, clouds) are normally unreachable for WebRTC without a TURN
    relay, so one is required; for example ``turn=fastrtc.get_cloudflare_turn_credentials_async``.
    """
    if mode == "local":
        return None
    if mode != "hosted":
        raise ConfigurationError(f"Unknown mode '{mode}'.", hint='Use "local" or "hosted".')
    if turn is None:
        raise ConfigurationError(
            "Hosted WebRTC needs a TURN server.",
            hint="Pass turn= with an RTCConfiguration dictionary or one of FastRTC's "
            "get_*_turn_credentials functions, or use the built-in WebSocket transport.",
        )
    return turn


def create_stream(
    app: App,
    stream: str | None = None,
    *,
    mode: str = "local",
    turn: dict[str, Any] | Callable[..., Any] | None = None,
    record: str | None = None,
    consent: bool = False,
    max_connections: int = 4,
    max_seconds: float | None = None,
    on_result: Callable[[str, WorkItem, ItemResult], None] | None = None,
    **options: Any,
) -> Any:
    """Expose a camera or microphone stream as a ``fastrtc.Stream``.

    Mount it with ``.mount(fastapi_app)`` or open its Gradio interface with ``.ui.launch()``.
    Each connection gets a session of its own, which ends with the connection.

    - Video: the browser receives its frames back with the newest result drawn on them
      (``render``), or the output image. Video keeps its rate even when the model is slower.
    - Audio: audio outputs are played back.
    - Every result is also available from ``stream.output_stream(webrtc_id)``.

    ``stream.metrics()`` returns measurements per connection. ``record`` names recorded
    sessions; raw audio and video is stored only with ``consent=True``.
    """
    fastrtc = require("fastrtc", extra="webrtc", feature="WebRTC streaming")
    definition = app.get(stream)
    kind = definition.payload_kind
    if kind not in ("image", "audio"):
        raise ConfigurationError(
            f"Stream '{definition.name}' takes {definition.input} input; WebRTC carries audio "
            "and video only."
        )
    settings = {"record": record, "consent": consent, "source": "webrtc", **options}
    connections: dict[str, _Connection] = {}

    def connect() -> _Connection:
        connection_id = fastrtc.get_current_context().webrtc_id
        existing = connections.get(connection_id)
        if existing is None:
            forward = None
            if on_result is not None:

                def forward(item: WorkItem, result: ItemResult) -> None:
                    on_result(connection_id, item, result)

            existing = _Connection(app, definition.name, forward, settings)
            connections[connection_id] = existing
        return existing

    class InstrumentedStream(fastrtc.Stream):  # type: ignore[name-defined]
        def metrics(self) -> dict[str, MetricsSnapshot]:
            return {key: value.bridge.snapshot() for key, value in connections.items()}

        async def handle_offer(self, body: Any, set_outputs: Any) -> Any:
            answer = await super().handle_offer(body, set_outputs)
            if kind == "image" and body.get("webrtc_id") in self.connections and "sdp" in body:
                # Outside Gradio, FastRTC echoes frames until inputs are set; the first
                # argument is a placeholder that it replaces with the frame.
                self.set_input(body["webrtc_id"], None)
            return answer

        def clean_up(self, webrtc_id: str) -> Any:
            closing = connections.pop(webrtc_id, None)
            if closing is not None:
                closing.close()
            return super().clean_up(webrtc_id)

    handler: Any
    if kind == "image":

        def handler(frame: np.ndarray[Any, Any]) -> Any:
            # FastRTC calls this on its event loop, so it only hands the frame over.
            connection = connect()
            rgb = frame[:, :, ::-1].copy()
            connection.offer(rgb)
            shown = connection.draw(rgb)[:, :, ::-1]
            if connection.results:
                return shown, fastrtc.AdditionalOutputs(connection.results.pop(0))
            return shown

    else:

        class AudioHandler(fastrtc.AsyncStreamHandler):  # type: ignore[name-defined]
            def __init__(self) -> None:
                super().__init__(input_sample_rate=16_000, output_sample_rate=24_000)
                self.connection: _Connection | None = None

            def copy(self) -> AudioHandler:
                return AudioHandler()

            async def receive(self, frame: tuple[int, np.ndarray[Any, Any]]) -> None:
                if self.connection is None:
                    self.connection = connect()
                rate, samples = frame
                mono = np.asarray(samples).reshape(-1).astype(np.float32) / 32768.0
                self.connection.offer(AudioChunk(mono, rate))

            async def emit(self) -> Any:
                if self.connection is None:
                    await asyncio.sleep(0.02)
                    return None
                value = await fastrtc.wait_for_item(self.connection.audio)
                if isinstance(value, AudioChunk):
                    played = value.mono().resample(24_000).samples
                    return 24_000, (np.clip(played, -1, 1) * 32767).astype(np.int16)[None, :]
                return None if value is None else fastrtc.AdditionalOutputs(value)

            async def shutdown(self) -> None:
                self.connection = None

        handler = AudioHandler()

    return InstrumentedStream(
        handler,
        modality="video" if kind == "image" else "audio",
        mode="send-receive",
        rtc_configuration=rtc_configuration(mode, turn=turn),
        concurrency_limit=max_connections,
        time_limit=max_seconds,
        verbose=False,
    )


class _Connection:
    """Feeds one engine session from a peer connection without blocking media."""

    def __init__(
        self,
        app: App,
        stream: str,
        forward: Callable[[WorkItem, ItemResult], None] | None,
        settings: dict[str, Any],
    ) -> None:
        self._forward = forward
        self.bridge = Bridge(app, stream, on_result=self._on_result, **settings)
        self.results: list[Any] = []
        self.audio: asyncio.Queue[Any] = asyncio.Queue()
        self._latest: Any = None
        self._pending: asyncio.Queue[Any] = asyncio.Queue(maxsize=_MAX_WAITING)
        self._task = asyncio.create_task(self._pump(), name="streamlens-webrtc")

    async def _pump(self) -> None:
        await self.bridge.open()
        try:
            while True:
                await self.bridge.engine.submit(await self._pending.get())
        finally:
            await self.bridge.close()

    def offer(self, value: Any) -> None:
        # Fills only while the model is still being set up; afterwards the engine's own queue
        # applies its backpressure policy and counts what it drops.
        if self._pending.full():
            self._pending.get_nowait()
        self._pending.put_nowait(value)

    def _on_result(self, item: WorkItem, result: ItemResult) -> None:
        if result.status == "ok":
            self._latest = result.output
        if isinstance(result.output, AudioChunk):
            self.audio.put_nowait(result.output)
        else:
            media = isinstance(result.output, np.ndarray)
            message = {
                "seq": item.seq,
                "status": result.status,
                "output": None if media else to_jsonable(result.output),
                "error": result.error.message if result.error else None,
                "processing_ms": result.timing.processing_ms,
            }
            if self.bridge.definition.payload_kind == "audio":
                self.audio.put_nowait(message)
            else:
                self.results.append(message)
                del self.results[:-_MAX_WAITING]
        if self._forward is not None:
            self._forward(item, result)

    def draw(self, frame: Any) -> Any:
        if self._latest is None:
            return frame
        if self.bridge.definition.output == "image":
            image = np.asarray(self._latest)
            return np.repeat(image[:, :, None], 3, axis=2) if image.ndim == 2 else image
        render = self.bridge.definition.render
        return frame if render is None else np.asarray(render(frame, self._latest))

    def close(self) -> None:
        self._task.cancel()
