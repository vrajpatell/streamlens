"""Gradio components for StreamLens applications (``pip install "streamlens-ml[gradio]"``).

``create_blocks`` builds a complete interface; ``live_panel``, ``session_viewer``, and
``comparison_panel`` add single parts to your own ``gr.Blocks``; ``mount`` serves the interface
from an existing FastAPI application.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import numpy as np

from streamlens.core.types import PAYLOAD_OF_INPUT, AudioChunk
from streamlens.errors import ConfigurationError, StreamLensError
from streamlens.integrations._bridge import Bridge
from streamlens.runtime.engine import ItemResult
from streamlens.utils import require

if TYPE_CHECKING:
    from streamlens.core.app import App
    from streamlens.core.processor import StreamDefinition

METRIC_HEADERS = ["Metric", "Value"]
FRAME_HEADERS = ["Frame", "Time (s)", "Status", "Processing (ms)", "Output"]
#: Rows shown by the session viewer; longer sessions are browsed with the slider.
MAX_ROWS = 200


def _gradio() -> Any:
    return require("gradio", extra="gradio", feature="Gradio components")


def live_panel(
    app: App, stream: str | None = None, *, interval: float = 0.1, max_seconds: float = 300.0
) -> None:
    """Run a stream on live input. Call inside ``gr.Blocks``.

    Camera frames and microphone audio arrive every ``interval`` seconds and stop after
    ``max_seconds``. Nothing is recorded. Each visitor gets an own session, closed when the
    page is.
    """
    gr = _gradio()
    definition = app.get(stream)
    kind = PAYLOAD_OF_INPUT[definition.input]
    # The bridge lives on the server; Gradio calls delete_callback when the visitor leaves.
    state = gr.State(None, delete_callback=_close, time_to_live=3600)
    with gr.Row():
        with gr.Column():
            source = _input_component(gr, definition, kind)
            live = kind in ("image", "audio") and definition.input in ("webcam", "microphone")
            button = None if live else gr.Button("Run", variant="primary")
        with gr.Column():
            output, preview = _output_components(gr, definition)
            metrics = gr.Dataframe(headers=METRIC_HEADERS, label="Measurements", interactive=False)

    async def run(value: Any, bridge: Bridge | None) -> AsyncIterator[tuple[Any, ...]]:
        if value is None or (isinstance(value, str) and not value):
            yield gr.skip(), gr.skip(), gr.skip(), bridge
            return
        if bridge is None:
            bridge = await Bridge(app, definition.name, source="gradio").open()
        converted = from_gradio(kind, value)
        shown: Any = None
        async for part in bridge.chunks(converted):
            if isinstance(part, ItemResult):
                if part.error is not None:
                    raise gr.Error(part.error.message)
                shown = _shown(definition, part.output)
                drawn = _draw(definition, converted, part.output)
                yield shown, drawn, metric_rows(bridge), bridge
            elif definition.output == "text":
                shown = (shown or "") + part
                yield shown, gr.skip(), gr.skip(), bridge

    wiring = {"inputs": [source, state], "outputs": [output, preview, metrics, state]}
    if button is None:
        source.stream(
            run, **wiring, stream_every=interval, time_limit=max_seconds, show_progress="hidden"
        )
    else:
        button.click(run, **wiring)


def _close(bridge: Bridge | None) -> None:
    if bridge is not None:
        bridge.close_from_thread()


def _input_component(gr: Any, definition: StreamDefinition, kind: str) -> Any:
    if kind == "image":
        if definition.input == "webcam":
            return gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera")
        return gr.Image(sources=["upload", "clipboard"], type="numpy", label="Image")
    if kind == "audio":
        if definition.input == "microphone":
            return gr.Audio(
                sources=["microphone"], streaming=True, type="numpy", label="Microphone"
            )
        return gr.Audio(sources=["upload"], type="numpy", label="Audio")
    if kind == "text":
        return gr.Textbox(label="Text", lines=3)
    if kind == "json":
        return gr.Code(language="json", label="JSON", value="null")
    raise ConfigurationError(f"Gradio has no input component for '{definition.input}' streams.")


def _output_components(gr: Any, definition: StreamDefinition) -> tuple[Any, Any]:
    kind = definition.output
    if kind == "image":
        output = gr.Image(label="Output", interactive=False)
    elif kind == "predictions":
        output = gr.Label(label="Predictions", num_top_classes=5)
    elif kind == "audio":
        output = gr.Audio(label="Output", interactive=False)
    elif kind == "text":
        output = gr.Textbox(label="Output", lines=6, interactive=False)
    else:
        output = gr.JSON(label="Output")
    drawn = gr.Image(label="Preview", interactive=False, visible=definition.render is not None)
    return output, drawn


def from_gradio(kind: str, value: Any) -> Any:
    """Convert a Gradio component value to the stream's native value."""
    if kind == "audio":
        rate, samples = value
        array = np.asarray(samples)
        if np.issubdtype(array.dtype, np.integer):
            array = array.astype(np.float32) / float(np.iinfo(array.dtype).max + 1)
        return AudioChunk(array.astype(np.float32), int(rate))
    if kind == "json" and isinstance(value, str):
        import json

        try:
            return json.loads(value)
        except ValueError as exc:
            raise _gradio().Error(f"This is not valid JSON: {exc}") from exc
    return value


def _shown(definition: StreamDefinition, value: Any) -> Any:
    if value is None:
        return None
    if definition.output == "audio":
        return value.sample_rate, (np.clip(value.samples, -1, 1) * 32767).astype(np.int16)
    if definition.output == "predictions":
        # gr.Label shows one entry per name; keep the best score of repeated detections.
        scores: dict[str, float] = {}
        for item in value:
            score = item.get("score")
            scores[item["label"]] = max(
                scores.get(item["label"], 0.0), 1.0 if score is None else score
            )
        return scores or None
    if isinstance(value, np.ndarray) and definition.output == "tensor":
        return value.tolist()
    return value


def _draw(definition: StreamDefinition, value: Any, output: Any) -> Any:
    return None if definition.render is None else np.asarray(definition.render(value, output))


def metric_rows(bridge: Bridge) -> list[list[Any]]:
    """Measurements of a running session as table rows."""
    snapshot = bridge.snapshot()
    rows: list[list[Any]] = [
        ["Results per second", round(snapshot.fps, 1)],
        ["Dropped", f"{snapshot.dropped_ratio:.1%}"],
        ["Errors", f"{snapshot.error_rate:.1%}"],
    ]
    for stage in ("inference", "total"):
        if (summary := snapshot.latency.get(stage)) is not None:
            rows.append(
                [f"{stage.title()} p50 / p95 (ms)", f"{summary.p50:.1f} / {summary.p95:.1f}"]
            )
    return rows


def session_viewer(app: App) -> None:
    """Browse recorded sessions. Call inside ``gr.Blocks``."""
    gr = _gradio()

    def choices() -> list[tuple[str, str]]:
        return [
            (f"{s.name} ({s.record.frames} frames)", s.id) for s in app.store.sessions(limit=100)
        ]

    initial = choices()
    first = initial[0][1] if initial else None
    with gr.Row():
        picker = gr.Dropdown(initial, value=first, label="Session", scale=4)
        refresh = gr.Button("Refresh", scale=1)
    summary = gr.JSON(label="Summary")
    frames = gr.Dataframe(headers=FRAME_HEADERS, label="Frames", interactive=False)
    position = gr.Slider(0, 1, value=0, step=1, label="Frame")
    with gr.Row():
        picture = gr.Image(label="Input image", interactive=False)
        details = gr.JSON(label="Result")

    def open_session(session_id: str | None) -> tuple[Any, ...]:
        if not session_id:
            return None, [], gr.skip()
        session = _load(app, session_id)
        record = session.record
        info = record.model_dump(
            mode="json", include={"id", "kind", "status", "stream", "model", "created_at"}
        )
        rows = [
            [
                f.seq,
                round(f.record.timestamp, 3),
                f.status,
                round(f.timing.processing_ms, 2) if f.timing else None,
                _short(f.output),
            ]
            for f in session.frames(limit=MAX_ROWS)
        ]
        last = app.store.last_seq(session_id)
        return info, rows, gr.Slider(0, max(1, last), value=0, step=1, label="Frame")

    def show_frame(session_id: str | None, seq: float) -> tuple[Any, Any]:
        if not session_id:
            return None, None
        session = _load(app, session_id)
        for frame in session.frames(start=int(seq), limit=1):
            value = frame.input
            image = value if session.record.input_kind in ("image", "webcam", "video") else None
            return image, {
                "frame": frame.seq,
                "status": frame.status,
                "output": _plain(frame.output),
                "error": frame.error.message if frame.error else None,
            }
        return None, {"message": "There is no frame at or after this number."}

    opened = [summary, frames, position]
    picker.change(open_session, picker, opened).then(
        show_frame, [picker, position], [picture, details]
    )
    position.release(show_frame, [picker, position], [picture, details])
    refresh.click(lambda: gr.Dropdown(choices()), None, picker)


def comparison_panel(app: App) -> None:
    """Replay a recorded session through two streams and compare them."""
    gr = _gradio()
    sessions = [s for s in app.store.sessions(limit=100) if s.record.inputs_recorded]
    available = [(s.name, s.id) for s in sessions]
    originals = [s.id for s in sessions if s.record.kind != "replay"]
    chosen = originals[0] if originals else None

    def fitting(session_id: str | None) -> list[str]:
        """Streams that accept the recorded inputs, the recorded one first."""
        if not session_id:
            return list(app.streams)
        record = _load(app, session_id).record
        kind = PAYLOAD_OF_INPUT[record.input_kind]
        names = [
            name
            for name, definition in app.streams.items()
            if definition.payload_kind == kind and definition.output == record.output_kind
        ]
        return sorted(names, key=lambda name: name != record.stream)

    def selection(names: list[str], position: int) -> dict[str, Any]:
        return {"choices": names, "value": names[position] if len(names) > position else None}

    names = fitting(chosen)
    with gr.Row():
        picker = gr.Dropdown(available, value=chosen, label="Recorded inputs")
        baseline = gr.Dropdown(**selection(names, 0), label="Baseline")
        candidate = gr.Dropdown(**selection(names, 1), label="Candidate")

    def update(session_id: str | None) -> tuple[Any, Any]:
        names = fitting(session_id)
        return gr.update(**selection(names, 0)), gr.update(**selection(names, 1))

    picker.change(update, picker, [baseline, candidate])
    button = gr.Button("Compare", variant="primary")
    report = gr.Markdown()

    async def compare(session_id: str | None, first: str | None, second: str | None) -> str:
        from streamlens.evaluation.compare import acompare

        if not session_id:
            raise gr.Error("Record a session first, or choose one.")
        if first is None or second is None or first == second:
            raise gr.Error("Choose two different streams.")
        try:
            result = await acompare(
                {first: app.get(first), second: app.get(second)}, _load(app, session_id)
            )
        except StreamLensError as exc:
            raise gr.Error(str(exc)) from exc
        return result.to_markdown()

    button.click(compare, [picker, baseline, candidate], report)


def create_blocks(app: App, *, title: str | None = None) -> Any:
    """A complete Gradio interface: live streams, recorded sessions, and comparison."""
    gr = _gradio()
    if not app.streams:
        raise ConfigurationError("The application has no streams.", hint="Register one first.")
    # Gradio reports usage by default. StreamLens collects none and turns that off here.
    with gr.Blocks(title=title or app.name, analytics_enabled=False) as blocks:
        gr.Markdown(f"# {title or app.name}")
        with gr.Tab("Live"):
            for name, definition in app.streams.items():
                if definition.payload_kind == "tensor":
                    continue
                with gr.Tab(name):
                    if definition.description:
                        gr.Markdown(definition.description)
                    live_panel(app, name)
        with gr.Tab("Sessions"):
            session_viewer(app)
        if len(app.streams) > 1:
            with gr.Tab("Compare"):
                comparison_panel(app)
    return blocks


def mount(app: App, fastapi_app: Any, path: str = "/streamlens", **options: Any) -> Any:
    """Serve ``create_blocks(app)`` from an existing FastAPI application."""
    return _gradio().mount_gradio_app(fastapi_app, create_blocks(app), path=path, **options)


def _load(app: App, session_id: str) -> Any:
    from streamlens.recording import load_session

    return load_session(session_id, store=app.store)


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return f"array {value.shape} {value.dtype}"
    if isinstance(value, AudioChunk):
        return f"{value.duration:.2f} s of audio at {value.sample_rate} Hz"
    return value


def _short(value: Any) -> str:
    plain = _plain(value)
    if isinstance(plain, list) and plain and isinstance(plain[0], dict) and "label" in plain[0]:
        score = plain[0].get("score")
        return plain[0]["label"] + (f" {score:.2f}" if isinstance(score, float) else "")
    text = "" if plain is None else str(plain)
    return text if len(text) <= 80 else f"{text[:79]}…"
