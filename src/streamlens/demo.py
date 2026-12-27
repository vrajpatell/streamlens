"""Processors and an application that work offline, without a camera, model, or GPU.

The classifier is small but real: it segments the bright shape and measures how much of its
bounding box is filled (square 1.0, circle 0.785, triangle 0.5). The *candidate* contains the
kind of preprocessing bug StreamLens is built to find: a fixed threshold tuned on bright scenes.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from streamlens.core.app import App
from streamlens.core.context import Context
from streamlens.core.types import AudioChunk
from streamlens.inputs.synthetic import SyntheticFrames

#: Share of the bounding box covered by each ideal shape.
FILL_RATIOS = {"square": 1.0, "circle": math.pi / 4, "triangle": 0.5}

#: Scene used by the regression demo: the light dims at this frame.
REGRESSION_FRAME = 120


def _classify(mask: NDArray[np.bool_]) -> list[dict[str, Any]]:
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size < 4 or columns.size < 4:
        return [{"label": "nothing", "score": 1.0}]
    top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
    fill = float(mask[top:bottom, left:right].mean())
    logits = {name: -((fill - ideal) ** 2) / 0.008 for name, ideal in FILL_RATIOS.items()}
    peak = max(logits.values())
    weights = {name: math.exp(value - peak) for name, value in logits.items()}
    total = sum(weights.values())
    box = {"xmin": int(left), "ymin": int(top), "xmax": int(right), "ymax": int(bottom)}
    ranked = sorted(weights.items(), key=lambda kv: -kv[1])
    return [{"label": name, "score": weight / total, "box": box} for name, weight in ranked]


def classify_shapes(frame: NDArray[np.uint8]) -> list[dict[str, Any]]:
    """Baseline: adaptive threshold, robust to brightness changes."""
    gray = frame.max(axis=2) if frame.ndim == 3 else frame
    low, high = int(gray.min()), int(gray.max())
    if high - low < 24:
        return [{"label": "nothing", "score": 1.0}]
    return _classify(gray > low + (high - low) * 0.5)


def classify_shapes_fixed(frame: NDArray[np.uint8]) -> list[dict[str, Any]]:
    """Candidate with a fixed threshold; loses the shape when the scene gets darker."""
    gray = frame.max(axis=2) if frame.ndim == 3 else frame
    return _classify(gray > 150)


def detect_edges(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Gradient magnitude as an image."""
    gray = frame.astype(np.float32).mean(axis=2) if frame.ndim == 3 else frame.astype(np.float32)
    gy, gx = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    edges: NDArray[np.uint8] = np.clip(magnitude * 4, 0, 255).astype(np.uint8)
    return edges


def measure_audio(chunk: AudioChunk) -> dict[str, float]:
    """Loudness and dominant frequency of an audio chunk."""
    samples = chunk.samples if chunk.samples.ndim == 1 else chunk.samples.mean(axis=1)
    if len(samples) < 2:
        return {"rms_db": -120.0, "peak_hz": 0.0}
    rms = float(np.sqrt(np.mean(samples**2)))
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    spectrum[0] = 0.0
    return {
        "rms_db": round(20 * math.log10(max(rms, 1e-6)), 2),
        "peak_hz": round(float(np.argmax(spectrum)) * chunk.sample_rate / len(samples), 1),
    }


async def stream_words(prompt: str, ctx: Context) -> AsyncIterator[str]:
    """Stream a rule-based answer word by word. Not a language model."""
    words = prompt.split()
    answer = (
        f"You sent {len(words)} words and {len(prompt)} characters. "
        "This offline processor streams tokens to demonstrate time to first token, "
        "token throughput, and cancellation."
    )
    for word in answer.split(" "):
        if ctx.cancelled:
            return
        await asyncio.sleep(0.02)
        yield word + " "


def draw_boxes(frame: Any, predictions: Any) -> Any:
    """Outline the predicted box on the input frame."""
    canvas = np.array(frame, dtype=np.uint8, copy=True)
    if canvas.ndim != 3:
        return canvas
    height, width = canvas.shape[:2]
    for prediction in (predictions or [])[:1]:
        box = prediction.get("box")
        if not isinstance(box, dict):
            continue
        x0, y0 = max(0, box["xmin"] - 2), max(0, box["ymin"] - 2)
        x1, y1 = min(width, box["xmax"] + 2), min(height, box["ymax"] + 2)
        for region in (
            canvas[y0 : y0 + 2, x0:x1],
            canvas[y1 - 2 : y1, x0:x1],
            canvas[y0:y1, x0 : x0 + 2],
            canvas[y0:y1, x1 - 2 : x1],
        ):
            region[:] = (245, 180, 40)
    return canvas


def regression_scene(frames: int = 300, seed: int = 7) -> SyntheticFrames:
    """Fixed input whose lighting drops at :data:`REGRESSION_FRAME`."""
    return SyntheticFrames(frames, seed=seed, dim_from=REGRESSION_FRAME)


def create_demo_app(**options: Any) -> App:
    """The application behind ``streamlens demo``."""
    app = App("StreamLens demo", **options)
    app.stream(
        classify_shapes,
        name="shapes-baseline",
        input="webcam",
        output="predictions",
        render=draw_boxes,
        revision="v1",
    )
    app.stream(
        classify_shapes_fixed,
        name="shapes-candidate",
        input="webcam",
        output="predictions",
        render=draw_boxes,
        revision="v2",
    )
    app.stream(detect_edges, name="edges", input="webcam", output="image")
    app.stream(measure_audio, name="audio-meter", input="microphone", output="json")
    app.stream(stream_words, name="word-stream", input="text", output="text", backpressure="block")
    return app


def seed_demo_sessions(app: App) -> list[str]:
    """Record the regression scene once so every dashboard page has real data to show."""
    from streamlens.recording import record

    _, existing = app.store.list_records(query="demo-regression", limit=1)
    if existing:
        return []
    with record("demo-regression", store=app.store, tags=["demo"], seed=7) as session:
        baseline = session.run(app.get("shapes-baseline"), source=regression_scene())
    baseline.annotate("The scene gets darker here", seq=REGRESSION_FRAME)
    replayed = baseline.replay(
        app.get("shapes-candidate"), name="demo-regression / shapes-candidate"
    )
    return [baseline.id, replayed.session.id if replayed.session else ""]
