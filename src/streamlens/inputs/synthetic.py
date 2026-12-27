"""Deterministic synthetic inputs: no camera, microphone, network, or model required."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from streamlens.core.types import AudioChunk, InputItem
from streamlens.errors import ConfigurationError

SHAPES = ("circle", "square", "triangle")


class SyntheticFrames:
    """A bright shape moving over a noisy dark background.

    Every pixel is a pure function of ``(seed, index)``, so frames can be regenerated in any
    order. Each frame carries its true shape as the label. ``dim_from`` lowers the scene
    brightness from that frame on, which is useful to provoke preprocessing regressions.
    """

    kind = "video"

    def __init__(
        self,
        frames: int = 300,
        *,
        width: int = 160,
        height: int = 120,
        fps: float = 30.0,
        seed: int = 0,
        hold: int = 30,
        noise: int = 12,
        dim_from: int | None = None,
        dim_factor: float = 0.55,
    ) -> None:
        if frames < 1 or width < 32 or height < 32 or fps <= 0 or hold < 1:
            raise ConfigurationError(
                "Synthetic frames need frames >= 1, width and height >= 32, fps > 0, hold >= 1."
            )
        self.frames, self.width, self.height = int(frames), int(width), int(height)
        self.fps, self.seed, self.hold, self.noise = float(fps), int(seed), int(hold), int(noise)
        self.dim_from = dim_from
        self.dim_factor = dim_factor
        self.description = f"synthetic:frames={self.frames},seed={self.seed}"
        rng = np.random.default_rng(self.seed)
        self._phase = rng.uniform(0, 2 * np.pi, 2)
        self._order = rng.permutation(len(SHAPES))
        self._yy, self._xx = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)

    def __len__(self) -> int:
        return self.frames

    def label(self, index: int) -> str:
        return SHAPES[self._order[(index // self.hold) % len(SHAPES)]]

    def frame(self, index: int) -> NDArray[np.uint8]:
        """Render one frame as RGB ``uint8``."""
        rng = np.random.default_rng((self.seed, index))
        canvas = rng.integers(16, 17 + self.noise, (self.height, self.width, 3), dtype=np.int16)
        radius = min(self.width, self.height) * 0.22
        t = index / 60.0
        cx = self.width * (0.5 + 0.25 * np.sin(2 * np.pi * t * 0.7 + self._phase[0]))
        cy = self.height * (0.5 + 0.2 * np.sin(2 * np.pi * t * 0.9 + self._phase[1]))
        dx, dy = self._xx - cx, self._yy - cy
        shape = self.label(index)
        if shape == "circle":
            mask = dx**2 + dy**2 <= radius**2
        elif shape == "square":
            mask = (np.abs(dx) <= radius) & (np.abs(dy) <= radius)
        else:
            mask = (dy <= radius) & (dy >= -radius) & (np.abs(dx) <= (dy + radius) / 2)
        color = np.array(
            {"circle": (240, 180, 60), "square": (90, 200, 230)}.get(shape, (225, 110, 130)),
            np.int16,
        )
        canvas[mask] = color + rng.integers(-6, 7, (int(mask.sum()), 3), dtype=np.int16)
        if self.dim_from is not None and index >= self.dim_from:
            canvas = (canvas * self.dim_factor).astype(np.int16)
        return np.clip(canvas, 0, 255).astype(np.uint8)

    def items(self) -> Iterator[InputItem]:
        for index in range(self.frames):
            yield InputItem(self.frame(index), index / self.fps, label=self.label(index))


class SyntheticAudio:
    """Sine tones that change pitch every second. The label is the frequency in hertz."""

    kind = "audio"
    TONES = (220, 330, 440, 660, 880)

    def __init__(
        self,
        seconds: float = 5.0,
        *,
        sample_rate: int = 16_000,
        chunk_seconds: float = 0.1,
        seed: int = 0,
    ) -> None:
        if seconds <= 0 or sample_rate < 1000 or chunk_seconds <= 0:
            raise ConfigurationError("Synthetic audio needs positive durations and sample rate.")
        self.seconds, self.sample_rate = float(seconds), int(sample_rate)
        self.chunk_seconds, self.seed = float(chunk_seconds), int(seed)
        self.description = f"synthetic:seconds={self.seconds:g},seed={self.seed}"

    def items(self) -> Iterator[InputItem]:
        size = max(1, int(self.sample_rate * self.chunk_seconds))
        order = np.random.default_rng(self.seed).permutation(len(self.TONES))
        for index in range(max(1, round(self.seconds / self.chunk_seconds))):
            start = index * size
            frequency = self.TONES[order[int(start / self.sample_rate) % len(self.TONES)]]
            t = (start + np.arange(size)) / self.sample_rate
            noise = np.random.default_rng((self.seed, index)).normal(0, 0.01, size)
            samples = (0.4 * np.sin(2 * np.pi * frequency * t) + noise).astype(np.float32)
            yield InputItem(
                AudioChunk(samples, self.sample_rate), start / self.sample_rate, label=frequency
            )


class SyntheticText:
    """A fixed list of prompts."""

    kind = "text"
    PROMPTS = (
        "Why did my model become slower?",
        "Which frames produced incorrect predictions?",
        "Is my application dropping frames?",
    )

    def __init__(self, count: int = 3, *, seed: int = 0) -> None:
        self.count, self.seed = int(count), int(seed)
        self.description = f"synthetic:count={self.count}"

    def items(self) -> Iterator[InputItem]:
        for index in range(self.count):
            yield InputItem(self.PROMPTS[(index + self.seed) % len(self.PROMPTS)], float(index))


def synthetic_from_spec(spec: str, kind: str) -> Any:
    """Parse ``"synthetic"`` or ``"synthetic:frames=300,seed=7"`` for the given input kind."""
    factory: Callable[..., Any]
    if kind in ("microphone", "audio"):
        factory = SyntheticAudio
    elif kind == "text":
        factory = SyntheticText
    elif kind in ("webcam", "image", "video"):
        factory = SyntheticFrames
    else:
        raise ConfigurationError(f"There is no synthetic source for '{kind}' streams.")
    options: dict[str, Any] = {}
    _, _, arguments = spec.partition(":")
    for pair in filter(None, arguments.split(",")):
        key, _, raw = pair.partition("=")
        try:
            options[key.strip()] = float(raw) if "." in raw else int(raw)
        except ValueError as exc:
            raise ConfigurationError(
                f"Invalid synthetic option {pair!r}.", hint="Example: synthetic:frames=300,seed=7"
            ) from exc
    try:
        return factory(**options)
    except TypeError as exc:
        raise ConfigurationError(f"Invalid synthetic options: {exc}.") from exc
