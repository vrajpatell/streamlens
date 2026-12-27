"""Local media files, decoded lazily."""

from __future__ import annotations

import io
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from streamlens.core.types import AudioChunk, InputItem
from streamlens.errors import ConfigurationError, PayloadError
from streamlens.utils import require


class VideoFile:
    """Frames of a video file as ``uint8`` RGB arrays. Requires the ``video`` extra."""

    kind = "video"

    def __init__(self, path: str | Path, *, max_frames: int | None = None) -> None:
        self.path = Path(path)
        self.max_frames = max_frames
        self.description = f"file:{self.path.name}"

    def items(self) -> Iterator[InputItem]:
        av = require("av", extra="video", feature="Reading video files")
        try:
            container = av.open(str(self.path))
        except (OSError, ValueError) as exc:
            raise PayloadError(f"Cannot open {self.path.name} as video: {exc}") from exc
        with container:
            if not container.streams.video:
                raise PayloadError(f"{self.path.name} has no video track.")
            for index, frame in enumerate(container.decode(video=0)):
                if self.max_frames is not None and index >= self.max_frames:
                    return
                yield InputItem(frame.to_ndarray(format="rgb24"), timestamp=frame.time)


class AudioFile:
    """An audio file split into chunks. WAV works without extras; other formats need ``audio``.

    ``silence`` seconds are added at the end, for processors such as ``SpeechRecognizer`` that
    finish a sentence only when they hear a pause.
    """

    kind = "audio"

    def __init__(
        self, path: str | Path | bytes, *, chunk_seconds: float = 0.5, silence: float = 0.0
    ) -> None:
        if chunk_seconds <= 0:
            raise ConfigurationError("chunk_seconds must be positive.")
        if silence < 0:
            raise ConfigurationError("silence must not be negative.")
        self.silence = silence
        self._data = path if isinstance(path, bytes) else None
        self.path = Path("<bytes>") if isinstance(path, bytes) else Path(path)
        self.chunk_seconds = chunk_seconds
        self.description = f"file:{self.path.name}"

    def _open(self) -> Any:
        return str(self.path) if self._data is None else io.BytesIO(self._data)

    def items(self) -> Iterator[InputItem]:
        is_wav = self._data[:4] == b"RIFF" if self._data else self.path.suffix.lower() == ".wav"
        reader = self._wav if is_wav else self._decoded
        position, chunk = 0.0, None
        for chunk in reader():
            yield InputItem(chunk, timestamp=position)
            position += chunk.duration
        if chunk is not None and self.silence:
            shape = (round(self.silence * chunk.sample_rate), *chunk.samples.shape[1:])
            quiet = AudioChunk(np.zeros(shape, np.float32), chunk.sample_rate)
            yield InputItem(quiet, timestamp=position)

    def _wav(self) -> Iterator[AudioChunk]:
        try:
            handle = wave.open(self._open(), "rb")  # noqa: SIM115 - closed below
        except (wave.Error, EOFError):
            yield from self._decoded()  # float or compressed WAV: let FFmpeg try
            return
        with handle:
            rate, width, channels = (
                handle.getframerate(),
                handle.getsampwidth(),
                handle.getnchannels(),
            )
            size = max(1, int(rate * self.chunk_seconds))
            while data := handle.readframes(size):
                samples = _pcm_to_float(data, width)
                yield AudioChunk(samples.reshape(-1, channels) if channels > 1 else samples, rate)

    def _decoded(self) -> Iterator[AudioChunk]:
        av = require("av", extra="audio", feature=f"Reading {self.path.suffix} files")
        try:
            container = av.open(self._open())
        except (OSError, ValueError) as exc:
            raise PayloadError(f"Cannot open {self.path.name} as audio: {exc}") from exc
        with container:
            if not container.streams.audio:
                raise PayloadError(f"{self.path.name} has no audio track.")
            rate = container.streams.audio[0].codec_context.sample_rate
            size = max(1, int(rate * self.chunk_seconds))
            resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
            pending = np.zeros(0, np.float32)
            for frame in container.decode(audio=0):
                for converted in resampler.resample(frame):
                    pending = np.concatenate([pending, converted.to_ndarray().reshape(-1)])
                while len(pending) >= size:
                    yield AudioChunk(pending[:size].copy(), rate)
                    pending = pending[size:]
            if len(pending):
                yield AudioChunk(pending, rate)


def _pcm_to_float(data: bytes, width: int) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    if width == 1:
        return (np.frombuffer(data, np.uint8).astype(np.float32) - 128.0) / 128.0
    if width == 2:
        return np.frombuffer(data, "<i2").astype(np.float32) / 32768.0
    if width == 3:
        raw = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.int32)
        value = raw[:, 0] | raw[:, 1] << 8 | raw[:, 2] << 16
        return ((value ^ 0x800000) - 0x800000).astype(np.float32) / 8388608.0
    return np.frombuffer(data, "<i4").astype(np.float32) / 2147483648.0
