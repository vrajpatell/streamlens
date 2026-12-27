"""In-memory values that flow through a stream, and conversions between them."""

from __future__ import annotations

import enum
import math
import typing
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from streamlens.errors import PayloadError
from streamlens.utils import require

InputKind = Literal["webcam", "image", "video", "microphone", "audio", "text", "json", "tensor"]
OutputKind = Literal["image", "predictions", "audio", "text", "json", "tensor"]
PayloadKind = Literal["image", "audio", "text", "json", "tensor", "predictions"]

#: Inputs captured from a person's devices. Never persisted without explicit consent.
LIVE_KINDS: frozenset[str] = frozenset({"webcam", "microphone"})

#: The payload family that each declared input kind delivers to the processor.
PAYLOAD_OF_INPUT: dict[str, PayloadKind] = {
    "webcam": "image",
    "image": "image",
    "video": "image",
    "microphone": "audio",
    "audio": "audio",
    "text": "text",
    "json": "json",
    "tensor": "tensor",
}


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """Mono or multi-channel samples as ``float32`` in ``[-1, 1]``, shape ``(n,)`` or ``(n, c)``."""

    samples: NDArray[np.float32]
    sample_rate: int

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return len(self.samples) / self.sample_rate

    def mono(self) -> AudioChunk:
        """Average all channels into one."""
        if self.samples.ndim == 1:
            return self
        return AudioChunk(self.samples.mean(axis=1, dtype=np.float32), self.sample_rate)

    def resample(self, sample_rate: int) -> AudioChunk:
        """Change the sampling rate with a windowed-sinc filter.

        The ends are treated as silence, so resample a whole segment rather than small pieces.
        """
        if sample_rate <= 0:
            raise PayloadError("The sampling rate must be positive.")
        if sample_rate == self.sample_rate or len(self.samples) == 0:
            return AudioChunk(self.samples, sample_rate)
        samples = self.samples if self.samples.ndim == 2 else self.samples[:, None]
        ratio = sample_rate / self.sample_rate
        cutoff = min(1.0, ratio) * 0.95  # leaves room for the filter's transition band
        half = math.ceil(24 / cutoff)
        padded = np.pad(samples, ((half, half), (0, 0)))
        offsets = np.arange(-half + 1, half + 1)
        result = np.empty((round(len(samples) * ratio), samples.shape[1]), np.float32)
        for start in range(0, len(result), 8192):  # bounds memory for long recordings
            position = np.arange(start, min(start + 8192, len(result))) / ratio
            base = np.floor(position).astype(np.int64)
            distance = offsets[None, :] - (position - base)[:, None]
            window = np.cos(np.pi * distance / (2 * half)) ** 2
            kernel = (cutoff * np.sinc(cutoff * distance) * window).astype(np.float32)
            gathered = padded[base[:, None] + offsets[None, :] + half]
            result[start : start + len(base)] = np.einsum("nk,nkc->nc", kernel, gathered)
        return AudioChunk(result if self.samples.ndim == 2 else result[:, 0], sample_rate)


@dataclass(frozen=True, slots=True)
class InputItem:
    """One unit produced by an input source."""

    value: Any
    #: Seconds since the start of the source, used for original-timing replay.
    timestamp: float | None = None
    #: Optional ground truth, used only for evaluation.
    label: Any = None
    #: Original bytes and media type when the value was decoded from an encoded form.
    encoded: tuple[str, bytes] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class Conversion(enum.Enum):
    NONE = "none"
    PIL = "pil"
    SAMPLES = "samples"


def conversion_for(annotation: Any, kind: str) -> Conversion:
    """Choose an input conversion from the processor's parameter annotation.

    ``frame: PIL.Image.Image`` receives a PIL image; ``chunk: np.ndarray`` on an audio stream
    receives bare samples. Everything else receives the native value.
    """
    if annotation is None:
        return Conversion.NONE
    name = annotation if isinstance(annotation, str) else getattr(annotation, "__qualname__", "")
    module = "" if isinstance(annotation, str) else getattr(annotation, "__module__", "")
    if (
        kind == "image"
        and name.split(".")[-1] == "Image"
        and ("PIL" in module or isinstance(annotation, str))
    ):
        return Conversion.PIL
    origin = typing.get_origin(annotation)
    if kind == "audio" and (
        annotation is np.ndarray
        or origin is np.ndarray
        or (
            isinstance(annotation, str)
            and annotation.split("[")[0].endswith(("ndarray", "NDArray"))
        )
    ):
        return Conversion.SAMPLES
    return Conversion.NONE


def convert_input(value: Any, conversion: Conversion) -> Any:
    if conversion is Conversion.PIL and isinstance(value, np.ndarray):
        image = require("PIL.Image", extra="ui", feature="PIL image inputs", package="Pillow")
        return image.fromarray(value)
    if conversion is Conversion.SAMPLES and isinstance(value, AudioChunk):
        return value.samples
    return value


def as_image(value: Any) -> NDArray[np.uint8]:
    """Normalize an image-like value to ``uint8`` RGB (or grayscale) with shape HxWx3 or HxW."""
    if not isinstance(value, np.ndarray):
        if hasattr(value, "convert") and hasattr(value, "size"):  # PIL image
            value = np.asarray(value.convert("RGB"))
        elif hasattr(value, "detach"):  # torch tensor
            value = value.detach().cpu().numpy()
        else:
            raise PayloadError(
                f"Expected an image but got {type(value).__name__}.",
                hint="Return a NumPy array (H, W, 3) or a PIL image, or change the stream's "
                'output kind, e.g. output="predictions" or output="json".',
            )
    array = cast("NDArray[Any]", value)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[2] not in (3, 4)):
        raise PayloadError(
            f"Array of shape {array.shape} is not an image.",
            hint="Images use shape (height, width), (height, width, 3), or (height, width, 4).",
        )
    if array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    if array.dtype == np.uint8:
        return cast("NDArray[np.uint8]", array)
    if array.dtype == np.bool_:
        return np.where(array, 255, 0).astype(np.uint8)
    if np.issubdtype(array.dtype, np.floating):
        # Floats follow the usual ML convention of 0..1.
        scaled = np.nan_to_num(array) * 255.0
        array = np.rint(scaled)
    clipped: NDArray[np.uint8] = np.clip(array, 0, 255).astype(np.uint8)
    return clipped


def as_audio(value: Any, default_rate: int | None = None) -> AudioChunk:
    """Accept ``AudioChunk``, ``(sample_rate, samples)``, or bare samples."""
    if isinstance(value, AudioChunk):
        return value
    rate = default_rate
    if isinstance(value, tuple) and len(value) == 2:
        rate, value = int(value[0]), value[1]
    if not isinstance(value, np.ndarray):
        raise PayloadError(
            f"Expected audio but got {type(value).__name__}.",
            hint="Return a streamlens.AudioChunk, a (sample_rate, samples) tuple, or an array.",
        )
    if rate is None:
        raise PayloadError(
            "The sample rate of the audio output is unknown.",
            hint="Return streamlens.AudioChunk(samples, sample_rate).",
        )
    if np.issubdtype(value.dtype, np.integer):
        value = value.astype(np.float32) / float(np.iinfo(value.dtype).max)
    return AudioChunk(value.astype(np.float32, copy=False), rate)
