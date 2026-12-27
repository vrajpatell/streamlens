"""Payload encoding for storage and transport.

Storage is lossless and depends only on NumPy and zlib. Transport may use JPEG when Pillow is
available. Pickle is never used in either direction.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from streamlens.core.types import AudioChunk, as_image
from streamlens.errors import PayloadError, PayloadTooLargeError
from streamlens.outputs.normalize import to_jsonable as to_jsonable
from streamlens.utils import require

NPY = "application/x-npy+zlib"
JSON = "application/json"
TEXT = "text/plain"
IMAGE_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}

#: Upper bound for a single decompressed array, protecting against decompression bombs.
MAX_ARRAY_BYTES = 512 * 1024 * 1024


def encode_array(array: NDArray[Any]) -> bytes:
    if array.dtype.hasobject:
        raise PayloadError("Object arrays cannot be stored.")
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, array, allow_pickle=False)
    return zlib.compress(buffer.getbuffer(), 1)


def decode_array(data: bytes, *, max_bytes: int = MAX_ARRAY_BYTES) -> NDArray[Any]:
    inflater = zlib.decompressobj()
    try:
        raw = inflater.decompress(data, max_bytes + 1)
    except zlib.error as exc:
        raise PayloadError(f"Array payload is corrupt: {exc}") from exc
    if len(raw) > max_bytes:
        raise PayloadTooLargeError(f"Array payload exceeds {max_bytes} bytes when decompressed.")
    try:
        array: NDArray[Any] = np.lib.format.read_array(io.BytesIO(raw), allow_pickle=False)
    except (ValueError, EOFError, SyntaxError) as exc:
        raise PayloadError(f"Array payload is corrupt: {exc}") from exc
    return array


def encode_for_storage(kind: str, value: Any) -> tuple[str, bytes, dict[str, Any]]:
    """Return ``(media_type, data, meta)`` for a canonical value."""
    if kind in ("image", "tensor") and isinstance(value, np.ndarray):
        return NPY, encode_array(value), {"shape": list(value.shape), "dtype": str(value.dtype)}
    if kind == "audio" and isinstance(value, AudioChunk):
        meta = {
            "shape": list(value.samples.shape),
            "dtype": str(value.samples.dtype),
            "sample_rate": value.sample_rate,
        }
        return NPY, encode_array(value.samples), meta
    if kind == "text" and isinstance(value, str):
        return TEXT, value.encode(), {}
    return JSON, json.dumps(to_jsonable(value), ensure_ascii=False).encode(), {}


def decode_from_storage(kind: str, media_type: str, data: bytes, meta: dict[str, Any]) -> Any:
    if media_type == NPY:
        array = decode_array(data)
        return AudioChunk(array, int(meta["sample_rate"])) if kind == "audio" else array
    if media_type in IMAGE_TYPES:
        return decode_image(data, media_type)
    if media_type == TEXT:
        return data.decode()
    if media_type == JSON:
        return json.loads(data)
    raise PayloadError(f"Unsupported stored media type '{media_type}'.")


def digest(value: Any) -> str:
    """Hash of a decoded value, independent of how it was encoded."""
    hasher = hashlib.sha256()
    if isinstance(value, AudioChunk):
        hasher.update(str(value.sample_rate).encode())
        value = value.samples
    if isinstance(value, np.ndarray):
        hasher.update(f"{value.dtype.str}{value.shape}".encode())
        hasher.update(np.ascontiguousarray(value).data)
    elif isinstance(value, str):
        hasher.update(value.encode())
    else:
        hasher.update(json.dumps(to_jsonable(value), sort_keys=True).encode())
    return hasher.hexdigest()[:32]


# -- images ------------------------------------------------------------------------------


def decode_image(
    data: bytes, media_type: str = "image/jpeg", *, max_pixels: int = 64_000_000
) -> NDArray[np.uint8]:
    """Decode JPEG, PNG, or WebP to RGB, checking dimensions before decompressing."""
    image_module = require("PIL.Image", extra="ui", feature="Image decoding", package="Pillow")
    if media_type not in IMAGE_TYPES:
        raise PayloadError(
            f"Unsupported image type '{media_type}'.",
            hint=f"Send one of: {', '.join(IMAGE_TYPES)}.",
        )
    try:
        with image_module.open(io.BytesIO(data), formats=[IMAGE_TYPES[media_type]]) as image:
            if image.width * image.height > max_pixels:
                raise PayloadTooLargeError(
                    f"Image of {image.width}x{image.height} exceeds {max_pixels} pixels."
                )
            return np.asarray(image.convert("RGB"))
    except PayloadError:
        raise
    except Exception as exc:  # Pillow raises many types for malformed files
        raise PayloadError(f"Image payload is corrupt: {exc}") from exc


def encode_image(value: Any, *, quality: int = 85) -> tuple[str, bytes]:
    """Encode for display: JPEG with Pillow, otherwise a dependency-free PNG."""
    array = as_image(value)
    try:
        from PIL import Image
    except ImportError:
        return "image/png", encode_png(array)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "JPEG", quality=quality)
    return "image/jpeg", buffer.getvalue()


def encode_png(array: NDArray[np.uint8]) -> bytes:
    """Minimal PNG writer for grayscale and RGB images."""
    height, width = array.shape[:2]
    color_type = 0 if array.ndim == 2 else 2
    rows = array.reshape(height, -1)
    raw = np.hstack([np.zeros((height, 1), np.uint8), rows]).tobytes()

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 1))
        + chunk(b"IEND", b"")
    )


# -- audio -------------------------------------------------------------------------------


def encode_pcm16(chunk: AudioChunk) -> bytes:
    clipped = np.clip(np.nan_to_num(chunk.samples), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def decode_pcm16(data: bytes, sample_rate: int, channels: int = 1) -> AudioChunk:
    if len(data) % (2 * channels):
        raise PayloadError("PCM payload length is not a whole number of frames.")
    samples = np.frombuffer(data, "<i2").astype(np.float32) / 32768.0
    return AudioChunk(samples.reshape(-1, channels) if channels > 1 else samples, sample_rate)


def encode_wav(chunk: AudioChunk) -> bytes:
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1 if chunk.samples.ndim == 1 else chunk.samples.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(chunk.sample_rate)
        handle.writeframes(encode_pcm16(chunk))
    return buffer.getvalue()
