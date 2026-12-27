"""Turn whatever a processor returned into the canonical value of its output kind."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel

from streamlens.core.types import as_audio, as_image
from streamlens.errors import PayloadError


def to_jsonable(value: Any, *, _depth: int = 0) -> Any:
    """Convert to plain JSON types. Unknown objects raise instead of being stringified."""
    if _depth > 32:
        raise PayloadError("Output is nested deeper than 32 levels or refers to itself.")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return to_jsonable(value.item(), _depth=_depth + 1)
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v, _depth=_depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v, _depth=_depth + 1) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist(), _depth=_depth + 1)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(dataclasses.asdict(value), _depth=_depth + 1)
    if hasattr(value, "detach") and hasattr(value, "cpu"):  # torch tensor
        return to_jsonable(value.detach().cpu().tolist(), _depth=_depth + 1)
    raise PayloadError(
        f"Cannot convert {type(value).__name__} to JSON.",
        hint="Return dictionaries, lists, numbers, strings, arrays, dataclasses, or Pydantic "
        "models.",
    )


def normalize_predictions(value: Any) -> list[dict[str, Any]]:
    """Accept common prediction shapes and return ``[{"label", "score", "box"?, ...}]``.

    Supported: Hugging Face pipeline output, a single dict, a ``{label: score}`` mapping, a bare
    label, and ``(label, score)`` pairs.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [{"label": value, "score": None}]
    if isinstance(value, Mapping):
        if "label" in value:
            value = [value]
        elif value and all(isinstance(v, (int, float, np.number)) for v in value.values()):
            ranked = sorted(value.items(), key=lambda kv: -float(kv[1]))
            return [{"label": str(k), "score": float(v)} for k, v in ranked]
        else:
            raise _bad_predictions(value)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise _bad_predictions(value)
    result: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, str):
            result.append({"label": item, "score": None})
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            result.append({"label": item[0], "score": float(item[1])})
        elif isinstance(item, Mapping) and "label" in item:
            entry = to_jsonable(item)
            entry["label"] = str(entry["label"])
            entry.setdefault("score", None)
            result.append(entry)
        else:
            raise _bad_predictions(item)
    return result


def _bad_predictions(value: Any) -> PayloadError:
    return PayloadError(
        f"{type(value).__name__} value is not a prediction.",
        hint='Return [{"label": "cat", "score": 0.9}], {"cat": 0.9, "dog": 0.1}, or use '
        'output="json" for free-form results.',
    )


def normalize_output(kind: str, value: Any, *, sample_rate: int | None = None) -> Any:
    if value is None:
        return None  # an explicit "no output for this item", e.g. from a filter
    if kind == "image":
        return as_image(value)
    if kind == "predictions":
        return normalize_predictions(value)
    if kind == "audio":
        return as_audio(value, sample_rate)
    if kind == "text":
        if isinstance(value, Mapping) and isinstance(value.get("text"), str):
            return value["text"]  # speech recognition pipelines
        if not isinstance(value, str):
            raise PayloadError(
                f"Expected text but got {type(value).__name__}.",
                hint='Return or yield str values, or use output="json".',
            )
        return value
    if kind == "tensor":
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        array = np.asarray(value)
        if array.dtype == object:
            raise PayloadError("Tensor outputs must be numeric arrays of a regular shape.")
        return array
    return to_jsonable(value)


def merge_chunks(kind: str, chunks: list[Any]) -> Any:
    """The final value of a streamed result: joined text or audio, otherwise the last chunk."""
    present = [chunk for chunk in chunks if chunk is not None]
    if not present:
        return None
    if kind == "text":
        return "".join(present)
    if kind == "audio" and len({chunk.sample_rate for chunk in present}) == 1:
        return as_audio(
            (present[0].sample_rate, np.concatenate([chunk.samples for chunk in present]))
        )
    return present[-1]
