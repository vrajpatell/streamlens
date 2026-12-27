"""Hugging Face Datasets as inputs, and recorded sessions as datasets."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from streamlens.core.types import PAYLOAD_OF_INPUT, AudioChunk, InputItem
from streamlens.errors import ConfigurationError, PayloadError
from streamlens.utils import require

if TYPE_CHECKING:
    from streamlens.recording import Session

_KINDS = {"Image": "image", "Audio": "audio"}


class DatasetSource:
    """Examples of a dataset as stream inputs with labels.

    ``dataset`` is a loaded ``Dataset`` / ``IterableDataset`` or a Hub name, which is opened with
    ``streaming=True`` so that only the examples you read are downloaded.

    With ``sample=N`` a fixed subset is chosen by ``seed``: uniformly for in-memory datasets, and
    through a shuffle buffer of ``buffer_size`` for streaming ones. The same dataset revision,
    seed, and buffer size always give the same examples in the same order.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        input: str | None = None,
        label: str | None = None,
        sample: int | None = None,
        seed: int = 0,
        limit: int | None = None,
        buffer_size: int = 1000,
        split: str = "test",
        revision: str | None = None,
        **load_options: Any,
    ) -> None:
        self._datasets = require("datasets", extra="huggingface", feature="Hugging Face datasets")
        name = dataset if isinstance(dataset, str) else None
        if name is not None:
            if load_options.pop("trust_remote_code", False):
                raise ConfigurationError("Datasets that run remote code are not supported.")
            dataset = self._datasets.load_dataset(
                name, split=split, revision=revision, streaming=True, **load_options
            )
        elif load_options:
            raise ConfigurationError(f"Unknown options: {', '.join(sorted(load_options))}.")
        if hasattr(dataset, "keys"):
            raise ConfigurationError(
                "Pass one split, not a whole DatasetDict.",
                hint=f"For example dataset[{next(iter(dataset.keys()))!r}].",
            )
        features = dict(dataset.features or {})
        self.input = input or self._default_input(features, dataset)
        if features and self.input not in features:
            raise ConfigurationError(
                f"The dataset has no column '{self.input}'.",
                hint=f"Columns: {', '.join(features)}.",
            )
        if label is None and "label" in features and self.input != "label":
            label = "label"
        elif label is not None and features and label not in features:
            raise ConfigurationError(f"The dataset has no column '{label}'.")
        self.label = label
        names = getattr(features.get(label or ""), "names", None)
        self.label_names: list[str] | None = list(names) if names else None
        feature = features.get(self.input)
        self.kind = _KINDS.get(type(feature).__name__, "json")
        if getattr(feature, "dtype", None) == "string":
            self.kind = "text"
        if self.kind == "audio":  # decode here; avoids a dependency on torchcodec
            dataset = dataset.cast_column(self.input, self._datasets.Audio(decode=False))
        self.dataset = self._select(dataset, sample, seed, limit, buffer_size)
        label_text = name or getattr(dataset.info, "dataset_name", None) or "in-memory"
        self.description = f"dataset:{label_text}"
        if sample is not None:
            self.description += f" (sample={sample}, seed={seed})"

    @staticmethod
    def _default_input(features: dict[str, Any], dataset: Any) -> str:
        for name, feature in features.items():
            if type(feature).__name__ in _KINDS:
                return name
        for name in ("text", "sentence", "input"):
            if name in features:
                return name
        raise ConfigurationError(
            "Which column holds the inputs?",
            hint=f'Pass input="...". Columns: {", ".join(features) or "unknown"}.',
        )

    def _select(
        self, dataset: Any, sample: int | None, seed: int, limit: int | None, buffer_size: int
    ) -> Any:
        if isinstance(dataset, self._datasets.IterableDataset):
            if sample is not None:
                dataset = dataset.shuffle(seed=seed, buffer_size=buffer_size).take(sample)
            return dataset if limit is None else dataset.take(limit)
        if sample is not None:
            count = min(sample, len(dataset))
            chosen = np.random.default_rng(seed).choice(len(dataset), count, replace=False)
            dataset = dataset.select(sorted(int(i) for i in chosen))
        return dataset if limit is None else dataset.select(range(min(limit, len(dataset))))

    def items(self) -> Iterator[InputItem]:
        for row in self.dataset:
            label = row[self.label] if self.label else None
            if self.label_names is not None and isinstance(label, int):
                # -1 marks "no label" in Hugging Face datasets.
                label = self.label_names[label] if label >= 0 else None
            yield InputItem(self._value(row[self.input]), label=label)

    def _value(self, value: Any) -> Any:
        if self.kind == "image":
            return np.asarray(value.convert("RGB"))
        if self.kind == "audio":
            return _decode_audio(value)
        return value


def _decode_audio(value: dict[str, Any]) -> AudioChunk:
    from streamlens.inputs.files import AudioFile

    data, path = value.get("bytes"), value.get("path")
    if data is None and not path:
        raise PayloadError("The audio example has neither data nor a path.")
    source = AudioFile(data if data is not None else str(path), chunk_seconds=60)
    chunks: list[AudioChunk] = [item.value for item in source.items()]
    if not chunks:
        raise PayloadError("The audio example is empty.")
    return AudioChunk(np.concatenate([c.samples for c in chunks]), chunks[0].sample_rate)


def to_dataset(session: Session, *, include_inputs: bool = True) -> Any:
    """Convert a recorded session into a ``datasets.Dataset``, one row per frame.

    Raw inputs are present only if they were recorded. Nothing is uploaded; review the data
    before calling ``push_to_hub`` on the result.
    """
    datasets = require("datasets", extra="huggingface", feature="Dataset export")
    kind = PAYLOAD_OF_INPUT[session.record.input_kind]
    with_inputs = include_inputs and session.record.inputs_recorded
    # Encoding through datasets.Audio needs torchcodec, so WAV bytes are stored directly.
    wav = {"bytes": datasets.Value("binary"), "path": datasets.Value("string")}
    column = {"image": datasets.Image(), "audio": wav}.get(kind, datasets.Value("string"))
    features = {
        "seq": datasets.Value("int64"),
        "timestamp": datasets.Value("float64"),
        "status": datasets.Value("string"),
        "output": datasets.Value("string"),
        "label": datasets.Value("string"),
        "processing_ms": datasets.Value("float64"),
        "error": datasets.Value("string"),
    }
    if with_inputs:
        features["input"] = column

    def rows() -> Iterator[dict[str, Any]]:
        for frame in session.frames():
            record = frame.record
            row = {
                "seq": frame.seq,
                "timestamp": record.timestamp,
                "status": frame.status,
                "output": _as_text(frame.output),
                "label": _as_text(frame.label),
                "processing_ms": frame.timing.processing_ms if frame.timing else None,
                "error": frame.error.message if frame.error else None,
            }
            if with_inputs:
                row["input"] = _encode(kind, frame.input)
            yield row

    # Built from a list: from_generator would write a second copy into the datasets cache.
    dataset = datasets.Dataset.from_list(list(rows()), features=datasets.Features(features))
    if with_inputs and kind == "audio":
        dataset = dataset.cast_column("input", datasets.Audio(decode=False))
    dataset.info.description = f"Recorded with StreamLens from stream '{session.record.stream}'."
    return dataset


def _as_text(value: Any) -> str | None:
    from streamlens.outputs.normalize import to_jsonable

    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (np.ndarray, AudioChunk)):
        return None  # media outputs stay in the session
    return json.dumps(to_jsonable(value), sort_keys=True)


def _encode(kind: str, value: Any) -> Any:
    from streamlens.outputs import codec

    if value is None:
        return None
    if kind == "image":
        return {"bytes": codec.encode_png(value), "path": None}
    if kind == "audio":
        return {"bytes": codec.encode_wav(value), "path": None}
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    return _as_text(value)
