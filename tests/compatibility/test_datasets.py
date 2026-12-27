from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.errors import ConfigurationError
from streamlens.inputs import SyntheticFrames
from streamlens.outputs import codec

from .conftest import need, record_run

datasets = need("datasets")
Image = need("PIL.Image")

from streamlens.integrations.datasets import DatasetSource, to_dataset  # noqa: E402


@pytest.fixture
def images() -> Any:
    features = datasets.Features(
        {"image": datasets.Image(), "label": datasets.ClassLabel(names=["dark", "bright"])}
    )
    rows = {
        "image": [Image.fromarray(np.full((8, 8, 3), i, np.uint8)) for i in range(20)],
        "label": [int(i >= 10) for i in range(20)],
    }
    return datasets.Dataset.from_dict(rows, features=features)


def _values(source: DatasetSource) -> list[int]:
    return [int(item.value.reshape(-1)[0]) for item in source.items()]


def test_images_with_named_labels(images: Any) -> None:
    source = DatasetSource(images)
    assert (source.input, source.label, source.kind) == ("image", "label", "image")
    items = list(source.items())
    assert items[0].value.shape == (8, 8, 3)
    assert [items[0].label, items[-1].label] == ["dark", "bright"]


def test_sampling_is_deterministic(images: Any) -> None:
    chosen = _values(DatasetSource(images, sample=6, seed=3))
    assert len(set(chosen)) == 6
    assert chosen == _values(DatasetSource(images, sample=6, seed=3))
    assert chosen != _values(DatasetSource(images, sample=6, seed=4))
    streaming = images.to_iterable_dataset()
    first = _values(DatasetSource(streaming, sample=6, seed=3, buffer_size=10))
    assert first == _values(DatasetSource(streaming, sample=6, seed=3, buffer_size=10))
    assert len(first) == 6
    assert _values(DatasetSource(streaming, limit=3)) == [0, 1, 2]
    assert _values(DatasetSource(images, limit=3)) == [0, 1, 2]


def test_accuracy_from_a_dataset(images: Any) -> None:
    def threshold(frame: np.ndarray) -> str:
        return "bright" if frame.mean() >= 12 else "dark"

    report = sl.compare({"threshold": threshold}, DatasetSource(images), trials=1)
    assert report.models["threshold"].accuracy == pytest.approx(0.9)


def test_audio_without_torchcodec() -> None:
    tone = sl.AudioChunk(np.sin(np.arange(1600) / 5).astype(np.float32) * 0.5, 16_000)
    rows = {"audio": [{"bytes": codec.encode_wav(tone), "path": None}], "text": ["la"]}
    dataset = datasets.Dataset.from_dict(rows).cast_column("audio", datasets.Audio())
    source = DatasetSource(dataset, label="text")
    [item] = source.items()
    assert (source.kind, item.label, item.value.sample_rate) == ("audio", "la", 16_000)
    np.testing.assert_allclose(item.value.samples, tone.samples, atol=1e-4)


def test_mistakes_are_explained(images: Any) -> None:
    with pytest.raises(ConfigurationError, match=r"\['train'\]"):
        DatasetSource(datasets.DatasetDict({"train": images}))
    with pytest.raises(ConfigurationError, match="no column 'picture'"):
        DatasetSource(images, input="picture")
    with pytest.raises(ConfigurationError, match="Which column"):
        DatasetSource(datasets.Dataset.from_dict({"x": [1], "y": [2]}))
    with pytest.raises(ConfigurationError, match="Unknown options"):
        DatasetSource(images, colour="red")
    with pytest.raises(ConfigurationError, match="remote code"):
        DatasetSource("acme/data", trust_remote_code=True)


def test_export_a_session(tmp_path: Path) -> None:
    app = sl.App(store=tmp_path / "store")

    @app.stream(input="image", output="json")
    def mean(frame: np.ndarray) -> dict[str, float]:
        return {"mean": float(frame.mean())}

    source = SyntheticFrames(3)
    session = record_run(app, "mean", source)
    dataset = to_dataset(session)
    assert dataset["seq"] == [0, 1, 2]
    expected = next(iter(source.items())).value
    np.testing.assert_array_equal(np.asarray(dataset[0]["input"]), expected)
    assert json.loads(dataset[0]["output"])["mean"] == pytest.approx(expected.mean())
    dataset.to_parquet(str(tmp_path / "out.parquet"))
    restored = datasets.Dataset.from_parquet(str(tmp_path / "out.parquet"), cache_dir=str(tmp_path))
    assert restored.num_rows == 3
    assert "input" not in to_dataset(session, include_inputs=False).column_names


def test_export_audio_and_text(tmp_path: Path) -> None:
    app = sl.App(store=tmp_path)
    app.stream(lambda chunk: {"n": len(chunk.samples)}, input="audio", output="json", name="n")
    app.stream(str.upper, input="text", output="text", name="upper")
    chunk = sl.AudioChunk(np.zeros(160, np.float32), 16_000)
    audio = to_dataset(record_run(app, "n", [chunk]))
    assert audio[0]["input"]["bytes"][:4] == b"RIFF"
    assert io.BytesIO(audio[0]["input"]["bytes"]).read()
    text = to_dataset(record_run(app, "upper", ["abc"]))
    assert (text[0]["input"], text[0]["output"]) == ("abc", "ABC")
