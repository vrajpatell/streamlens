"""Examples that need optional packages, run with tiny local models."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from .conftest import need

EXAMPLES = Path(__file__).parents[2] / "examples"


@pytest.fixture(autouse=True)
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STREAMLENS_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def load(name: str) -> dict[str, Any]:
    return runpy.run_path(str(EXAMPLES / name), run_name="example")


def test_optimization_lab(tmp_path: Path) -> None:
    need("torch"), need("transformers"), need("onnxruntime"), need("onnx")
    report = load("06_cpu_optimization_lab.py")["lab"](frames=6, trials=1, directory=tmp_path)
    assert list(report.models) == ["pytorch", "onnx", "onnx-int8"]
    assert report.regressions["onnx"].divergent == 0
    assert report.models["pytorch"].accuracy is None  # a random model has no meaningful accuracy
    assert (tmp_path / "model-int8.onnx").stat().st_size < (tmp_path / "model.onnx").stat().st_size


def test_dataset_evaluation() -> None:
    need("datasets"), need("PIL")
    report = load("08_dataset_evaluation.py")["evaluate"]()
    assert report.models["adaptive"].accuracy == 1.0
    assert report.models["fixed"].accuracy is not None
    assert report.models["fixed"].accuracy < 0.7


def test_gradio_and_space() -> None:
    need("gradio"), need("fastapi")
    assert "/" in {route.path for route in load("09_gradio_app.py")["server"].routes}
    space = load("space/app.py")
    assert "agree" in space["inspect"](0)[2]
    assert "disagree" in space["inspect"](150)[2]


def test_webrtc() -> None:
    need("fastrtc")
    assert load("10_webrtc.py")["stream"].modality == "video"
