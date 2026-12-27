from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import streamlens as sl
from streamlens.errors import ConfigurationError

from .conftest import need, record_run

need("onnxruntime")
onnx = need("onnx")

from streamlens.integrations.onnx import OnnxModel, quantize  # noqa: E402


@pytest.fixture
def linear(tmp_path: Path) -> Path:
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    weights = rng.normal(size=(64, 128)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "linear",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 128])],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    path = tmp_path / "linear.onnx"
    onnx.save(model, str(path))
    return path


def prepare(value: float) -> np.ndarray:
    return np.full((1, 64), value, np.float32)


def test_onnx_stream_with_provenance(linear: Path, tmp_path: Path) -> None:
    model = OnnxModel(linear, preprocess=prepare, postprocess=lambda y: float(y.sum()), threads=1)
    app = sl.App(store=tmp_path / "store")
    app.stream(model, input="json", output="json", name="linear")
    session = record_run(app, "linear", [1.0, 2.0])
    first, second = (f.output for f in session.frames())
    assert second == pytest.approx(2 * first, rel=1e-4)
    info = session.record.model
    assert info["type"] == "onnxruntime"
    assert info["revision"].startswith("sha256-")
    assert info["params"]["providers"] == ["CPUExecutionProvider"]


def test_one_model_serves_threads(linear: Path) -> None:
    model = OnnxModel(linear, preprocess=prepare)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(model, [1.0] * 32))
    for result in results[1:]:
        np.testing.assert_array_equal(result, results[0])


def test_quantized_copy(linear: Path, tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        small = quantize(linear, tmp_path / "small.onnx")
    assert small.stat().st_size < linear.stat().st_size / 2
    original, reduced = OnnxModel(linear, preprocess=prepare), OnnxModel(small, preprocess=prepare)
    a, b = original(1.0), reduced(1.0)
    assert not np.array_equal(a, b)
    np.testing.assert_allclose(a, b, atol=1.0)
    # Full 8-bit weights overflow 16-bit sums on x86 processors without VNNI, which would make the
    # same file give different results on different machines.
    weights = [
        onnx.numpy_helper.to_array(tensor)
        for tensor in onnx.load(str(small)).graph.initializer
        if tensor.data_type == onnx.TensorProto.INT8 and len(tensor.dims) == 2
    ]
    assert weights and all(np.abs(w.astype(int)).max() <= 64 for w in weights)
    with pytest.raises(ConfigurationError, match="different file"):
        quantize(linear, linear)


def test_mistakes_are_explained(linear: Path, tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="no ONNX model"):
        OnnxModel(tmp_path / "missing.onnx")
    with pytest.raises(ConfigurationError, match="does not provide Imaginary"):
        OnnxModel(linear, providers=["ImaginaryExecutionProvider"])
