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

from streamlens.integrations.onnx import (  # noqa: E402
    OnnxDetector,
    OnnxModel,
    draw_detections,
    load_detector,
    quantize,
)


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


@pytest.fixture
def detector(tmp_path: Path) -> Path:
    """A repository like those on the Hub, with a model that always sees the same three things."""
    import json

    from onnx import TensorProto, helper, numpy_helper

    # Classes: cat, dog, "no object". Softmax of 0, 0, 0 is 1/3 each.
    logits = np.array([[[0, 4, 0], [6, 0, 0], [0, 0, 5]]], np.float32)
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.1, 0.5, 0.4, 0.5], [0.5, 0.5, 1, 1]]], np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["l"], ["logits"]),
            helper.make_node("Identity", ["b"], ["pred_boxes"]),
        ],
        "detector",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [None, 3, None, None])],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3, 3]),
            helper.make_tensor_value_info("pred_boxes", TensorProto.FLOAT, [1, 3, 4]),
        ],
        [numpy_helper.from_array(logits, "l"), numpy_helper.from_array(boxes, "b")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    folder = tmp_path / "tiny-detector"
    (folder / "onnx").mkdir(parents=True)
    onnx.save(model, str(folder / "onnx/model.onnx"))
    onnx.save(model, str(folder / "onnx/model_quantized.onnx"))
    (folder / "config.json").write_text(json.dumps({"id2label": {"0": "cat", "1": "dog"}}))
    (folder / "preprocessor_config.json").write_text(
        json.dumps({"size": {"shortest_edge": 512, "longest_edge": 1024}})
    )
    return folder


def test_detector(detector: Path, tmp_path: Path) -> None:
    model = load_detector(detector, size=64)
    image = np.full((100, 200, 3), 255, np.uint8)
    cat, dog = model(image)  # best first, without the "no object" entry
    assert (cat["label"], dog["label"]) == ("cat", "dog")
    assert cat["score"] == pytest.approx(np.exp(6) / (np.exp(6) + 2))
    assert cat["box"] == {"xmin": 0, "ymin": 25, "xmax": 60, "ymax": 75}  # cut off at the edge
    assert dog["box"] == {"xmin": 80, "ymin": 30, "xmax": 120, "ymax": 70}
    assert [p["label"] for p in load_detector(detector, threshold=0.98)(image)] == ["cat"]

    app = sl.App(store=tmp_path / "store")
    app.stream(model, input="image", output="predictions", name="find", render=draw_detections)
    session = record_run(app, "find", [image])
    assert session.record.model["name"] == "tiny-detector"
    assert session.record.model["params"]["size"] == 64
    stages = next(iter(session.frames())).timing.stages
    assert {"prepare image", "run model", "decode boxes"} <= set(stages)
    # The replay knows from which score on the model reports something.
    small = load_detector(detector, quantized=True, size=64)
    result = session.replay(small)
    assert result.report.verdict == "match"
    assert result.report.tolerance["min_score"] == 0.5
    assert small.__streamlens_model__["name"] == "tiny-detector (quantized)"


def test_detector_input(detector: Path) -> None:
    model = load_detector(detector, size=64)
    white = model._prepare(np.full((100, 200, 3), 255, np.uint8))
    assert (white.shape, white.dtype) == ((1, 3, 64, 128), np.float32)
    expected = (1 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    np.testing.assert_allclose(white[0, :, 0, 0], expected, rtol=1e-5)
    # The limit of the longer side shrinks with the size: 1024 * 64 / 512.
    assert model._prepare(np.zeros((100, 1000, 3), np.uint8)).shape == (1, 3, 16, 128)
    assert model._prepare(np.zeros((200, 100), np.uint8)).shape == (1, 3, 128, 64)  # gray


def test_draw_detections(detector: Path) -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    found = load_detector(detector)(image)
    drawn = draw_detections(image, found)
    assert drawn.shape == image.shape and not image.any()
    assert tuple(drawn[50, 80]) == (245, 180, 40)  # left side of the dog's box
    odd = [{"label": "猫", "score": None, "box": found[1]["box"]}, {"label": "x", "score": 1.0}]
    assert draw_detections(image, odd).any()
    assert not draw_detections(image, None).any()


def test_detector_mistakes_are_explained(detector: Path, linear: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"model_fp16\.onnx"):
        load_detector(detector, file="onnx/model_fp16.onnx")
    with pytest.raises(ConfigurationError, match="at least 32"):
        load_detector(detector, size=8)
    with pytest.raises(ConfigurationError, match="not a supported detection model"):
        OnnxDetector(OnnxModel(linear), {})
    (detector / "preprocessor_config.json").write_text('{"size": {"height": 640, "width": 640}}')
    with pytest.raises(ConfigurationError, match="prepares images in a way"):
        load_detector(detector)


def test_detector_example(detector: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    monkeypatch.setenv("STREAMLENS_HOME", str(tmp_path))
    example = Path(__file__).parents[2] / "examples/12_object_detection.py"
    build = runpy.run_path(str(example), run_name="example")["build"]
    app = build(str(detector))
    full = record_run(app, "detector", "synthetic:frames=2")
    assert full.diff(record_run(app, "detector-8bit", "synthetic:frames=2")).verdict == "match"
