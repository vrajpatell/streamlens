"""Inputs, output normalization, codecs, configuration, metrics, plugins, and tracking."""

from __future__ import annotations

import asyncio
import runpy
import sys
import threading
import time
import wave
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens import plugins as plugin_module
from streamlens.config import RuntimeConfig, ServerConfig, from_env, load_file, resolve_server
from streamlens.core.processor import describe_target
from streamlens.core.types import AudioChunk, as_audio, as_image
from streamlens.errors import (
    ConfigurationError,
    MissingDependencyError,
    PayloadError,
    PayloadTooLargeError,
    PluginError,
)
from streamlens.inputs import resolve_source
from streamlens.inputs.base import iterate
from streamlens.outputs import codec
from streamlens.outputs.normalize import normalize_output, normalize_predictions, to_jsonable
from streamlens.plugins import Plugin, PluginRegistry
from streamlens.profiling import MetricsCollector, ResourceSampler, capture_environment
from streamlens.server.jobs import MAX_KEPT, MAX_RUNNING, Job, JobRunner
from streamlens.tracking import TrackerSink, flatten_metrics, resolve_tracker
from streamlens.utils import redact, require, run_sync


async def collect(source: Any) -> list[sl.InputItem]:
    return [item async for item in iterate(source)]


# -- inputs ------------------------------------------------------------------------------


def test_synthetic_frames_are_reproducible_and_random_access() -> None:
    first, second = sl.SyntheticFrames(50, seed=3), sl.SyntheticFrames(50, seed=3)
    items = list(first.items())
    assert len(items) == len(first) == 50
    np.testing.assert_array_equal(items[37].value, second.frame(37))
    assert items[37].timestamp == pytest.approx(37 / 30)
    assert (sl.SyntheticFrames(1, seed=4).frame(0) != first.frame(0)).any()
    assert {i.label for i in sl.SyntheticFrames(90).items()} == {"circle", "square", "triangle"}


def test_synthetic_audio_contains_the_labelled_tone() -> None:
    from streamlens.demo import measure_audio

    for item in sl.SyntheticAudio(3, chunk_seconds=0.5).items():
        assert abs(measure_audio(item.value)["peak_hz"] - item.label) <= 2
        assert item.value.duration == 0.5


@pytest.mark.parametrize(
    ("spec", "kind", "kind_out"),
    [("synthetic", "webcam", "video"), ("synthetic:seconds=1", "microphone", "audio"),
     ("synthetic:count=2", "text", "text"), ("synthetic:frames=3,seed=2", "image", "video")],
)  # fmt: skip
def test_synthetic_shorthand(spec: str, kind: str, kind_out: str) -> None:
    assert resolve_source(spec, kind=kind).kind == kind_out


@pytest.mark.parametrize(
    ("source", "kind", "message"),
    [
        ("synthetic:frames=x", "video", "Invalid synthetic option"),
        ("synthetic:bogus=1", "video", "Invalid synthetic options"),
        ("synthetic:frames=0", "video", "frames >= 1"),
        ("synthetic", "tensor", "no synthetic source"),
        ("missing.mp4", "video", "not found"),
        ("webcam", "webcam", "captured by the browser"),
        ("notes.xyz", "video", "Cannot use"),
        (42, "json", "not an input source"),
    ],
)
def test_bad_sources_are_explained(source: Any, kind: str, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        resolve_source(source, kind=kind)


async def test_iterables_async_iterables_and_text() -> None:
    async def agen() -> AsyncIterator[int]:
        yield 1
        yield 2

    assert [i.value for i in await collect(resolve_source(agen()))] == [1, 2]
    assert [i.value for i in await collect(resolve_source(range(3)))] == [0, 1, 2]
    assert [i.value for i in await collect(resolve_source("hi there", kind="text"))] == ["hi there"]
    timed = await collect(sl.IterableSource("ab", fps=10))
    assert [i.timestamp for i in timed] == [0.0, 0.1]
    single = await collect(resolve_source(np.zeros((4, 4, 3), np.uint8), kind="image"))
    assert single[0].value.shape == (4, 4, 3)


async def test_source_generators_are_closed() -> None:
    closed = []

    class Source:
        kind, description = "json", "test"

        def items(self) -> Iterator[sl.InputItem]:
            try:
                while True:
                    yield sl.InputItem(1)
            finally:
                closed.append(True)

    iterator = iterate(Source())
    await anext(iterator)
    await iterator.aclose()  # type: ignore[attr-defined]
    assert closed == [True]


@pytest.mark.parametrize(("width", "channels"), [(1, 1), (2, 1), (2, 2), (3, 1), (4, 1)])
async def test_wav_files_decode_without_extras(tmp_path: Path, width: int, channels: int) -> None:
    path = tmp_path / "tone.wav"
    values = np.linspace(-0.5, 0.5, 800)
    full = 2 ** (8 * width - 1)
    raw = b"".join(
        (int(v * (full - 1)) + (128 if width == 1 else 0)).to_bytes(
            width, "little", signed=width != 1
        )
        * channels
        for v in values
    )
    with wave.open(str(path), "wb") as handle:
        handle.setparams((channels, width, 8000, 0, "NONE", ""))
        handle.writeframes(raw)
    items = await collect(sl.AudioFile(path, chunk_seconds=0.03))
    samples = np.concatenate([i.value.samples for i in items])
    assert samples.shape == ((800,) if channels == 1 else (800, 2))
    np.testing.assert_allclose(samples.reshape(800, -1)[:, 0], values, atol=2 / full + 1e-6)
    assert items[1].timestamp == pytest.approx(0.03)
    *same, pause = await collect(sl.AudioFile(path, chunk_seconds=0.03, silence=0.5))
    assert len(same) == len(items) and pause.timestamp == pytest.approx(0.1)
    assert pause.value.samples.shape == ((4000,) if channels == 1 else (4000, 2))
    assert not pause.value.samples.any()


async def test_video_and_compressed_audio_files(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for value in range(5):
            image = np.full((48, 64, 3), value * 50, np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    items = await collect(resolve_source(path))
    assert len(items) == 5 and items[0].value.shape == (48, 64, 3)
    assert [round(i.timestamp or 0, 1) for i in items] == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert abs(float(items[4].value.mean()) - 200) < 5
    assert len(await collect(sl.VideoFile(path, max_frames=2))) == 2

    flac = tmp_path / "tone.flac"
    with av.open(str(flac), "w") as container:
        audio = container.add_stream("flac", rate=8000)
        samples = (np.sin(np.arange(8000) / 10) * 20000).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = 8000
        for packet in [*audio.encode(frame), *audio.encode()]:
            container.mux(packet)
    chunks = await collect(sl.AudioFile(flac, chunk_seconds=0.4))
    assert [len(c.value.samples) for c in chunks] == [3200, 3200, 1600]
    (tmp_path / "bad.mp4").write_bytes(b"nope")
    with pytest.raises(PayloadError, match="Cannot open"):
        await collect(sl.VideoFile(tmp_path / "bad.mp4"))
    with pytest.raises(PayloadError, match="no video track"):
        await collect(sl.VideoFile(flac))


# -- normalization and codecs ------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([{"label": "a", "score": 1}], [{"label": "a", "score": 1}]),
        ({"label": "a"}, [{"label": "a", "score": None}]),
        ({"b": np.float32(0.5), "a": 0.2},
         [{"label": "b", "score": 0.5}, {"label": "a", "score": 0.2}]),
        ("cat", [{"label": "cat", "score": None}]),
        (("cat", 0.5), [{"label": "cat", "score": 0.5}]),
        ([("cat", 0.5), "dog"], [{"label": "cat", "score": 0.5}, {"label": "dog", "score": None}]),
        (None, []),
        ([], []),
    ],
)  # fmt: skip
def test_prediction_shapes(value: Any, expected: Any) -> None:
    assert normalize_predictions(value) == expected


@pytest.mark.parametrize("value", [{"a": "b"}, 3, [3], {}])
def test_invalid_predictions(value: Any) -> None:
    with pytest.raises(PayloadError, match="not a prediction"):
        normalize_predictions(value)


def test_jsonable_conversions() -> None:
    @dataclass
    class Point:
        x: int

    class FakeTensor:
        def detach(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def tolist(self) -> list[int]:
            return [1]

    converted = to_jsonable(
        {1: Point(2), "n": np.float64("nan"), "a": np.arange(2), "t": FakeTensor(),
         "c": RuntimeConfig.build().backpressure}
    )  # fmt: skip
    assert converted == {"1": {"x": 2}, "n": None, "a": [0, 1], "t": [1], "c": "drop_oldest"}
    loop: list[Any] = []
    loop.append(loop)
    with pytest.raises(PayloadError, match="refers to itself"):
        to_jsonable(loop)


def test_image_and_audio_normalization() -> None:
    assert as_image(np.ones((2, 2), np.float32)).max() == 255
    assert as_image(np.ones((2, 2, 1), bool)).shape == (2, 2)
    assert as_image(np.zeros((2, 2, 4), np.uint8)).shape == (2, 2, 3)
    assert as_image(np.full((2, 2), 999)).max() == 255
    with pytest.raises(PayloadError, match="not an image"):
        as_image(np.zeros((3, 2, 2, 2)))
    chunk = as_audio((8000, np.array([32767], np.int16)))
    assert chunk.sample_rate == 8000 and chunk.samples[0] == pytest.approx(1.0)
    with pytest.raises(PayloadError, match="sample rate"):
        as_audio(np.zeros(3))
    with pytest.raises(PayloadError, match="Expected audio"):
        as_audio("x")
    with pytest.raises(PayloadError, match="Expected text"):
        normalize_output("text", 3)
    with pytest.raises(PayloadError, match="regular shape"):
        normalize_output("tensor", np.array([1, "a"], dtype=object))


def test_annotations_select_input_conversions() -> None:
    from PIL import Image

    def pil(frame: Image.Image) -> list[int]:
        return list(frame.size)

    def samples(chunk: np.ndarray) -> float:
        return float(chunk.sum())

    result = sl.compare({"a": pil}, [np.zeros((3, 5, 3), np.uint8)], input="image")
    assert result.models["a"].errors == 0
    audio = [sl.AudioChunk(np.ones(4, np.float32), 8000)]
    assert sl.compare({"a": samples}, audio, input="audio").models["a"].errors == 0


def test_image_codecs_and_limits() -> None:
    image = np.zeros((20, 30, 3), np.uint8)
    media, data = codec.encode_image(image)
    assert media == "image/jpeg"
    assert codec.decode_image(data).shape == (20, 30, 3)
    with pytest.raises(PayloadTooLargeError, match="30x20"):
        codec.decode_image(data, max_pixels=100)
    with pytest.raises(PayloadError, match="corrupt"):
        codec.decode_image(b"nope")
    with pytest.raises(PayloadError, match="Unsupported"):
        codec.decode_image(data, "image/svg+xml")
    with pytest.raises(PayloadTooLargeError):
        codec.decode_array(codec.encode_array(np.zeros(10_000)), max_bytes=1000)
    with pytest.raises(PayloadError, match="Object arrays"):
        codec.encode_array(np.array([object()]))


def test_pickled_arrays_are_refused() -> None:
    import io
    import zlib

    buffer = io.BytesIO()
    np.save(buffer, np.array([{"evil": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(PayloadError, match="corrupt"):
        codec.decode_array(zlib.compress(buffer.getvalue()))


def test_pcm_and_wav_round_trip() -> None:
    chunk = sl.AudioChunk(np.array([0, 0.5, -1.0, 2.0, np.nan], np.float32), 16000)
    decoded = codec.decode_pcm16(codec.encode_pcm16(chunk), 16000)
    np.testing.assert_allclose(decoded.samples, [0, 0.5, -1, 1, 0], atol=1e-4)
    assert codec.encode_wav(chunk)[:4] == b"RIFF"
    with pytest.raises(PayloadError, match="whole number"):
        codec.decode_pcm16(b"123", 16000)


# -- configuration and utilities ---------------------------------------------------------


def test_configuration_file_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert load_file() == {}
    (tmp_path / "streamlens.toml").write_text(
        "[server]\nport = 9000\nhost = '127.0.0.1'\n[runtime]\nqueue_size = 3\n"
    )
    file = load_file()
    monkeypatch.setenv("STREAMLENS_PORT", "9100")
    monkeypatch.setenv("STREAMLENS_ALLOWED_ORIGINS", "https://a.example, https://b.example")
    config = resolve_server(file["server"])
    assert config.port == 9100
    assert config.allowed_origins == ("https://a.example", "https://b.example")
    assert resolve_server(file["server"], port=1234).port == 1234
    assert from_env("runtime") == {}
    (tmp_path / "bad.toml").write_text("[server")
    (tmp_path / "unknown.toml").write_text("[sever]")
    for name, message in (("bad.toml", "not valid TOML"), ("unknown.toml", "unknown tables"),
                          ("missing.toml", "not found")):  # fmt: skip
        with pytest.raises(ConfigurationError, match=message):
            load_file(tmp_path / name)
    with pytest.raises(ConfigurationError, match="Valid options"):
        ServerConfig.build(prot=1)


def test_missing_dependencies_name_the_extra() -> None:
    with pytest.raises(MissingDependencyError, match=r"streamlens-ml\[video\]") as caught:
        require("not_a_real_module", extra="video", feature="Reading video")
    assert isinstance(caught.value, ImportError)


@pytest.mark.parametrize(
    "text",
    ["Authorization: Bearer abcdef123456", "token=abcdef123", '{"api_key": "abcdef123"}',
     "hf_abcdef123456", "ghp_abcdef123456", "MY_SECRET=abcdef123"],
)  # fmt: skip
def test_secrets_are_redacted(text: str) -> None:
    cleaned = redact(f"before {text} after")
    assert "abcdef" not in cleaned
    assert cleaned.startswith("before ") and cleaned.endswith(" after")


def test_environment_contains_no_identifying_values(monkeypatch: pytest.MonkeyPatch) -> None:
    import getpass
    import socket

    text = str(capture_environment())
    assert socket.gethostname() not in text
    assert str(Path.home()) not in text
    assert f"'{getpass.getuser()}'" not in text


def test_resource_sampler_measures_cpu_and_memory() -> None:
    with ResourceSampler(interval=0.005) as sampler:
        block = np.ones(20_000_000)
        while time.perf_counter() - sampler._wall < 0.1:
            block.sum()
        usage = sampler.sample()
        size = block.nbytes / 2**20
    assert usage.cpu_percent is not None and usage.cpu_percent > 20
    assert usage.memory_mb is not None and usage.memory_mb > size


def test_resource_sampler_remembers_a_peak_between_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulated, because systems differ: macOS keeps freed memory resident for a while.
    from streamlens.profiling import resources

    memory = 100.0
    seen = threading.Event()

    def probe() -> float:
        if memory == 900.0:
            seen.set()
        return memory

    monkeypatch.setattr(resources, "current_memory_mb", probe)
    with ResourceSampler(interval=0.001) as sampler:
        memory = 900.0
        assert seen.wait(5)
        memory = 200.0
        usage = sampler.sample()
    assert (usage.memory_mb, usage.peak_memory_mb) == (200.0, 900.0)


def test_memory_probe_works_without_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlens.profiling import resources

    monkeypatch.setitem(sys.modules, "psutil", None)
    memory = resources.current_memory_mb()
    assert memory is None or memory > 5


# -- metrics, tracking, plugins ----------------------------------------------------------


class Brightness:
    def __init__(self) -> None:
        self.values: list[float] = []

    def update(self, input: Any, output: Any, label: Any) -> None:
        self.values.append(float(np.mean(input)))

    def value(self) -> float | None:
        return sum(self.values) / len(self.values) if self.values else None


class BrokenMetric(Brightness):
    def update(self, input: Any, output: Any, label: Any) -> None:
        raise RuntimeError("metric bug")


class ListTracker:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[str] = []
        self.logged: list[dict[str, float]] = []
        self.fail = fail

    def start(self, name: str, config: dict[str, Any]) -> None:
        self.calls.append("start")
        if self.fail:
            raise OSError("tracker offline")

    def log(self, metrics: dict[str, float], step: int) -> None:
        self.calls.append(f"log:{step}")
        self.logged.append(metrics)

    def finish(self) -> None:
        self.calls.append("finish")


async def test_metrics_and_tracking_follow_a_session() -> None:
    metrics = MetricsCollector({"brightness": Brightness(), "broken": BrokenMetric()})
    with pytest.raises(RuntimeError, match="not attached"):
        metrics.snapshot()
    tracker, offline = ListTracker(), ListTracker(fail=True)
    app = sl.App()
    app.stream(lambda v: 1 / v, name="inverse")
    sinks = [metrics, TrackerSink(tracker, metrics, interval=0), TrackerSink(offline, metrics)]
    async with app.open_session(sinks=sinks, backpressure="block") as session:
        for value in (1, 2, 0):
            await session.submit(value)
        await session.drain()
    snapshot = metrics.snapshot()
    assert snapshot.custom == {"brightness": 1.0}
    assert snapshot.error_rate == pytest.approx(1 / 3)
    assert snapshot.latency["inference"].count == 2
    assert tracker.calls == ["start", "log:1", "log:2", "log:3", "log:3", "finish"]
    assert tracker.logged[-1]["custom/brightness"] == 1.0
    assert "latency/inference_p95_ms" in flatten_metrics(snapshot)
    assert offline.calls == ["start"]  # disabled, and inference went on
    app.close()


async def test_metric_windows_are_bounded() -> None:
    metrics = MetricsCollector()
    app = sl.App(metrics_window=16)
    app.stream(lambda v: v, name="echo")
    async with app.open_session(sinks=[metrics], backpressure="block") as session:
        for value in range(100):
            await session.submit(value)
        await session.drain()
    assert metrics.snapshot().latency["total"].count == 16
    assert len(metrics.recent("total", limit=5)) == 5
    app.close()


def test_tracker_resolution() -> None:
    assert resolve_tracker(None, "p") is None and resolve_tracker(False, "p") is None
    assert resolve_tracker(ListTracker, "p") is ListTracker
    with pytest.raises(ConfigurationError, match="not supported"):
        resolve_tracker(3, "p")
    app = sl.App(plugins=[Plugin("t", trackers={"list": lambda project: ListTracker()})])
    with sl.use_app(app):
        factory = resolve_tracker("list", "p")
        assert factory is not None and isinstance(factory(), ListTracker)


def test_plugins_provide_named_extensions() -> None:
    class Model:
        weight = 3

    class Adapter:
        def supports(self, model: Any) -> bool:
            return isinstance(model, Model)

        def adapt(self, model: Any) -> Any:
            return lambda value: value * model.weight

    plugin = Plugin(
        "toolbox",
        stages={"plus-one": lambda v: v + 1},
        comparators={"parity": lambda a, b: a % 2 == b % 2},
        metrics={"brightness": Brightness},
        model_adapters=[Adapter()],
        renderers={"blank": lambda i, o: np.zeros((2, 2), np.uint8)},
    )
    app = sl.App(plugins=[plugin])
    app.use(plugin)  # enabling the same object twice is harmless
    app.stream(Model(), name="m", preprocess="plus-one", metrics=["brightness"], render="blank")
    with sl.use_app(app):
        report = sl.compare({"m": app.get("m"), "raw": Model()}, [1, 2])
    assert report.regressions["raw"].first_divergence is not None
    assert app.get("m").render is not None
    with pytest.raises(PluginError, match="Currently available: plus-one"):
        app.stream(len, name="x", preprocess="missing")
    with pytest.raises(PluginError, match="No enabled plugin"):
        app.stream(len, name="x", metrics=["missing"])


def test_plugin_conflicts_and_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = PluginRegistry()
    registry.enable(Plugin("a", stages={"s": len}))
    with pytest.raises(PluginError, match="both define the stage 's'"):
        registry.enable(Plugin("b", stages={"s": len}))
    with pytest.raises(PluginError, match="already enabled"):
        registry.enable(Plugin("a"))
    with pytest.raises(PluginError, match="plugin API 99"):
        registry.enable(Plugin("c", api_version=99))
    with pytest.raises(PluginError, match="is not a"):
        registry.enable(object())  # type: ignore[arg-type]
    with pytest.raises(PluginError, match="not installed"):
        registry.enable("ghost")

    class Entry:
        name, value, dist = "good", "pkg:plugin", None

        def __init__(self, result: Any) -> None:
            self.result = result

        def load(self) -> Any:
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

    entries: list[Entry] = [Entry(lambda: Plugin("good"))]
    monkeypatch.setattr(
        plugin_module.metadata, "entry_points",
        lambda **kw: [e for e in entries if kw.get("name") in (None, e.name)],
    )  # fmt: skip
    assert plugin_module.discover()[0]["name"] == "good"
    assert registry.enable("good").name == "good"
    entries[:] = [Entry(ValueError("boom"))]
    with pytest.raises(PluginError, match="failed to load: boom"):
        registry.enable("good")
    entries[:] = [Entry(1), Entry(2)]
    with pytest.raises(PluginError, match="Several installed"):
        registry.enable("good")


# -- comparison and benchmark ------------------------------------------------------------


def test_compare_accepts_several_dataset_shapes(tmp_path: Path) -> None:
    def parity(value: int) -> str:
        return "even" if value % 2 == 0 else "odd"

    def always_even(value: int) -> str:
        return "even"

    pairs = [(1, "odd"), (2, "even")]
    rows = [{"n": 1, "y": "odd"}, {"n": 2, "y": "even"}]
    for dataset, options in (
        (pairs, {}), (iter(pairs), {}), (rows, {"input_key": "n", "label_key": "y"}),
    ):  # fmt: skip
        report = sl.compare(
            {"good": parity, "bad": always_even}, dataset, output="predictions", trials=2, **options
        )
        assert report.models["good"].accuracy == 1.0
        assert report.models["bad"].accuracy == 0.5
        assert report.models["good"].frames == 4
        assert report.regressions["bad"].verdict == "regression"
    markdown = report.save(tmp_path / "r.md").read_text()
    assert "| good |" in markdown and "accuracy fell from 100.0% to 50.0%" in markdown
    assert '"baseline": "good"' in report.save(tmp_path / "r.json").read_text()
    with pytest.raises(ConfigurationError, match="Unsupported report"):
        report.save(tmp_path / "r.txt")


def test_accuracy_is_absent_without_labels(capsys: pytest.CaptureFixture[str]) -> None:
    models = {"a": lambda v: str(v), "b": lambda v: str(v)}
    report = sl.compare(models, [1, 2], output="predictions")
    assert report.models["a"].accuracy is None
    report.show()
    out = capsys.readouterr().out
    assert "accuracy" not in out and "b vs a: MATCH" in out


@pytest.mark.parametrize(
    ("models", "dataset", "options", "message"),
    [
        ({}, [1], {}, "at least one"),
        ({"a": len}, [], {}, "empty"),
        ({"a": len}, 5, {}, "not a dataset"),
        ({"a": len}, [1], {"trials": 0}, "trials"),
    ],
)
def test_compare_mistakes(models: Any, dataset: Any, options: Any, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        sl.compare(models, dataset, **options)


def test_benchmark_reports_measured_values(tmp_path: Path) -> None:
    def sleepy(frame: Any) -> int:
        time.sleep(0.002)
        return 1

    result = sl.benchmark(sleepy, "synthetic:frames=20", inputs=10, warmup=2, trials=2)
    assert result.latency["inference"].count == 20
    assert result.latency["inference"].min >= 2.0
    assert result.throughput < 500
    assert len(result.trial_throughput) == 2 and result.errors == 0
    assert result.input_shape == "120x160x3"
    text = result.save(tmp_path / "b.md").read_text()
    assert "Limitations" in text and "Python" in text
    result.save(tmp_path / "b.json")
    with pytest.raises(ConfigurationError, match=r"\.md or \.json"):
        result.save(tmp_path / "b.csv")
    with pytest.raises(ConfigurationError, match="must be positive"):
        sl.benchmark(sleepy, inputs=0)


def test_run_sync_leaves_the_current_event_loop_alone() -> None:
    async def nothing() -> int:
        return 1

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        assert run_sync(nothing()) == 1
        assert asyncio.get_event_loop() is loop
    finally:
        asyncio.set_event_loop(None)
        loop.close()


def test_builtin_methods_can_be_described() -> None:
    assert describe_target(str.upper)["type"] == "builtins.str.upper"


@pytest.mark.parametrize(
    ("source", "target"), [(48_000, 16_000), (16_000, 24_000), (44_100, 16_000)]
)
def test_resampling_preserves_tones_and_removes_aliases(source: int, target: int) -> None:
    t = np.arange(source) / source
    tone = AudioChunk(np.sin(2 * np.pi * 440 * t).astype(np.float32), source)
    result = tone.resample(target)
    assert (len(result.samples), result.sample_rate) == (target, target)
    expected = np.sin(2 * np.pi * 440 * np.arange(target) / target)
    middle = slice(200, -200)
    np.testing.assert_allclose(result.samples[middle], expected[middle], atol=0.02)
    if target < source:
        above = AudioChunk(np.sin(2 * np.pi * target * 0.7 * t).astype(np.float32), source)
        assert np.abs(above.resample(target).samples[middle]).max() < 0.01


def test_resampling_keeps_channels() -> None:
    chunk = AudioChunk(np.stack([np.ones(800), -np.ones(800)], 1).astype(np.float32), 16_000)
    result = chunk.resample(8_000)
    assert result.samples.shape == (400, 2)
    np.testing.assert_allclose(result.samples[100:-100], [[1, -1]] * 200, atol=0.01)
    np.testing.assert_array_equal(chunk.mono().samples, np.zeros(800))


def test_audio_files_from_memory() -> None:
    from streamlens.inputs.files import AudioFile
    from streamlens.outputs.codec import encode_wav

    chunk = AudioChunk(np.linspace(-0.5, 0.5, 100, dtype=np.float32), 8_000)
    [item] = AudioFile(encode_wav(chunk)).items()
    np.testing.assert_allclose(item.value.samples, chunk.samples, atol=1e-4)


def test_failed_frames_count_against_accuracy() -> None:
    def fragile(value: int) -> str:
        if value == 1:
            raise ValueError("no")
        return "yes"

    data = [{"input": i, "label": "yes"} for i in range(4)]
    result = sl.compare({"fragile": fragile}, data, trials=1).models["fragile"]
    assert (result.accuracy, result.labelled, result.errors) == (0.75, 4, 1)


def test_models_cannot_change_each_others_inputs() -> None:
    def careless(value: dict[str, Any]) -> int:
        value["n"] += 1
        return int(value["n"])

    def careless_array(value: np.ndarray) -> float:
        value += 1
        return float(value.sum())

    data = [{"n": i} for i in range(5)]
    report = sl.compare(
        {"a": careless, "b": careless, "c": lambda v: v["n"] + 1}, data, trials=2, warmup=5
    )
    assert {r.verdict for r in report.regressions.values()} == {"match"}
    assert data == [{"n": i} for i in range(5)]
    arrays = sl.compare(
        {"a": careless_array, "b": careless_array}, [np.zeros(3)] * 4, input="tensor"
    )
    assert arrays.regressions["b"].verdict == "match"

    seen: list[int] = []
    sl.benchmark(
        lambda v: seen.append(v["n"]) or v.update(n=9), data, input="json", trials=2, warmup=7
    )
    assert seen[7:] == [0, 1, 2, 3, 4] * 2 and 9 not in seen


@pytest.mark.parametrize("limit", [1, 3])
def test_compare_reads_no_more_than_the_limit(limit: int) -> None:
    read: list[int] = []
    closed: list[bool] = []

    def examples() -> Iterator[int]:
        try:
            for i in range(10):
                read.append(i)
                yield i
        finally:
            closed.append(True)

    report = sl.compare({"a": lambda v: v}, examples(), limit=limit)
    assert (report.inputs, len(read), closed) == (limit, limit, [True])


async def test_jobs_cancelled_before_they_start_free_their_slot() -> None:
    runner = JobRunner()

    async def wait(job: Job) -> None:
        await asyncio.sleep(60)

    for _ in range(MAX_RUNNING + 1):
        job = runner.submit("replay", wait)
        runner.cancel(job.id)
        await asyncio.sleep(0.01)
        assert job.status == "cancelled"
    started = runner.submit("replay", wait)
    await asyncio.sleep(0.01)
    runner.cancel(started.id)
    await asyncio.sleep(0.01)
    assert started.status == "cancelled"
    await runner.close()


async def test_job_history_is_bounded_while_an_old_job_runs() -> None:
    runner = JobRunner()
    release = asyncio.Event()

    async def wait(job: Job) -> str:
        await release.wait()
        return "done"

    async def fail(job: Job) -> None:
        raise ValueError("no")

    first = runner.submit("replay", wait)
    for _ in range(MAX_KEPT + 20):
        latest = runner.submit("comparison", fail)
        await asyncio.sleep(0.001)
    assert len(runner.jobs) == MAX_KEPT
    assert first.id in runner.jobs and latest.id in runner.jobs
    assert latest.status == "failed" and latest.error is not None
    release.set()
    await asyncio.sleep(0.01)
    assert (first.status, first.result) == ("succeeded", "done")


@pytest.mark.parametrize("prefix", ["", "ci / "])
def test_ci_gate_accepts_only_success(prefix: str) -> None:
    path = Path(__file__).parents[2] / "scripts" / "ci_gate.py"
    problems = runpy.run_path(str(path))["problems"]

    def job(name: str, conclusion: str | None, status: str = "completed") -> dict[str, Any]:
        return {"name": prefix + name, "conclusion": conclusion, "status": status}

    gate = job("ci-passed", None, "in_progress")
    assert problems([job("tests (a)", "success"), gate]) == []
    for bad in ("failure", "cancelled", "skipped", "timed_out", None):
        assert len(problems([job("tests (a)", bad), job("docs", "success"), gate])) == 1
    assert problems([job("docs", "success")]) and problems([gate])  # nothing was proven
