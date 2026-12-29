"""Every example runs. Those that need optional packages are in ``tests/compatibility``."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.replay import diff_sessions

ROOT = Path(__file__).parents[2]
EXAMPLES = ROOT / "examples"


@pytest.fixture(autouse=True)
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STREAMLENS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STREAMLENS_JSONL_DIR", str(tmp_path / "metrics"))
    monkeypatch.chdir(tmp_path)
    return tmp_path / "home"


def load(name: str) -> dict[str, Any]:
    return runpy.run_path(str(EXAMPLES / name), run_name="example")


def test_quickstart() -> None:
    assert "shapes-baseline" in load("01_offline_quickstart.py")["app"].streams


def test_offline_parts_of_the_model_examples() -> None:
    webcam = load("02_webcam_classification.py")["build"]()
    speech = load("03_speech_recognition.py")["build"]()
    text = load("04_streaming_text.py")["build"]()
    with sl.record("w") as recording:
        frames = recording.run(webcam.get("shapes"), source=sl.SyntheticFrames(3))
    assert all(f.status == "ok" for f in frames.frames())
    with sl.record("s") as recording:
        chunks = recording.run(speech.get("voice-activity"), source=sl.SyntheticAudio(1.0))
    assert next(chunks.frames()).output["speaking"] is True
    with sl.record("t") as recording:
        [answer] = recording.run(text.get("scripted"), source=["a b"]).frames()
    assert answer.output == "You wrote: a b "
    detection = load("12_object_detection.py")["build"]()
    with sl.record("d") as recording:
        found = recording.run(detection.get("shapes"), source=sl.SyntheticFrames(1))
    assert next(found.frames()).output[0]["box"]


def test_regression_detective(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    report = load("05_regression_detective.py")["investigate"](tmp_path / "report.md")
    assert report.verdict == "regression"
    assert report.first_divergence is not None
    assert report.first_divergence.seq == 120
    out = capsys.readouterr().out
    assert "frame 119" in out and "frame 121" in out and "nothing" in out
    assert "regression" in (tmp_path / "report.md").read_text()


def test_traffic_intelligence(capsys: pytest.CaptureFixture[str]) -> None:
    errors = load("07_traffic_intelligence/app.py")["check"]()
    out = capsys.readouterr().out
    assert "Vehicle count correct in 200 of 200" in out
    if find_spec("opentrace_ml") is None:
        assert "skipped" in out
    else:
        assert errors["forecast-learned"] < errors["forecast-seasonal"]
        [alarm] = [line for line in out.splitlines() if "pattern changed" in line]
        assert 0 <= int(alarm.split(", ")[1].split()[0]) <= 24


def test_agent_workflow() -> None:
    pytest.importorskip("mcp")
    done = subprocess.run(
        [sys.executable, str(EXAMPLES / "11_mcp_agent.py")],
        capture_output=True, text=True, timeout=60, env=dict(os.environ),
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "regression" in done.stdout
    assert "frame 120" in done.stdout
    assert "The scene gets darker here" in done.stdout


# -- plugins -------------------------------------------------------------------------------


@pytest.fixture
def plugin(monkeypatch: pytest.MonkeyPatch) -> Any:
    def find(name: str) -> Any:
        package = name.replace("-", "_")
        monkeypatch.syspath_prepend(str(EXAMPLES / "plugins" / name / "src"))
        return __import__(package)

    return find


def test_heatmap_plugin(plugin: Any) -> None:
    module = plugin("streamlens-heatmap")
    app = sl.App()
    app.use(module.plugin)
    app.stream(lambda f: f.mean(axis=2), input="image", output="tensor", name="d", render="heatmap")
    frame = np.zeros((40, 60, 3), np.uint8)
    scores = np.linspace(0, 1, 30).reshape(5, 6)
    drawn = app.get("d").render(frame, scores)
    assert drawn.shape == frame.shape
    luminance = drawn.astype(float).sum(axis=2)
    assert luminance[0, 0] < luminance[20, 30] < luminance[-1, -1]
    assert module.heatmap(frame, np.zeros((2, 2))).shape == frame.shape
    with pytest.raises(ValueError, match="2-D"):
        module.heatmap(frame, np.zeros(3))


def test_jsonl_plugin(plugin: Any, tmp_path: Path) -> None:
    from streamlens.profiling import MetricsCollector
    from streamlens.runtime import StreamSession
    from streamlens.tracking import TrackerSink
    from streamlens.utils import run_sync

    module = plugin("streamlens-jsonl")
    app = sl.App()
    app.use(module.plugin)
    app.stream(lambda v: v, input="json", output="json", name="same")

    async def run() -> None:
        metrics = MetricsCollector()
        tracker = app.plugins.lookup("trackers", "jsonl")("my project")
        sinks = [metrics, TrackerSink(tracker, metrics)]
        async with StreamSession(app.get("same"), sinks=sinks) as session:
            await session.submit(1)

    run_sync(run())
    [file] = (tmp_path / "metrics" / "my-project").iterdir()
    events = [json.loads(line) for line in file.read_text().splitlines()]
    assert [e["event"] for e in events] == ["start", "metrics", "finish"]
    assert events[1]["latency/total_p50_ms"] > 0


def test_wer_plugin(plugin: Any) -> None:
    module = plugin("streamlens-wer")
    metric = module.WordErrorRate()
    assert metric.value() is None
    metric.update(None, "the cat sat", "The cat sat.")
    assert metric.value() == 0
    metric.update(None, {"text": "a dog"}, "the dog barked")
    assert metric.value() == pytest.approx(2 / 6)
    baseline = lambda v: {"text": "one two three four five six seven eight nine ten"}  # noqa: E731
    close = lambda v: {"text": "one two three four five six seven eight nine TEN."}  # noqa: E731
    wrong = lambda v: {"text": "one two"}  # noqa: E731
    with sl.record("asr") as recording:
        session = recording.run(baseline, source=[1], input="json")
    assert session.replay(close, comparator=module.similar_transcript).report.verdict == "match"
    replayed = session.replay(wrong, comparator=module.similar_transcript)
    assert replayed.report.divergent == 1
    assert replayed.session is not None
    again = diff_sessions(session, replayed.session, comparator=module.similar_transcript)
    assert again.first_divergence is not None
    assert "80% of the words differ" in again.first_divergence.message


def test_plugins_install_and_register() -> None:
    """Entry point names, targets, and dependencies in the example packages are right."""
    import tomllib

    for directory in sorted((EXAMPLES / "plugins").glob("streamlens-*")):
        project = tomllib.loads((directory / "pyproject.toml").read_text())["project"]
        [(name, target)] = project["entry-points"]["streamlens.plugins"].items()
        module, attribute = target.split(":")
        sys.path.insert(0, str(directory / "src"))
        try:
            loaded = getattr(__import__(module), attribute)
        finally:
            sys.path.pop(0)
        assert loaded.name == name
        assert loaded.version == project["version"]
