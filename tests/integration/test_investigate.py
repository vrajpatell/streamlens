"""Investigations of runs whose real cause is known, because the tests put it there."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.demo import classify_shapes, classify_shapes_fixed, regression_scene
from streamlens.errors import ConfigurationError, RecordingError
from streamlens.replay.investigate import MAX_GROUP, measure


def answer(label: Any, score: float = 0.9) -> list[dict[str, Any]]:
    return [{"label": str(label), "score": score}]


@pytest.fixture
def run(store: sl.Store) -> Callable[..., sl.Session]:
    def record(model: Any, source: Any, *, inputs: bool = True, **options: Any) -> sl.Session:
        options.setdefault("output", "predictions")
        with sl.record("run", store=store, record_inputs=inputs) as session:
            return session.run(model, source=source, **options)

    return record


@pytest.fixture
def dimmed(run: Any) -> sl.Session:
    return run(classify_shapes, regression_scene())


def test_finds_and_confirms_the_cause(dimmed: sl.Session, tmp_path: Path) -> None:
    result = dimmed.replay(classify_shapes_fixed)
    report = result.investigate()
    assert (report.verdict, report.divergent, report.first_divergence) == ("regression", 180, 120)
    cause = report.suspicions[0]
    assert cause.title == "The candidate treats dark images differently"
    assert cause.experiment is not None and cause.experiment.outcome == "supported"
    assert (cause.experiment.restored, cause.experiment.provoked) == (40, 40)
    factor = report.factors[0]
    assert (factor.name, factor.side, factor.separation) == ("brightness", "below", 1.0)
    assert (factor.changed_beyond, factor.unchanged_beyond) == (180, 0)
    assert factor.before is not None and factor.after is not None
    assert factor.before > factor.threshold > factor.after
    assert len(factor.points) == 300
    assert {p.frames for p in report.patterns} == {60} and report.examples == [120, 150, 180]

    # From the recordings alone it stays a suspicion, and the report says why.
    assert result.session is not None
    untested = dimmed.investigate(result.session)
    assert untested.suspicions[0].testable and untested.suspicions[0].experiment is None
    assert "follow one another" in untested.limits[-1]
    assert "model.name" in {s.name for s in untested.settings}

    markdown = report.save(tmp_path / "why.md").read_text(encoding="utf-8")
    assert "Test: supported" in markdown and "[120, 150, 180]" in markdown
    data = json.loads(report.save(tmp_path / "why.json").read_text(encoding="utf-8"))
    assert data["suspicions"][0]["experiment"]["summary"].startswith("With pixel values times 1.")
    assert sl.Investigation.model_validate(data) == report
    with pytest.raises(ConfigurationError, match="Unsupported report type"):
        report.save(tmp_path / "why.pdf")


def test_the_suggested_regression_test_works(
    dimmed: sl.Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dimmed.export(tmp_path / "baseline.slens")
    text = dimmed.replay(classify_shapes_fixed, record=False).investigate(test=False).to_markdown()
    code = text.split("```python\n")[1].split("```")[0]
    monkeypatch.chdir(tmp_path)
    for name, passes in (("classify_shapes", True), ("classify_shapes_fixed", False)):
        source = code.replace("from my_app import model", f"from streamlens.demo import {name}")
        namespace: dict[str, Any] = {}
        exec(source.replace("import model", ""), {**namespace, "model": None}, namespace)
        check = namespace["test_answers_like_the_baseline"]
        check.__globals__.update(namespace, model=namespace[name])
        if passes:
            check(120, tmp_path / name)
        else:
            with pytest.raises(AssertionError):
                check(120, tmp_path / name)


def test_small_changes_in_every_frame_can_be_left_out(dimmed: sl.Session) -> None:
    def unsteady(frame: Any) -> list[dict[str, Any]]:
        """Fails in the dark like the demo, and scores everything differently."""
        return [{**p, "score": p["score"] * 0.8} for p in classify_shapes_fixed(frame)]

    everything = dimmed.replay(unsteady, record=False).investigate(test=False)
    assert everything.divergent == everything.compared and not everything.suspicions
    assert "labels_above" in everything.limits[0]

    tolerance = sl.Tolerance(labels_above=0.5)
    report = dimmed.replay(unsteady, record=False, tolerance=tolerance).investigate()
    assert report.first_divergence == 120
    cause = report.suspicions[0]
    assert cause.factor == "brightness" and cause.experiment is not None
    assert cause.experiment.outcome == "supported"
    assert not any("labels_above" in limit for limit in report.limits)
    text = report.to_markdown()
    assert "Only labels with a score above 0.5 were compared." in text
    assert "record=False, tolerance=sl.Tolerance(labels_above=0.5))" in text  # suggested test


def test_an_experiment_refutes_a_coincidence(dimmed: sl.Session) -> None:
    def broken_after_an_hour(frame: np.ndarray, ctx: sl.Context) -> list[dict[str, Any]]:
        # Fails exactly when the light goes down, but not because of it.
        return answer("nothing") if ctx.seq >= 120 else classify_shapes(frame)

    report = dimmed.replay(broken_after_an_hour, record=False).investigate()
    (cause,) = report.suspicions
    assert cause.factor == "brightness"
    assert cause.experiment is not None and cause.experiment.outcome == "not supported"
    assert (cause.experiment.restored, cause.experiment.provoked) == (0, 0)


def test_a_crash_after_the_adjustment_is_not_a_repair(run: Any) -> None:
    frames = [np.full((8, 8), 40 if i % 2 else 100, np.uint8) for i in range(40)]
    for frame in frames[1::2]:
        frame[0, 0] = 200  # overexposed as soon as the image is brightened

    def candidate(frame: np.ndarray) -> str:
        if frame.max() == 255:
            raise ValueError("overexposed")
        return "dim" if frame.mean() < 70 else "fine"

    session = run(lambda frame: "fine", frames, input="image", output="text")
    report = session.replay(candidate, record=False).investigate()
    experiment = next(s.experiment for s in report.suspicions if s.factor == "brightness")
    assert experiment is not None and experiment.outcome == "partly supported"
    assert (experiment.restored, experiment.provoked) == (0, 20)


def test_an_unreliable_model_makes_a_test_inconclusive(dimmed: sl.Session) -> None:
    class Counting:
        """Depends on the frames before, so single frames cannot be repeated."""

        def __init__(self) -> None:
            self.seen = 0

        def __call__(self, frame: np.ndarray) -> list[dict[str, Any]]:
            self.seen += 1
            return classify_shapes(frame) if self.seen <= 120 else answer(self.seen)

    report = dimmed.replay(Counting(), record=False).investigate()
    experiment = report.suspicions[0].experiment
    assert experiment is not None and experiment.outcome == "inconclusive"
    assert "gave their recorded output again" in experiment.summary


def test_admits_that_nothing_explains_a_change(run: Any) -> None:
    session = run(classify_shapes, sl.SyntheticFrames(200, seed=3))
    unrelated = set(np.random.default_rng(0).choice(200, 80, replace=False).tolist())

    def candidate(frame: np.ndarray, ctx: sl.Context) -> list[dict[str, Any]]:
        return answer("other") if ctx.seq in unrelated else classify_shapes(frame)

    report = session.replay(candidate, record=False).investigate()
    assert report.divergent == 80 and not report.suspicions and not report.factors
    assert "Nothing that was measured" in report.limits[-1]


def test_a_single_class_is_named(run: Any) -> None:
    session = run(classify_shapes, sl.SyntheticFrames(180, seed=3))

    def forgets_circles(frame: np.ndarray) -> list[dict[str, Any]]:
        found = classify_shapes(frame)
        return answer("square") if found[0]["label"] == "circle" else found

    report = session.replay(forgets_circles, record=False).investigate()
    assert report.suspicions[0].title == "The candidate has a problem with 'circle'"
    assert not report.suspicions[0].testable
    assert [(c.label, c.changed == c.total) for c in report.classes] == [("circle", True)]


def test_quiet_audio(run: Any) -> None:
    noise = np.random.default_rng(1).normal(0, 0.2, (60, 800)).astype(np.float32)
    chunks = [sl.AudioChunk(n * (0.05 if i % 3 == 0 else 1), 8000) for i, n in enumerate(noise)]

    def speech(chunk: sl.AudioChunk) -> list[dict[str, Any]]:
        return answer("speech")

    def gated(chunk: sl.AudioChunk) -> list[dict[str, Any]]:
        return answer("speech" if np.abs(chunk.samples).max() > 0.1 else "silence")

    report = run(speech, chunks, input="audio").replay(gated, record=False).investigate()
    cause = report.suspicions[0]
    assert cause.title == "The candidate treats quiet audio differently"
    assert cause.experiment is not None and cause.experiment.outcome == "supported"
    assert "volume changed by +2" in cause.experiment.adjustment


@pytest.mark.parametrize(
    ("kind", "inputs", "candidate", "factor"),
    [
        ("text", ["word " * n for n in range(1, 41)], lambda t: t[:100], "text length"),
        ("text", [t for n in range(20) for t in ("plain" * n + "a", "ünïcödé" * n + "é")],
         lambda t: t.encode("ascii", "ignore").decode(), "non-ASCII characters"),
        ("json", [{"id": i % 7, "speed": float(i)} for i in range(40)],
         lambda v: {**v, "speed": min(v["speed"], 25.0)}, "field 'speed'"),
        ("tensor", [np.full(4, i, np.float32) for i in range(40)],
         lambda t: np.minimum(t, 25), "mean value"),
    ],
)  # fmt: skip
def test_other_inputs(run: Any, kind: str, inputs: list[Any], candidate: Any, factor: str) -> None:
    session = run(lambda value: value, inputs, input=kind, output=kind)
    report = session.replay(candidate, record=False).investigate()
    assert report.factors[0].name == factor and report.factors[0].separation > 0.9
    assert report.suspicions[0].factor == factor and report.suspicions[0].experiment is None


def test_unsure_baseline(run: Any) -> None:
    def scores(value: int) -> list[dict[str, Any]]:
        return answer("cat", 0.51 if value % 2 else 0.95)

    def other(value: int) -> list[dict[str, Any]]:
        return answer("dog", 0.52) if value % 2 else scores(value)

    session = run(scores, [i % 2 for i in range(40)])
    report = session.replay(other, record=False).investigate()
    titles = {s.title for s in report.suspicions}
    assert "The candidate treats inputs on which the baseline was unsure differently" in titles


def test_new_errors(run: Any) -> None:
    def fails(value: float) -> float:
        if value > 20:
            raise ValueError("too\nbig | bad")
        return value

    session = run(lambda v: v, [float(i) for i in range(40)], output="json")
    report = session.replay(fails, record=False).investigate()
    assert (report.verdict, report.patterns[0].frames) == ("regression", 19)
    assert report.factors[0].name == "value"
    assert "too big \\| bad" in report.to_markdown()


def test_slow_stage(run: Any) -> None:
    def fast(value: int, ctx: sl.Context) -> int:
        with ctx.stage("decode"):
            return value

    def slow(value: int, ctx: sl.Context) -> int:
        with ctx.stage("decode"):
            time.sleep(0.004)
        return value

    report = run(fast, list(range(30)), output="json").replay(slow, record=False).investigate()
    assert (report.verdict, report.divergent) == ("regression", 0)
    assert "The extra time is spent in" in report.suspicions[0].title
    assert {s.stage for s in report.stages[:2]} == {"inference", "stage 'decode'"}


def test_what_cannot_be_examined_is_said(run: Any, dimmed: sl.Session) -> None:
    few = run(lambda v: v, list(range(5)), output="json")
    report = few.replay(lambda v: v + 1, record=False).investigate()
    assert not report.suspicions and "5 frames changed and 0 did not" in report.limits[0]

    same = dimmed.replay(classify_shapes, record=False).investigate()
    assert (same.divergent, same.suspicions, same.examples) == (0, [], [])
    assert "Nothing to explain" in same.to_markdown()

    blind = run(classify_shapes, regression_scene(), inputs=False)
    other = run(classify_shapes_fixed, regression_scene())
    report = blind.investigate(other)
    assert "were not recorded" in report.limits[0]
    with pytest.raises(RecordingError, match="without inputs"):
        blind.investigate(other, model=classify_shapes_fixed)
    words = run(lambda v: str(v), [1, 2], output="text")
    with pytest.raises(ConfigurationError, match="Cannot compare"):
        dimmed.investigate(words)


def test_long_sessions_are_sampled(run: Any) -> None:
    session = run(lambda v: v, [float(i % 100) for i in range(1500)], output="json")
    report = session.replay(lambda v: min(v, 60.0), record=False).investigate()
    factor = report.factors[0]
    assert factor.name == "value" and 60 <= factor.threshold <= 61
    assert factor.changed_total <= MAX_GROUP + 10 and "evenly spread" in report.limits[0]


def test_part_of_a_session(dimmed: sl.Session) -> None:
    report = dimmed.replay(classify_shapes_fixed, start=100, end=140, record=False).investigate()
    assert (report.compared, report.divergent) == (40, 20)
    experiment = report.suspicions[0].experiment
    assert experiment is not None and experiment.reproduced_total == 20


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (np.zeros((4, 4, 3), np.uint8), "image"), (np.zeros((0, 4), np.uint8), "image"),
        (np.ones((1, 1), np.uint8), "image"), (np.array([np.nan, 1.0]), "tensor"),
        (np.array(["a"]), "tensor"), (np.array([1j]), "tensor"), ("", "text"), (None, "json"),
        ({"a": None, "b": float("inf")}, "json"), ([1, 2], "json"),
        (sl.AudioChunk(np.zeros(0, np.float32), 8000), "audio"),
    ],
)  # fmt: skip
def test_unusual_inputs_are_measured_safely(value: Any, kind: str) -> None:
    assert all(np.isfinite(number) for number in measure(value, kind).values())
