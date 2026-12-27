from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.errors import ConfigurationError
from streamlens.replay import Tolerance, compare_outputs, diff_frames
from streamlens.schemas.records import FrameRecord, Timing

CAT = {"label": "cat", "score": 0.9}
BOX = {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}


@pytest.mark.parametrize(
    ("kind", "a", "b", "expected"),
    [
        ("predictions", [CAT], [{**CAT, "score": 0.88}], None),
        ("predictions", [CAT], [{**CAT, "score": 0.5}], "confidence"),
        ("predictions", [CAT], [{"label": "dog", "score": 0.9}], "label"),
        ("predictions", [CAT], [], "label"),
        ("predictions", [], [CAT], "label"),
        ("predictions", [], [], None),
        ("predictions", [{"label": "a", "score": None}], [{"label": "a", "score": None}], None),
        # Ranking follows scores, not list order.
        ("predictions", [CAT, {"label": "dog", "score": 0.1}],
         [{"label": "dog", "score": 0.1}, CAT], None),
        ("predictions", [{**CAT, "box": BOX}], [{**CAT, "box": {**BOX, "xmax": 30}}], "box"),
        ("predictions", [{**CAT, "box": BOX}, {**CAT, "box": {**BOX, "xmin": 5}}],
         [{**CAT, "box": {**BOX, "xmin": 5}}, {**CAT, "box": BOX}], None),
        ("predictions", [{**CAT, "box": BOX}] * 2, [{**CAT, "box": BOX}] * 3, "label"),
        ("predictions", [{**CAT, "box": BOX}] * 2, [{**CAT, "box": BOX}], "label"),
        ("predictions", [{**CAT, "box": BOX}] * 2,
         [{**CAT, "box": BOX}, {**CAT, "box": BOX, "score": 0.2}], "confidence"),
        ("text", "hello world", "hello there", "text"),
        ("text", "same", "same", None),
        ("json", {"a": [1, 2.0]}, {"a": [1, 2.0000001]}, None),
        ("json", {"a": [1, 2.0]}, {"a": [1, 2.1]}, "value"),
        ("json", {"a": 1}, {"b": 1}, "value"),
        ("json", [1], [1, 2], "value"),
        ("json", True, 1, "value"),
        ("json", None, None, None),
        ("json", None, 1, "missing_output"),
        ("tensor", np.ones(3), np.ones(3) + 1e-9, None),
        ("tensor", np.ones(3), np.array([1, 1, 1.5]), "numeric"),
        ("tensor", np.ones(3), np.ones(4), "shape"),
        ("tensor", np.array([np.nan]), np.array([np.nan]), None),
        ("tensor", np.array([np.nan]), np.array([1.0]), "numeric"),
        ("tensor", np.ones(0), np.ones(0), None),
        ("image", np.zeros((2, 2), np.uint8), np.full((2, 2), 255, np.uint8), "numeric"),
        ("audio", sl.AudioChunk(np.zeros(4, np.float32), 8000),
         sl.AudioChunk(np.zeros(4, np.float32), 16000), "sample_rate"),
        ("audio", sl.AudioChunk(np.zeros(4, np.float32), 8000),
         sl.AudioChunk(np.zeros(4, np.float32), 8000), None),
    ],
)  # fmt: skip
def test_output_comparison(kind: str, a: Any, b: Any, expected: str | None) -> None:
    difference, _ = compare_outputs(kind, a, b)
    assert (difference.kind if difference else None) == expected


def test_uint8_differences_do_not_wrap_around() -> None:
    _, delta = compare_outputs("image", np.array([[0]], np.uint8), np.array([[255]], np.uint8))
    assert delta == 255


def test_text_difference_points_at_the_position() -> None:
    difference, _ = compare_outputs("text", "the quick fox", "the slow fox")
    assert difference is not None and "character 4" in difference.message


def test_tolerance_is_configurable_and_validated() -> None:
    changed = [{**CAT, "score": 0.5}]
    assert compare_outputs("predictions", [CAT], changed, Tolerance(confidence=0.5))[0] is None
    with pytest.raises(ConfigurationError, match="Unknown tolerance"):
        Tolerance.build(confidnce=0.1)
    with pytest.raises(ConfigurationError, match="negative"):
        Tolerance.build(latency=-1)


def frame(seq: int, output: Any = 1, ms: float = 1.0, status: str = "ok") -> sl.Frame:
    record = FrameRecord(
        seq=seq,
        trace_id="t",
        status=status,
        timing=Timing(inference_ms=ms),  # type: ignore[arg-type]
    )
    return sl.Frame(record, input=None, output=output)


def test_latency_regression_needs_size_and_samples() -> None:
    def report(count: int, before: float, after: float) -> bool:
        result = diff_frames(
            [frame(i, ms=before) for i in range(count)],
            [frame(i, ms=after) for i in range(count)],
            kind="json",
        )
        assert result.latency is not None
        return result.latency.regression

    assert report(30, 10, 20)
    assert not report(30, 10, 11)  # below the relative threshold
    assert not report(30, 0.01, 0.1)  # irrelevant in absolute terms
    assert not report(5, 10, 20)  # too few samples


def test_unpaired_dropped_and_failed_frames() -> None:
    base = [frame(0), frame(1, status="dropped"), frame(2), frame(3), frame(4, status="error")]
    cand = [frame(1), frame(2, status="error"), frame(3, status="dropped"),
            frame(4, status="error"), frame(9)]  # fmt: skip
    report = diff_frames(base, cand, kind="json")
    assert (report.compared, report.skipped) == (2, 4)
    assert (report.baseline_dropped, report.candidate_dropped, report.new_errors) == (1, 1, 1)
    assert report.first_divergence is not None and report.first_divergence.seq == 2
    assert report.verdict == "regression"


def test_accuracy_counts_failures_as_wrong_and_ignores_drops() -> None:
    def run(statuses: str) -> list[sl.Frame]:
        frames = []
        for seq, status in enumerate(statuses.split()):
            one = frame(seq, [CAT] if status == "ok" else None, status=status)
            one.record.label = "cat"
            frames.append(one)
        return frames

    failed = diff_frames(run("ok ok ok ok"), run("ok error timeout ok"), kind="predictions")
    assert (failed.baseline_accuracy, failed.candidate_accuracy) == (1.0, 0.5)
    dropped = diff_frames(run("ok ok ok ok"), run("ok dropped dropped ok"), kind="predictions")
    assert (dropped.baseline_accuracy, dropped.candidate_accuracy) == (1.0, 1.0)
    assert dropped.verdict == "regression"  # because of the drops, and only because of them
    assert dropped.reasons == ["dropped frames rose from 0 to 2"]


def test_reported_divergences_are_bounded() -> None:
    report = diff_frames(
        [frame(i) for i in range(1500)], [frame(i, 2) for i in range(1500)], kind="json"
    )
    assert report.divergent == 1500 and len(report.divergences) == 1000


def test_comparator_contract() -> None:
    def with_option(a: object, b: object, *, strict: bool = False) -> bool:
        return True

    diff_frames([frame(0)], [frame(0)], kind="json", comparator=with_option)
    with pytest.raises(ConfigurationError, match="two arguments"):
        diff_frames([frame(0)], [frame(0)], kind="json", comparator=lambda a: True)  # type: ignore[arg-type,misc]
    with pytest.raises(ConfigurationError, match="returned int"):
        diff_frames([frame(0)], [frame(0)], kind="json", comparator=lambda a, b: 7)  # type: ignore[arg-type,return-value]
    report = diff_frames([frame(0)], [frame(0)], kind="json", comparator=lambda a, b: "because")
    assert report.first_divergence is not None and report.first_divergence.message == "because"
    numpy_bool = diff_frames(
        [frame(0)],
        [frame(0)],
        kind="json",
        comparator=lambda a, b: np.bool_(True),  # type: ignore[arg-type,return-value]
    )
    assert numpy_bool.divergent == 0


def test_divergent_ranges_are_compact(tmp_path: Path) -> None:
    store = sl.Store(tmp_path)
    wrong = {0, 3, 4, 5, 9}
    with sl.record("a", store=store) as recorder:
        base = recorder.run(lambda v: v, list(range(10)))
    report = base.replay(lambda v: -1 if v in wrong else v).report
    assert report.divergent_ranges == [(0, 0), (3, 5), (9, 9)]
    assert sum(b - a + 1 for a, b in report.divergent_ranges) == report.divergent
