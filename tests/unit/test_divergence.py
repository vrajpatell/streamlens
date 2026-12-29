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


# -- regressions found by the audit of December 2026 -------------------------------------


@pytest.mark.parametrize(
    ("base", "cand"),
    [([], []), ([0, 1], [2, 3]), ([0], [])],
    ids=["empty", "no overlap", "nothing replayed"],
)
def test_comparing_nothing_is_not_a_match(base: list[int], cand: list[int]) -> None:
    report = diff_frames([frame(i) for i in base], [frame(i) for i in cand], kind="json")
    assert (report.compared, report.verdict) == (0, "inconclusive")
    assert "nothing to compare" in report.reasons[0]


def test_more_drops_stay_a_regression_when_nothing_can_be_compared() -> None:
    report = diff_frames([frame(0)], [frame(0, status="dropped")], kind="json")
    assert (report.compared, report.verdict) == (0, "regression")


BOXED = {**CAT, "box": BOX}
FAR = {"xmin": 50, "ymin": 50, "xmax": 60, "ymax": 60}


@pytest.mark.parametrize("others", [0, 1])
def test_losing_or_gaining_a_box_is_a_difference(others: int) -> None:
    rest = [{"label": "dog", "score": 0.1, "box": FAR}] * others
    for a, b, text in ((BOXED, CAT, "lost its box"), (CAT, BOXED, "gained a box"),
                       (BOXED, {**CAT, "box": None}, "lost its box")):  # fmt: skip
        difference, _ = compare_outputs("predictions", [a, *rest], [b, *rest])
        assert difference is not None and difference.kind == "box" and text in difference.message
    assert compare_outputs("predictions", [{**CAT, "box": None}], [CAT])[0] is None


def test_the_largest_change_is_found_behind_the_first_one() -> None:
    difference, delta = compare_outputs("json", {"a": 1, "b": [1, 1]}, {"a": 2, "b": [1, 100]})
    assert difference is not None and difference.message.startswith("$.a:")
    assert delta == 99
    assert compare_outputs("json", {"a": 1, "b": 1}, {"b": 9})[1] == 8

    second = {**CAT, "box": FAR}
    difference, delta = compare_outputs(
        "predictions", [BOXED, second], [{**BOXED, "score": 0.8}, {**second, "score": 0.1}]
    )
    assert difference is not None and "0.1000" in difference.message
    assert delta == pytest.approx(0.8)


def test_a_missing_detection_does_not_take_the_partner_of_another() -> None:
    weak = {**CAT, "score": 0.3, "box": FAR}
    difference, delta = compare_outputs("predictions", [BOXED, weak], [weak])
    assert difference is not None and difference.message == "detection 'cat' disappeared"
    assert delta == 0  # the far box kept its score; the missing one has none


@pytest.mark.parametrize("status", ["dropped", "error"])
def test_ranges_exclude_frames_that_did_not_diverge(status: str) -> None:
    base = [frame(0), frame(1), frame(2, status=status), frame(3), frame(4), frame(8)]
    cand = [frame(0, 2), frame(1, 2), frame(2, status=status), frame(3, 2), frame(5), frame(8, 2)]
    report = diff_frames(base, cand, kind="json")
    assert report.divergent == 4
    assert report.divergent_ranges == [(0, 1), (3, 3), (8, 8)]


def test_numbers_that_neither_run_has_do_not_split_a_range() -> None:
    sampled = range(0, 10, 2)
    report = diff_frames([frame(i) for i in sampled], [frame(i, 2) for i in sampled], kind="json")
    assert report.divergent_ranges == [(0, 8)]


def test_detections_at_the_threshold_do_not_count_as_lost() -> None:
    def seen(score: float, box: dict[str, int] = BOX) -> dict[str, object]:
        return {"label": "cat", "score": score, "box": box}

    tolerance = Tolerance(min_score=0.5)
    steady, faint, clear = seen(0.9), seen(0.52, FAR), seen(0.6, FAR)
    for a, b in (
        ([steady, faint], [steady]),
        ([steady], [steady, faint]),
        ([faint], []),
        ([], [faint]),
    ):
        assert compare_outputs("predictions", a, b)[0] is not None
        assert compare_outputs("predictions", a, b, tolerance)[0] is None
    for a, b in (
        ([steady, clear], [steady]),
        ([steady], [steady, clear]),
        ([clear], []),
        ([], [clear]),
    ):
        difference, _ = compare_outputs("predictions", a, b, tolerance)
        assert difference is not None and difference.kind == "label"
    # Two objects in different places, each of them reported by one run only.
    a, b = (
        [steady, faint],
        [steady, {**faint, "box": {**FAR, "xmin": FAR["xmax"] + 1, "xmax": FAR["xmax"] + 9}}],
    )
    assert compare_outputs("predictions", a, b, tolerance)[0] is None


def test_the_threshold_comes_from_the_baseline_model() -> None:
    model = {"name": "detector", "params": {"score_threshold": 0.4}}
    assert Tolerance().for_model(model).min_score == 0.4
    assert Tolerance(min_score=0.0).for_model(model).min_score == 0.0
    for other in ({}, {"params": {}}, {"params": None}, {"params": {"score_threshold": True}}):
        assert Tolerance().for_model(other).min_score is None


def test_only_labels_above_a_score() -> None:
    def seen(label: str, score: float | None, box: dict[str, int] = BOX) -> dict[str, object]:
        return {"label": label, "score": score, "box": box}

    tolerance = Tolerance(labels_above=0.7)
    cat, dog = seen("cat", 0.9), seen("dog", 0.8)
    for same in (
        [seen("cat", 0.75, FAR), dog],  # another score and place
        [cat, cat, dog],  # another number
        [cat, dog, seen("bird", 0.7)],  # not above the limit
    ):
        assert compare_outputs("predictions", [cat, dog], same)[0] is not None
        assert compare_outputs("predictions", [cat, dog], same, tolerance)[0] is None
    for a, b, message in (
        ([cat, dog], [cat], "label 'dog' is no longer above 0.7"),
        ([cat], [cat, dog], "label 'dog' is now above 0.7"),
        ([cat, dog], [cat, seen("dog", 0.6)], "label 'dog' is no longer above 0.7"),
        ([cat], [], "label 'cat' is no longer above 0.7"),
        ([cat, dog], [], "label 'cat' is no longer above 0.7"),  # the clearest one
        ([seen("cat", None)], [dog], "label 'cat' became 'dog'"),
    ):
        difference, _ = compare_outputs("predictions", a, b, tolerance)
        assert difference is not None
        assert (difference.kind, difference.message) == ("label", message)
    # Crossing the limit by less than the allowed change of a score.
    a, b = [seen("cat", 0.72)], [seen("cat", 0.68)]
    difference, delta = compare_outputs("predictions", a, b, tolerance)
    assert difference is None and delta == pytest.approx(0.04)
    # What the model itself did not report can have scored up to its own threshold.
    known = Tolerance(labels_above=0.7, min_score=0.7)
    assert compare_outputs("predictions", [seen("cat", 0.72)], [], known)[0] is None
    assert compare_outputs("predictions", [cat], [], known)[0] is not None


def test_labels_above_needs_predictions() -> None:
    tolerance = Tolerance(labels_above=0.7)
    with pytest.raises(ConfigurationError, match="only for predictions"):
        diff_frames([frame(0)], [frame(0)], kind="json", tolerance=tolerance)
    with pytest.raises(ConfigurationError, match="not together with a comparator"):
        diff_frames([], [], kind="predictions", tolerance=tolerance, comparator=lambda a, b: True)
