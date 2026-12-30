"""Frame-by-frame comparison of two runs over the same inputs."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from streamlens.core.types import AudioChunk
from streamlens.errors import ConfigurationError
from streamlens.outputs.normalize import to_jsonable
from streamlens.profiling.stats import summarize
from streamlens.schemas.records import Divergence, LatencyComparison, RegressionReport

if TYPE_CHECKING:
    from streamlens.recording.session import Frame, Session

MAX_REPORTED = 1000
MAX_RANGES = 1000


@dataclass(frozen=True)
class Tolerance:
    """How much two runs may differ before a frame counts as divergent."""

    #: Absolute and relative tolerance for numbers, tensors, and image values.
    absolute: float = 1e-6
    relative: float = 1e-5
    #: Allowed change of a prediction score whose label stayed the same.
    confidence: float = 0.05
    #: Minimum intersection over union for two boxes to count as the same detection.
    box_iou: float = 0.9
    #: Score from which the model reports a detection. One that only one run reports counts as a
    #: change if its score exceeds this by more than ``confidence``; otherwise a tiny change of the
    #: score would look like a lost object. By default the ``score_threshold`` recorded with
    #: the baseline model, if any.
    min_score: float | None = None
    #: Compare only which labels a prediction contains with a score above this, and ignore scores,
    #: boxes, and how often a label occurs. A label counts as changed when it is above in one run
    #: only and its best score differs by more than ``confidence``.
    labels_above: float | None = None
    #: Median processing time may grow by this fraction ...
    latency: float = 0.25
    #: ... and by at least this many milliseconds, over at least ``min_samples`` frames.
    latency_ms: float = 0.5
    min_samples: int = 20

    @classmethod
    def build(cls, **values: Any) -> Tolerance:
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigurationError(
                f"Unknown tolerance option: {', '.join(sorted(unknown))}.",
                hint=f"Use: {', '.join(cls.__dataclass_fields__)}.",
            )
        for name, value in values.items():
            if value < 0:
                raise ConfigurationError(f"Tolerance '{name}' must not be negative.")
        return cls(**values)

    def for_model(self, model: Mapping[str, Any]) -> Tolerance:
        """Fill in ``min_score`` from the recorded description of the baseline model."""
        threshold = (model.get("params") or {}).get("score_threshold")
        if self.min_score is not None or type(threshold) not in (int, float):
            return self
        return replace(self, min_score=threshold)


@dataclass(frozen=True)
class Difference:
    """Return this from a custom comparator to describe what changed."""

    kind: str
    message: str
    delta: float | None = None


Comparator = Callable[[Any, Any], "bool | str | Difference | None"]


def compare_outputs(
    kind: str, baseline: Any, candidate: Any, tolerance: Tolerance | None = None
) -> tuple[Difference | None, float | None]:
    """Return ``(difference, delta)``; ``delta`` is the largest numeric change observed."""
    tol = tolerance or Tolerance()
    if baseline is None or candidate is None:
        if baseline is candidate:
            return None, None
        side = "baseline" if baseline is None else "candidate"
        return Difference("missing_output", f"Only the {side} produced no output"), None
    if kind == "predictions":
        return _compare_predictions(baseline, candidate, tol)
    if isinstance(baseline, AudioChunk) and isinstance(candidate, AudioChunk):
        if baseline.sample_rate != candidate.sample_rate:
            return (
                Difference(
                    "sample_rate", f"{baseline.sample_rate} Hz became {candidate.sample_rate} Hz"
                ),
                None,
            )
        baseline, candidate = baseline.samples, candidate.samples
    if isinstance(baseline, np.ndarray) and isinstance(candidate, np.ndarray):
        return _compare_arrays(baseline, candidate, tol)
    if isinstance(baseline, str) and isinstance(candidate, str):
        return _compare_text(baseline, candidate), None
    deltas: list[float] = []
    message = _compare_json(baseline, candidate, tol, "$", deltas)
    delta = max(deltas, default=None)
    return (Difference("value", message, delta) if message else None), delta


def _compare_predictions(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], tol: Tolerance
) -> tuple[Difference | None, float | None]:
    if tol.labels_above is not None:
        return _compare_labels(baseline, candidate, tol, tol.labels_above)
    if any("box" in p for p in (*baseline, *candidate)) and max(len(baseline), len(candidate)) > 1:
        return _compare_detections(baseline, candidate, tol)
    first, second = _top(baseline), _top(candidate)
    if first is None or second is None:
        only = second if first is None else first
        if only is None or _borderline(only, tol):
            return None, None
        gained = first is None
        label = (second if gained else first)["label"]  # type: ignore[index]
        return Difference(
            "label", f"prediction '{label}' {'appeared' if gained else 'disappeared'}"
        ), None
    delta = _score_delta(first, second)
    if first["label"] != second["label"]:
        return Difference("label", f"'{first['label']}' became '{second['label']}'", delta), delta
    if delta is not None and delta > tol.confidence:
        return (
            Difference(
                "confidence",
                f"score of '{first['label']}' moved from {first['score']:.4f} "
                f"to {second['score']:.4f}",
                delta,
            ),
            delta,
        )
    return _box_change(first, second, tol), delta


def _compare_labels(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], tol: Tolerance, above: float
) -> tuple[Difference | None, float | None]:
    before, after = _best_scores(baseline), _best_scores(candidate)
    # A label that is missing can have scored up to the model's own threshold.
    unseen = min(tol.min_score or 0.0, above)
    lost: dict[str, float] = {}
    gained: dict[str, float] = {}
    for label in {**before, **after}:
        a, b = before.get(label, unseen), after.get(label, unseen)
        if (a > above) != (b > above) and abs(a - b) > tol.confidence:
            (lost if a > b else gained)[label] = abs(a - b)
    shared = [abs(before[label] - after[label]) for label in before.keys() & after.keys()]
    delta = max(shared, default=None)
    if not lost and not gained:
        return None, delta
    # The clearest change describes the frame.
    old = max(lost, key=lost.__getitem__, default=None)
    new = max(gained, key=gained.__getitem__, default=None)
    if old is not None and new is not None:
        message = f"label '{old}' became '{new}'"
    elif old is not None:
        message = f"label '{old}' is no longer above {above:g}"
    else:
        message = f"label '{new}' is now above {above:g}"
    return Difference("label", message, max([*lost.values(), *gained.values()])), delta


def _best_scores(predictions: list[dict[str, Any]]) -> dict[str, float]:
    """The highest score of each label. A label without a score is certain."""
    best: dict[str, float] = {}
    for prediction in predictions:
        score = prediction.get("score")
        score = 1.0 if score is None else float(score)
        best[prediction["label"]] = max(score, best.get(prediction["label"], score))
    return best


def _box_change(first: dict[str, Any], second: dict[str, Any], tol: Tolerance) -> Difference | None:
    a, b = first.get("box"), second.get("box")
    if (a is None) != (b is None):
        change = "gained a box" if a is None else "lost its box"
        return Difference("box", f"'{first['label']}' {change}")
    overlap = _iou(a, b)
    if overlap < tol.box_iou:
        return Difference("box", f"box of '{first['label']}' moved (IoU {overlap:.2f})")
    return None


def _top(predictions: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not predictions:
        return None
    if all(p.get("score") is None for p in predictions):
        return predictions[0]
    return max(predictions, key=lambda p: -math.inf if p.get("score") is None else p["score"])


def _score_delta(first: dict[str, Any], second: dict[str, Any]) -> float | None:
    a, b = first.get("score"), second.get("score")
    return abs(a - b) if a is not None and b is not None else None


def _compare_detections(
    baseline: list[dict[str, Any]], candidate: list[dict[str, Any]], tol: Tolerance
) -> tuple[Difference | None, float | None]:
    """Match detections of the same label, best overlap first, and check every pair."""
    overlaps = {
        (i, j): _iou(expected.get("box"), found.get("box"))
        for i, expected in enumerate(baseline)
        for j, found in enumerate(candidate)
        if expected["label"] == found["label"]
    }
    pairs: dict[int, int] = {}
    taken: set[int] = set()
    for i, j in sorted(overlaps, key=lambda pair: -overlaps[pair]):
        if i not in pairs and j not in taken:
            pairs[i] = j
            taken.add(j)

    differences: list[Difference] = []
    largest: float | None = None
    for i, expected in enumerate(baseline):
        if i not in pairs:
            if _borderline(expected, tol):
                continue
            differences.append(Difference("label", f"detection '{expected['label']}' disappeared"))
            continue
        found = candidate[pairs[i]]
        if overlaps[i, pairs[i]] == 0 and _borderline(expected, tol) and _borderline(found, tol):
            continue  # two objects that do not touch, each barely reported by one run only
        moved = _box_change(expected, found, tol)
        if moved is not None:
            differences.append(moved)
        if overlaps[i, pairs[i]] == 0 and expected.get("box") and found.get("box"):
            continue  # boxes that do not touch are different objects; their scores are unrelated
        delta = _score_delta(expected, found)
        if delta is not None:
            largest = max(largest or 0.0, delta)
            if delta > tol.confidence:
                message = f"score of '{expected['label']}' changed by {delta:.4f}"
                differences.append(Difference("confidence", message, delta))
    differences += [
        Difference("label", f"detection '{found['label']}' appeared")
        for j, found in enumerate(candidate)
        if j not in taken and not _borderline(found, tol)
    ]
    return next(iter(differences), None), largest


def _borderline(prediction: dict[str, Any], tol: Tolerance) -> bool:
    """Whether missing it in the other run can be a score change within the tolerance."""
    score = prediction.get("score")
    if tol.min_score is None or score is None:
        return False
    return bool(score - tol.min_score <= tol.confidence)


def _corners(box: Any) -> tuple[float, float, float, float] | None:
    if isinstance(box, dict):
        try:
            return tuple(float(box[k]) for k in ("xmin", "ymin", "xmax", "ymax"))  # type: ignore[return-value]
        except KeyError:
            return None
    if isinstance(box, (list, tuple)) and len(box) == 4:
        return tuple(float(v) for v in box)  # type: ignore[return-value]
    return None


def _iou(first: Any, second: Any) -> float:
    a, b = _corners(first), _corners(second)
    if a is None or b is None:
        return 1.0 if first == second else 0.0
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / union if union > 0 else float(a == b)


def _compare_arrays(
    baseline: np.ndarray[Any, Any], candidate: np.ndarray[Any, Any], tol: Tolerance
) -> tuple[Difference | None, float | None]:
    if baseline.shape != candidate.shape:
        return Difference("shape", f"{baseline.shape} became {candidate.shape}"), None
    if baseline.size == 0:
        return None, None
    a, b = baseline.astype(np.float64), candidate.astype(np.float64)
    gap = np.abs(a - b)
    delta = float(np.nanmax(gap)) if not np.isnan(gap).all() else math.nan
    if np.allclose(b, a, rtol=tol.relative, atol=tol.absolute, equal_nan=True):
        return None, delta if math.isfinite(delta) else None
    changed = float(
        np.mean(~np.isclose(b, a, rtol=tol.relative, atol=tol.absolute, equal_nan=True))
    )
    finite = delta if math.isfinite(delta) else None
    return (
        Difference("numeric", f"{changed:.1%} of values differ, by up to {delta:.4g}", finite),
        finite,
    )


def _compare_text(baseline: str, candidate: str) -> Difference | None:
    if baseline == candidate:
        return None
    index = next(
        (i for i, (a, b) in enumerate(zip(baseline, candidate, strict=False)) if a != b),
        min(len(baseline), len(candidate)),
    )
    return Difference(
        "text",
        f"text differs from character {index}: "
        f"{baseline[index : index + 24]!r} became {candidate[index : index + 24]!r}",
    )


def _compare_json(a: Any, b: Any, tol: Tolerance, path: str, deltas: list[float]) -> str | None:
    """Describe the first difference, and collect the size of all numeric ones in ``deltas``."""
    numbers = (int, float)
    if (
        isinstance(a, numbers)
        and isinstance(b, numbers)
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        deltas.append(abs(float(a) - float(b)))
        close = math.isclose(a, b, rel_tol=tol.relative, abs_tol=tol.absolute)
        return None if close else f"{path}: {a!r} became {b!r}"
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} became {type(b).__name__}"
    problems: list[str | None] = []
    if isinstance(a, dict):
        if a.keys() != b.keys():
            changed = sorted(map(str, a.keys() ^ b.keys()))
            problems.append(f"{path}: keys changed ({', '.join(changed[:5])})")
        problems += [_compare_json(a[k], b[k], tol, f"{path}.{k}", deltas) for k in a if k in b]
    elif isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} became {len(b)}"
        problems += [
            _compare_json(x, y, tol, f"{path}[{i}]", deltas)
            for i, (x, y) in enumerate(zip(a, b, strict=True))
        ]
    else:
        return None if a == b else f"{path}: {a!r} became {b!r}"
    return next((problem for problem in problems if problem), None)


def _custom(comparator: Comparator, a: Any, b: Any) -> tuple[Difference | None, float | None]:
    """Interpret a user comparator: falsy-equal conventions are documented and strict."""
    verdict = comparator(a, b)
    if verdict is None or verdict is True:
        return None, None
    if isinstance(verdict, Difference):
        return verdict, verdict.delta
    if isinstance(verdict, str):
        return Difference("custom", verdict), None
    if verdict is False or isinstance(verdict, np.bool_):
        return (
            None if bool(verdict) else Difference("custom", "comparator reported a change")
        ), None
    raise ConfigurationError(
        f"The comparator returned {type(verdict).__name__}.",
        hint="Return True or None when outputs match; False, a message, or a Difference when not.",
    )


def _pair(
    baseline: Iterable[Frame], candidate: Iterable[Frame]
) -> Iterator[tuple[Frame | None, Frame | None]]:
    """Merge two runs ordered by sequence number without loading either into memory."""
    left, right = iter(baseline), iter(candidate)
    a, b = next(left, None), next(right, None)
    while a is not None or b is not None:
        if b is None or (a is not None and a.seq < b.seq):
            yield a, None
            a = next(left, None)
        elif a is None or b.seq < a.seq:
            yield None, b
            b = next(right, None)
        else:
            yield a, b
            a, b = next(left, None), next(right, None)


def diff_frames(
    baseline: Iterable[Frame],
    candidate: Iterable[Frame],
    *,
    kind: str,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
    tolerance: Tolerance | None = None,
    comparator: Comparator | None = None,
    on_compared: Callable[[Frame, Frame, Difference | None], None] | None = None,
) -> RegressionReport:
    """Compare two runs and summarize where and how the candidate differs.

    ``on_compared`` is called for every frame that has a baseline output to compare against.
    """
    tol = tolerance or Tolerance()
    if tol.labels_above is not None and (kind != "predictions" or comparator is not None):
        raise ConfigurationError(
            "labels_above works only for predictions, and not together with a comparator."
        )
    if comparator is not None:
        try:
            inspect.signature(comparator).bind(None, None)
        except TypeError:
            raise ConfigurationError(
                "A comparator must accept two arguments: (baseline, candidate)."
            ) from None
        except ValueError:
            pass  # some C functions have no signature to check
    report = RegressionReport(
        baseline=baseline_name,
        candidate=candidate_name,
        compared=0,
        skipped=0,
        divergent=0,
        tolerance=asdict(tol),
    )
    times: tuple[list[float], list[float]] = ([], [])
    previous_diverged, previous_seq = False, -1
    labelled = {"baseline": [0, 0], "candidate": [0, 0]}

    for first, second in _pair(baseline, candidate):
        # Any frame in between that did not diverge, compared or not, ends a range.
        continues, previous, previous_diverged = previous_diverged, previous_seq, False
        # Accuracy is compared on the same frames. Drops are reported on their own.
        answered = all(frame is not None and frame.status != "dropped" for frame in (first, second))
        for frame, durations, side in (
            (first, times[0], "baseline"),
            (second, times[1], "candidate"),
        ):
            if frame is None:
                continue
            if frame.status == "ok" and frame.timing is not None:
                durations.append(frame.timing.processing_ms)
            if frame.label is not None and kind == "predictions" and answered:
                # As in compare(): a failed frame is a wrong answer.
                top = _top(frame.output or []) if frame.status == "ok" else None
                labelled[side][0] += int(top is not None and top["label"] == str(frame.label))
                labelled[side][1] += 1
        report.baseline_dropped += int(first is not None and first.status == "dropped")
        report.candidate_dropped += int(second is not None and second.status == "dropped")
        if first is None or second is None:
            report.skipped += 1
            continue
        if (
            first.record.input_digest is not None
            and second.record.input_digest is not None
            and first.record.input_digest != second.record.input_digest
        ):
            report.input_mismatches += 1

        difference: Difference | None
        delta: float | None = None
        if first.status != "ok":
            both_failed = second.status == first.status and first.status != "dropped"
            report.skipped += int(not both_failed)
            report.compared += int(both_failed)
            continue
        if second.status == "dropped":
            report.skipped += 1  # reported separately; there is no output to compare
            continue
        report.compared += 1
        if second.status != "ok":
            report.new_errors += 1
            reason = second.error.message if second.error else second.status
            difference = Difference("error", f"candidate failed: {reason}")
        elif comparator is not None:
            difference, delta = _custom(comparator, first.output, second.output)
        else:
            difference, delta = compare_outputs(kind, first.output, second.output, tol)

        if delta is not None:
            if kind == "predictions":
                report.max_confidence_delta = max(report.max_confidence_delta or 0.0, delta)
            else:
                report.max_numeric_delta = max(report.max_numeric_delta or 0.0, delta)
        if on_compared is not None:
            on_compared(first, second, difference)
        if difference is None:
            continue
        report.divergent += 1
        previous_diverged, previous_seq = True, first.seq
        ranges = report.divergent_ranges
        if continues and ranges and ranges[-1][1] == previous:
            ranges[-1] = (ranges[-1][0], first.seq)
        elif len(ranges) < MAX_RANGES:
            ranges.append((first.seq, first.seq))
        report.label_changes += int(difference.kind == "label")
        if len(report.divergences) < MAX_REPORTED:
            report.divergences.append(
                Divergence(
                    seq=first.seq,
                    kind=difference.kind,
                    message=difference.message,
                    baseline=_preview(first.output),
                    candidate=_preview(second.output) if second.status == "ok" else None,
                    delta=difference.delta,
                )
            )

    report.first_divergence = report.divergences[0] if report.divergences else None
    if labelled["baseline"][1] and labelled["candidate"][1]:
        report.baseline_accuracy = labelled["baseline"][0] / labelled["baseline"][1]
        report.candidate_accuracy = labelled["candidate"][0] / labelled["candidate"][1]
    report.latency = _compare_latency(times, tol)
    _judge(report)
    return report


def _compare_latency(
    times: tuple[list[float], list[float]], tol: Tolerance
) -> LatencyComparison | None:
    before, after = summarize(times[0]), summarize(times[1])
    if before is None or after is None:
        return None
    return LatencyComparison(
        baseline=before,
        candidate=after,
        median_ratio=after.median / before.median if before.median > 0 else 1.0,
        p95_ratio=after.p95 / before.p95 if before.p95 > 0 else 1.0,
        regression=(
            min(before.count, after.count) >= tol.min_samples
            and after.median > before.median * (1 + tol.latency)
            and after.median - before.median > tol.latency_ms
        ),
    )


def _judge(report: RegressionReport) -> None:
    """Derive a verdict. A changed output is only a regression if it is demonstrably worse."""
    reasons = report.reasons
    worse = False
    if not report.compared:
        reasons.append("no frame has an outcome in both runs, so there was nothing to compare")
    if report.first_divergence is not None:
        reasons.append(
            f"{report.divergent} of {report.compared} outputs differ, first at frame "
            f"{report.first_divergence.seq} ({report.first_divergence.message})"
        )
    if report.new_errors:
        worse = True
        reasons.append(f"{report.new_errors} frames fail only in the candidate")
    if report.latency is not None and report.latency.regression:
        worse = True
        reasons.append(
            f"median processing time grew {report.latency.median_ratio:.2f}x "
            f"({report.latency.baseline.median:.2f} ms to "
            f"{report.latency.candidate.median:.2f} ms)"
        )
    if report.candidate_dropped > report.baseline_dropped:
        worse = True
        reasons.append(
            f"dropped frames rose from {report.baseline_dropped} to {report.candidate_dropped}"
        )
    before, after = report.baseline_accuracy, report.candidate_accuracy
    if before is not None and after is not None and after < before:
        worse = True
        reasons.append(f"accuracy fell from {before:.1%} to {after:.1%}")
    if report.input_mismatches:
        reasons.append(
            f"{report.input_mismatches} inputs were not identical, so the comparison is unreliable"
        )
    if worse:
        report.verdict = "regression"
    elif not report.compared:
        report.verdict = "inconclusive"
    else:
        report.verdict = "changed" if report.divergent else "match"


def _preview(value: Any) -> Any:
    """A small JSON-safe view for reports; full outputs stay in the session."""
    if isinstance(value, AudioChunk):
        return {"samples": len(value.samples), "sample_rate": value.sample_rate}
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, str):
        return value if len(value) <= 500 else value[:500] + "..."
    if isinstance(value, list):
        return to_jsonable(value[:5])
    return to_jsonable(value)


def _same_output_kind(baseline: Session, candidate: Session) -> None:
    if baseline.record.output_kind != candidate.record.output_kind:
        raise ConfigurationError(
            f"Cannot compare {baseline.record.output_kind} with "
            f"{candidate.record.output_kind} outputs."
        )


def diff_sessions(
    baseline: Session,
    candidate: Session,
    *,
    comparator: Comparator | None = None,
    tolerance: Tolerance | None = None,
    **options: Any,
) -> RegressionReport:
    """Compare two recorded sessions, matching frames by sequence number."""
    _same_output_kind(baseline, candidate)
    return diff_frames(
        baseline.frames(),
        candidate.frames(),
        kind=baseline.record.output_kind,
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        tolerance=(tolerance or Tolerance.build(**options)).for_model(baseline.record.model),
        comparator=comparator,
    )
