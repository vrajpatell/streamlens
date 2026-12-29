"""Explain why two runs differ: measure what sets the changed frames apart, then test it.

Everything reported is a count or a measurement. A `Suspicion` is a guess drawn from them, and is
marked as such. An `Experiment` corrects the suspected property and runs the candidate again,
which is the only step here that can tell a cause from a coincidence.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pydantic import BaseModel, Field, computed_field

from streamlens.core.types import PAYLOAD_OF_INPUT, AudioChunk, InputItem
from streamlens.recording.recorder import snapshot_value
from streamlens.replay.divergence import (
    Comparator,
    Difference,
    Tolerance,
    _custom,
    _top,
    compare_outputs,
    diff_frames,
)
from streamlens.utils import echo, run_sync

if TYPE_CHECKING:
    from streamlens.core.processor import StreamDefinition
    from streamlens.recording.session import Frame, Session
    from streamlens.runtime.engine import Executors
    from streamlens.schemas.records import RegressionReport, SessionRecord

#: Inputs read per group. More make the numbers finer, not different.
MAX_GROUP = 200
#: Fewer frames than this in a group say nothing about it.
MIN_GROUP = 8
#: 0 means that a property is equally distributed in both groups, 1 that it separates them fully.
MIN_SEPARATION = 0.6
WINDOW = 10
MAX_TESTS = 3
TEST_FRAMES = 40


class Pattern(BaseModel):
    """Frames that changed in the same way."""

    change: str
    frames: int
    first: int


class ClassShare(BaseModel):
    """How many frames changed among those with the same baseline answer."""

    label: str
    changed: int
    total: int


class Factor(BaseModel):
    """A measured property that differs between the changed and the unchanged frames."""

    name: str
    unit: str
    #: Medians of both groups.
    changed: float
    unchanged: float
    #: The value that tells the groups apart best, and the side on which the changed frames are.
    side: Literal["below", "above"]
    threshold: float
    changed_beyond: int
    changed_total: int
    unchanged_beyond: int
    unchanged_total: int
    separation: float
    #: Medians of the last frames before and the first ones from the first change on.
    before: float | None = None
    after: float | None = None
    #: Sequence number, value, and whether the output changed.
    points: list[tuple[int, float, bool]] = Field(default_factory=list)


class StageChange(BaseModel):
    """Median time of one stage in milliseconds, over the frames both runs completed."""

    stage: str
    baseline_ms: float
    candidate_ms: float


class Setting(BaseModel):
    """A recorded setting, version, or property of the machine that is not the same."""

    name: str
    baseline: Any = None
    candidate: Any = None


class Experiment(BaseModel):
    """The candidate, run again on inputs in which only the suspected property was changed."""

    adjustment: str
    #: Changed frames that gave the recorded candidate output again without any adjustment.
    reproduced: int
    reproduced_total: int
    #: Changed frames that no longer differ from the baseline after the adjustment.
    restored: int
    restored_total: int
    #: Unchanged frames that do differ after the opposite adjustment.
    provoked: int
    provoked_total: int
    outcome: Literal["supported", "partly supported", "not supported", "inconclusive"]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def summary(self) -> str:
        """What was done and seen, in words."""
        if self.outcome == "inconclusive":
            return (
                f"Only {self.reproduced} of {self.reproduced_total} changed "
                "frames gave their recorded output again. The model depends on earlier frames or "
                "on chance, or it is not the recorded version."
            )
        return (
            f"With {self.adjustment}, {self.restored} of {self.restored_total} changed frames "
            "agree with the baseline again. With the opposite adjustment, "
            f"{self.provoked} of {self.provoked_total} unchanged frames stop agreeing."
        )


class Suspicion(BaseModel):
    """A possible cause. Not proven unless its experiment supports it."""

    title: str
    basis: str
    next_step: str
    factor: str | None = None
    #: Whether an experiment can adjust the property.
    testable: bool = False
    experiment: Experiment | None = None


class Investigation(BaseModel):
    """What is known about a difference between two runs, and what is only suspected."""

    baseline: str
    candidate: str
    verdict: Literal["match", "changed", "regression", "inconclusive"]
    compared: int
    divergent: int
    first_divergence: int | None = None
    #: If set, only labels with a score above this were compared.
    labels_above: float | None = None
    reasons: list[str] = Field(default_factory=list)
    #: Most likely first.
    suspicions: list[Suspicion] = Field(default_factory=list)
    patterns: list[Pattern] = Field(default_factory=list)
    classes: list[ClassShare] = Field(default_factory=list)
    factors: list[Factor] = Field(default_factory=list)
    stages: list[StageChange] = Field(default_factory=list)
    settings: list[Setting] = Field(default_factory=list)
    #: One frame per pattern, enough to reproduce each of them.
    examples: list[int] = Field(default_factory=list)
    #: What could not be examined, and how to read the results.
    limits: list[str] = Field(default_factory=list)

    def show(self) -> None:
        """Print a readable summary."""
        from streamlens.evaluation.report import investigation_text

        echo(investigation_text(self))

    def to_markdown(self) -> str:
        from streamlens.evaluation.report import investigation_markdown

        return investigation_markdown(self)

    def save(self, path: str | Path) -> Path:
        """Write ``.md`` or ``.json`` depending on the suffix."""
        from streamlens.evaluation.report import write_report

        return write_report(path, self.to_markdown, self.model_dump(mode="json"))


# -- measured properties -------------------------------------------------------------------


@dataclass(frozen=True)
class _Property:
    #: How to call inputs with a low and a high value.
    low: str
    high: str
    advice: str
    unit: str = ""
    #: Move a value from the typical level of one group to that of the other, and say how.
    adjust: Callable[[Any, float, float], Any] | None = None
    describe: Callable[[float, float], str] | None = None


def _pixels(image: Any, changed: Any) -> Any:
    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        changed = np.clip(np.rint(changed), limits.min, limits.max)
    return changed.astype(image.dtype)


def _light(image: Any, source: float, target: float) -> Any:
    return _pixels(image, image.astype(np.float64) * (target / source))


def _contrast(image: Any, source: float, target: float) -> Any:
    values = image.astype(np.float64)
    center = values.mean(axis=(0, 1), keepdims=True)
    return _pixels(image, center + (values - center) * (target / source))


def _gain(chunk: AudioChunk, source: float, target: float) -> AudioChunk:
    gain = 10 ** ((target - source) / 20)
    return AudioChunk(np.clip(chunk.samples * gain, -1, 1).astype(np.float32), chunk.sample_rate)


_THRESHOLDS = "Look for a fixed threshold or normalization constant in the candidate."
PROPERTIES = {
    "brightness": _Property(
        "dark images", "bright images", _THRESHOLDS,
        adjust=_light, describe=lambda a, b: f"pixel values times {b / a:.2f}",
    ),
    "contrast": _Property(
        "images with little contrast", "images with much contrast", _THRESHOLDS,
        adjust=_contrast, describe=lambda a, b: f"contrast times {b / a:.2f}",
    ),
    "sharpness": _Property(
        "blurred or plain images", "detailed or noisy images",
        "Compare how both versions resize, filter, and decode images.",
    ),
    "image size": _Property(
        "small images", "large images", "Compare how both versions resize and crop.", " pixels"
    ),
    "loudness": _Property(
        "quiet audio", "loud audio",
        "Look for a fixed silence threshold or a changed gain in the candidate.", " dB",
        adjust=_gain, describe=lambda a, b: f"volume changed by {b - a:+.1f} dB",
    ),
    "clipped samples": _Property(
        "audio without clipping", "clipped audio", "Compare gain and normalization.", " %"
    ),
    "duration": _Property(
        "short audio", "long audio", "Compare padding, truncation, and window lengths.", " s"
    ),
    "sample rate": _Property(
        "audio with a low sample rate", "audio with a high sample rate",
        "Compare the sample rates both versions expect, and how they convert.", " Hz",
    ),
    "text length": _Property(
        "short texts", "long texts", "Compare truncation and length limits.", " characters"
    ),
    "non-ASCII characters": _Property(
        "texts in plain ASCII", "texts with non-ASCII characters",
        "Compare tokenizers and text normalization.", " %",
    ),
    "mean value": _Property("tensors with low values", "tensors with high values", _THRESHOLDS),
    "spread of values": _Property(
        "tensors with similar values", "tensors with widely spread values", _THRESHOLDS
    ),
    "baseline score": _Property(
        "inputs on which the baseline was unsure", "inputs on which the baseline was sure",
        "Label some of these frames to find out which version is right.",
    ),
}  # fmt: skip


def measure(value: Any, kind: str) -> dict[str, float]:
    """Properties of one decoded input that commonly upset a model."""
    found: dict[str, float] = {}
    if kind == "image" and isinstance(value, np.ndarray) and value.ndim in (2, 3) and value.size:
        height, width = value.shape[:2]
        step = max(1, max(height, width) // 256)
        small = value[::step, ::step].astype(np.float64)
        if small.ndim == 3:
            small = small[..., :3].mean(axis=2)
        mean, spread = float(small.mean()), float(small.std())
        found = {"brightness": mean, "image size": height * width}
        if mean > 0:
            # Relative to the mean, so that less light alone does not count as less contrast.
            found["contrast"] = spread / mean
        if spread > 0 and min(small.shape) > 1:
            edges = np.abs(np.diff(small, axis=0)).mean() + np.abs(np.diff(small, axis=1)).mean()
            found["sharpness"] = float(edges) / spread
    elif isinstance(value, AudioChunk) and len(value.samples):
        samples = value.samples.astype(np.float64)
        found = {
            "loudness": 20 * float(np.log10(max(np.sqrt(np.mean(samples**2)), 1e-6))),
            "clipped samples": 100 * float(np.mean(np.abs(samples) >= 0.999)),
            "duration": value.duration,
            "sample rate": value.sample_rate,
        }
    elif isinstance(value, str):
        found = {"text length": len(value)}
        if value:
            found["non-ASCII characters"] = 100 * sum(ord(c) > 127 for c in value) / len(value)
    elif isinstance(value, np.ndarray) and value.size and np.issubdtype(value.dtype, np.number):
        numbers = np.abs(value) if np.iscomplexobj(value) else value
        found = {"mean value": float(numbers.mean()), "spread of values": float(numbers.std())}
    elif isinstance(value, Mapping):
        found = {
            f"field '{key}'": float(item)
            for key, item in list(value.items())[:50]
            if isinstance(item, (int, float))
        }
    elif isinstance(value, (int, float)):
        found = {"value": float(value)}
    return {name: number for name, number in found.items() if np.isfinite(number)}


def _property(name: str) -> _Property:
    return PROPERTIES.get(name) or _Property(
        f"inputs with a low {name}", f"inputs with a high {name}",
        "Compare how both versions scale and use this value.",
    )  # fmt: skip


# -- comparing the changed with the unchanged frames ---------------------------------------


@dataclass
class _Evidence:
    """What one pass over both runs collects. Holds numbers, not payloads."""

    changed: dict[int, str] = field(default_factory=dict)
    unchanged: list[int] = field(default_factory=list)
    scores: dict[int, float] = field(default_factory=dict)
    patterns: Counter[str] = field(default_factory=Counter)
    first: dict[str, int] = field(default_factory=dict)
    answers: Counter[str] = field(default_factory=Counter)
    changed_answers: Counter[str] = field(default_factory=Counter)
    stages: dict[str, tuple[list[float], list[float]]] = field(default_factory=dict)

    def add(self, before: Frame, after: Frame, difference: Difference | None, kind: str) -> None:
        top = _top(before.output or []) if kind == "predictions" else None
        if top is not None:
            self.answers[top["label"]] += 1
            if top.get("score") is not None:
                self.scores[before.seq] = float(top["score"])
        if before.timing is not None and after.timing is not None and after.status == "ok":
            for index, timing in enumerate((before.timing, after.timing)):
                times = {
                    "preprocessing": timing.preprocess_ms,
                    "inference": timing.inference_ms,
                    "postprocessing": timing.postprocess_ms,
                    **{f"stage '{name}'": value for name, value in timing.stages.items()},
                }
                for name, value in times.items():
                    self.stages.setdefault(name, ([], []))[index].append(value)
        if difference is None:
            self.unchanged.append(before.seq)
            return
        self.changed[before.seq] = difference.kind
        if top is not None:
            self.changed_answers[top["label"]] += 1
        change = _GENERAL.get(difference.kind, difference.message)
        self.patterns[change] += 1
        self.first.setdefault(change, before.seq)


#: Messages of these kinds contain numbers, so no two frames would have the same one.
_GENERAL = {
    "confidence": "the score changed",
    "box": "a box moved",
    "numeric": "the values differ",
    "value": "the value differs",
    "text": "the text differs",
    "shape": "the shape differs",
}


def _spread(items: Sequence[int], count: int) -> list[int]:
    """At most ``count`` items, evenly distributed and always the same ones."""
    if len(items) <= count:
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, count).round().astype(int)]


def _factor(name: str, values: dict[int, float], evidence: _Evidence, first: int) -> Factor | None:
    """Describe a property if it separates the two groups clearly enough."""
    points = sorted(values.items())
    a = np.sort([v for seq, v in points if seq in evidence.changed])
    b = np.sort([v for seq, v in points if seq not in evidence.changed])
    if min(len(a), len(b)) < MIN_GROUP:
        return None
    # The share of pairs in which the changed frame has the higher value; ties count half.
    higher = float(np.mean(np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")))
    above = higher / (2 * len(b))
    separation = abs(2 * above - 1)
    # Three standard errors keep small groups from looking different by chance.
    noise = 2 * float(np.sqrt((len(a) + len(b) + 1) / (12 * len(a) * len(b))))
    if separation < max(MIN_SEPARATION, 3 * noise):
        return None
    side: Literal["below", "above"] = "above" if above > 0.5 else "below"
    distinct = np.unique(np.concatenate([a, b]))
    cuts = (distinct[1:] + distinct[:-1]) / 2

    def beyond(group: Any) -> Any:
        lower = np.searchsorted(group, cuts, "left")
        return len(group) - lower if side == "above" else lower

    best = int(np.argmax(beyond(a) / len(a) - beyond(b) / len(b)))
    earlier = [v for seq, v in points if seq < first and seq not in evidence.changed][-WINDOW:]
    later = [v for seq, v in points if seq in evidence.changed][:WINDOW]
    return Factor(
        name=name,
        unit=_property(name).unit,
        changed=float(np.median(a)),
        unchanged=float(np.median(b)),
        side=side,
        threshold=float(cuts[best]),
        changed_beyond=int(beyond(a)[best]),
        changed_total=len(a),
        unchanged_beyond=int(beyond(b)[best]),
        unchanged_total=len(b),
        separation=separation,
        before=float(np.median(earlier)) if len(earlier) == WINDOW else None,
        after=float(np.median(later)) if len(later) == WINDOW else None,
        points=[(seq, value, seq in evidence.changed) for seq, value in points],
    )


def _basis(factor: Factor, first: int) -> str:
    unit = factor.unit
    text = (
        f"{factor.name.capitalize()} is {factor.side} {factor.threshold:.4g}{unit} in "
        f"{factor.changed_beyond} of {factor.changed_total} changed frames, and in "
        f"{factor.unchanged_beyond} of {factor.unchanged_total} unchanged ones."
    )
    before, after = factor.before, factor.after
    if (
        before is not None
        and after is not None
        and (before > factor.threshold) != (after > factor.threshold)
    ):
        text += (
            f" It went from {before:.4g} to {after:.4g}{unit} at frame {first}, by the medians "
            f"of the {WINDOW} frames before and after."
        )
    return text


def _suspect(factor: Factor, first: int, output_kind: str) -> Suspicion:
    known = _property(factor.name)
    inputs = known.high if factor.side == "above" else known.low
    # Adjusting the input also changes an image or sound made from it, so nothing would match.
    comparable = output_kind not in ("image", "audio", "tensor")
    levels = abs(factor.changed), abs(factor.unchanged)
    return Suspicion(
        title=f"The candidate treats {inputs} differently",
        basis=_basis(factor, first),
        next_step=known.advice,
        factor=factor.name,
        testable=known.adjust is not None and comparable and min(levels) > 0,
    )


def _class_suspicion(evidence: _Evidence) -> Suspicion | None:
    """One answer of the baseline that nearly always changes, while the others rarely do."""
    changed, total = evidence.changed_answers, evidence.answers
    for label, count in changed.most_common(1):
        rest_changed, rest = changed.total() - count, total.total() - total[label]
        if (
            count >= MIN_GROUP
            and rest >= MIN_GROUP
            and count / total[label] >= 0.8
            and rest_changed / rest <= 0.2
        ):
            return Suspicion(
                title=f"The candidate has a problem with '{label}'",
                basis=f"{count} of {total[label]} frames that the baseline calls '{label}' "
                f"changed, and {rest_changed} of {rest} others.",
                next_step="Compare the label lists of both versions, and the training data for "
                "this label.",
            )
    return None


def _flatten(value: Any, path: str) -> Iterator[tuple[str, Any]]:
    if isinstance(value, Mapping) and value:
        for key, item in value.items():
            yield from _flatten(item, f"{path}.{key}" if path else str(key))
    else:
        yield path, value


def _settings(before: SessionRecord, after: SessionRecord) -> list[Setting]:
    def recorded(record: SessionRecord) -> dict[str, Any]:
        names = ("stream", "model", "preprocessing", "config", "environment", "seed")
        return dict(_flatten({name: getattr(record, name) for name in names}, ""))

    first, second = recorded(before), recorded(after)
    return [
        Setting(name=name, baseline=_short(first.get(name)), candidate=_short(second.get(name)))
        for name in dict.fromkeys((*first, *second))
        if first.get(name) != second.get(name)
    ][:50]


def _short(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = str(value)
    return text if len(text) <= 200 else text[:200] + "..."


def _slower(evidence: _Evidence) -> tuple[list[StageChange], Suspicion | None]:
    changes = [
        StageChange(
            stage=name,
            baseline_ms=float(np.median(before)) if before else 0.0,
            candidate_ms=float(np.median(after)) if after else 0.0,
        )
        for name, (before, after) in evidence.stages.items()
    ]
    changes.sort(key=lambda c: c.baseline_ms - c.candidate_ms)
    if not changes or changes[0].candidate_ms <= changes[0].baseline_ms:
        return changes, None
    worst = changes[0]
    return changes, Suspicion(
        title=f"The extra time is spent in {worst.stage}",
        basis=f"Its median grew from {worst.baseline_ms:.2f} to {worst.candidate_ms:.2f} ms, "
        "more than that of any other stage.",
        next_step="Confirm it with `streamlens benchmark`, then profile this stage.",
    )


def _analyse(
    session: Session,
    frames: Callable[[], Iterator[Frame]],
    name: str,
    record: SessionRecord | None,
    start: int | None,
    end: int | None,
    tolerance: Tolerance,
    comparator: Comparator | None,
) -> tuple[Investigation, _Evidence]:
    kind = session.record.output_kind
    evidence = _Evidence()
    report = diff_frames(
        session.frames(start=start, end=end),
        frames(),
        kind=kind,
        baseline_name=session.name,
        candidate_name=name,
        tolerance=tolerance,
        comparator=comparator,
        on_compared=lambda a, b, difference: evidence.add(a, b, difference, kind),
    )
    first = report.first_divergence.seq if report.first_divergence else None
    patterns = [
        Pattern(change=change, frames=count, first=evidence.first[change])
        for change, count in evidence.patterns.most_common(10)
    ]
    result = Investigation(
        baseline=session.name,
        candidate=name,
        verdict=report.verdict,
        compared=report.compared,
        divergent=report.divergent,
        first_divergence=first,
        labels_above=tolerance.labels_above,
        reasons=report.reasons,
        patterns=patterns,
        examples=sorted({p.first for p in patterns[:5]}),
        settings=_settings(session.record, record) if record is not None else [],
    )
    if first is not None:
        ranked = sorted(evidence.changed_answers, key=lambda a: -_share(evidence, a))
        result.classes = [
            ClassShare(
                label=label, changed=evidence.changed_answers[label], total=evidence.answers[label]
            )
            for label in ranked[:10]
        ]
        _explain(session, report, evidence, result, first)
    if report.latency is not None and report.latency.regression:
        result.stages, slower = _slower(evidence)
        if slower is not None:
            result.suspicions.append(slower)
    if report.input_mismatches:
        result.limits.insert(0, "The two runs did not see the same inputs; see the reasons.")
    return result, evidence


def _share(evidence: _Evidence, label: str) -> float:
    return evidence.changed_answers[label] / evidence.answers[label]


def _explain(
    session: Session,
    report: RegressionReport,
    evidence: _Evidence,
    result: Investigation,
    first: int,
) -> None:
    """Look for properties that only the changed frames have."""
    limits = result.limits
    changed, unchanged = list(evidence.changed), evidence.unchanged
    if result.labels_above is None and {"confidence", "box"} & set(evidence.changed.values()):
        limits.append(
            "Changed scores and boxes count too. To leave them out, compare only labels above a "
            "score: labels_above in Python, --labels-above on the command line, or 'What to "
            "compare' in the dashboard."
        )
    if min(len(changed), len(unchanged)) < MIN_GROUP:
        limits.append(
            f"{len(changed)} frames changed and {len(unchanged)} did not. At least {MIN_GROUP} of "
            "each are needed to see what sets them apart."
        )
        return
    # The frames around the first change are always read, for the values before and after it.
    chosen = {
        *_spread(changed, MAX_GROUP), *changed[:WINDOW],
        *_spread(unchanged, MAX_GROUP), *[seq for seq in unchanged if seq < first][-WINDOW:],
    }  # fmt: skip
    values: dict[str, dict[int, float]] = {
        "baseline score": {seq: evidence.scores[seq] for seq in chosen if seq in evidence.scores}
    }
    if session.record.inputs_recorded:
        family = PAYLOAD_OF_INPUT.get(session.record.input_kind, "json")
        for seq in sorted(chosen):
            for name, number in measure(session.frame(seq).input, family).items():
                values.setdefault(name, {})[seq] = number
        if len(chosen) < len(changed) + len(unchanged):
            limits.append(
                f"Inputs were measured on {len(chosen)} of {len(changed) + len(unchanged)} "
                "frames, evenly spread."
            )
    else:
        limits.append("The inputs were not recorded, so their properties are unknown.")

    found = [_factor(name, numbers, evidence, first) for name, numbers in values.items()]
    result.factors = sorted(filter(None, found), key=lambda f: -f.separation)
    by_class = _class_suspicion(evidence)
    result.suspicions = [
        *([by_class] if by_class else []),
        *(_suspect(f, first, session.record.output_kind) for f in result.factors),
    ]
    packages = [s for s in result.settings if s.name.startswith("environment.packages.")]
    same_model = not any(s.name.startswith(("model.", "stream")) for s in result.settings)
    if packages and same_model:
        result.suspicions.append(
            Suspicion(
                title="Another package version, not the model",
                basis="The recorded model is the same, but these differ: "
                + ", ".join(f"{s.name.rpartition('.')[2]} {s.baseline} and {s.candidate}"
                            for s in packages[:5]) + ".",
                next_step="Replay the candidate with the baseline's package versions.",
            )
        )  # fmt: skip
    if not result.suspicions:
        limits.append(
            "Nothing that was measured sets the changed frames apart. Compare the two versions "
            "of the code, starting with the example frames."
        )
    elif result.factors and len(report.divergent_ranges) == 1:
        limits.append(
            f"The changed frames follow one another, so anything else that changed at frame "
            f"{first} would fit as well. An experiment can tell."
        )


# -- experiments ---------------------------------------------------------------------------


async def _experiment(
    session: Session,
    definition: StreamDefinition,
    factor: Factor,
    evidence: _Evidence,
    recorded: Mapping[int, Frame],
    change: Callable[[Frame, Frame], str | None],
    executors: Executors | None,
) -> Experiment:
    """Correct a property in the changed frames, and spoil it in the unchanged ones."""
    from streamlens.replay.engine import MemoryRecorder, _replay_config
    from streamlens.runtime.engine import StreamSession

    known = PROPERTIES[factor.name]
    assert known.adjust is not None and known.describe is not None
    adjust = known.adjust

    async def run(seqs: Sequence[int], levels: tuple[float, float] | None) -> dict[int, Frame]:
        async def inputs() -> AsyncIterator[InputItem]:
            for seq in seqs:
                frame = await asyncio.to_thread(session.frame, seq)
                value = snapshot_value(frame.input)
                if levels is not None:
                    value = adjust(value, *levels)
                item = InputItem(value, frame.record.timestamp, frame.label, None, {"seq": seq})
                yield item

        memory = MemoryRecorder()
        config = _replay_config(session, {})
        async with StreamSession(
            definition, config=config, sinks=[memory], executors=executors
        ) as active:
            await active.run(inputs())
        return {frame.seq: frame for frame in memory.frames}

    changed = _spread(list(evidence.changed), TEST_FRAMES)
    unchanged = _spread(evidence.unchanged, TEST_FRAMES)
    # Wrong answers are what matters when there are any; otherwise every difference counts.
    wrong = {"label", "error"}
    any_difference = not wrong & set(evidence.changed.values())

    def differs(expected: Frame, found: Frame | None) -> bool:
        if found is None:
            return True
        kind = change(expected, found)
        return kind is not None if any_difference else kind in wrong

    plain = await run(changed, None)
    better = await run(changed, (factor.changed, factor.unchanged))
    worse = await run(unchanged, (factor.unchanged, factor.changed))
    original = {seq: session.frame(seq) for seq in (*changed, *unchanged)}
    reproduced = sum(seq in plain and change(recorded[seq], plain[seq]) is None for seq in changed)
    restored = sum(not differs(original[seq], better.get(seq)) for seq in changed)
    provoked = sum(differs(original[seq], worse.get(seq)) for seq in unchanged)

    shares = restored / len(changed), provoked / len(unchanged)
    outcome: Literal["supported", "partly supported", "not supported", "inconclusive"]
    if reproduced < 0.9 * len(changed):
        outcome = "inconclusive"
    elif min(shares) >= 0.8:
        outcome = "supported"
    else:
        outcome = "not supported" if max(shares) <= 0.2 else "partly supported"
    return Experiment(
        adjustment=known.describe(factor.changed, factor.unchanged),
        reproduced=reproduced,
        reproduced_total=len(changed),
        restored=restored,
        restored_total=len(changed),
        provoked=provoked,
        provoked_total=len(unchanged),
        outcome=outcome,
    )


async def study(
    session: Session,
    frames: Callable[[], Iterator[Frame]],
    *,
    name: str,
    record: SessionRecord | None = None,
    model: StreamDefinition | None = None,
    start: int | None = None,
    end: int | None = None,
    tolerance: Tolerance | None = None,
    comparator: Comparator | None = None,
    executors: Executors | None = None,
) -> Investigation:
    """Analyse two runs and, given the candidate as ``model``, test the suspected causes."""
    tol = (tolerance or Tolerance()).for_model(session.record.model)
    result, evidence = await asyncio.to_thread(
        _analyse, session, frames, name, record, start, end, tol, comparator
    )
    testable = [s for s in result.suspicions if s.testable][:MAX_TESTS]
    if model is None or not testable:
        return result

    kind = session.record.output_kind

    def change(expected: Frame, found: Frame) -> str | None:
        if "ok" not in (expected.status, found.status):
            return None if expected.status == found.status else "error"
        if expected.status != found.status:
            return "error"
        if comparator is not None:
            difference, _ = _custom(comparator, expected.output, found.output)
        else:
            difference, _ = compare_outputs(kind, expected.output, found.output, tol)
        return difference.kind if difference else None

    wanted = set(_spread(list(evidence.changed), TEST_FRAMES))
    recorded = await asyncio.to_thread(lambda: {f.seq: f for f in frames() if f.seq in wanted})
    factors = {factor.name: factor for factor in result.factors}
    for suspicion in testable:
        assert suspicion.factor is not None
        suspicion.experiment = await _experiment(
            session, model, factors[suspicion.factor], evidence, recorded, change, executors
        )
    order = {"supported": 0, "partly supported": 1, "not supported": 3}
    result.suspicions.sort(key=lambda s: order.get(s.experiment.outcome, 2) if s.experiment else 2)
    if any(s.experiment and s.experiment.outcome == "supported" for s in testable):
        result.limits = [text for text in result.limits if "An experiment can tell" not in text]
    return result


async def ainvestigate(
    baseline: Session,
    candidate: Session,
    *,
    model: Any = None,
    preprocess: Any = None,
    tolerance: Tolerance | None = None,
    comparator: Comparator | None = None,
    executors: Executors | None = None,
) -> Investigation:
    """Asynchronous `investigate`."""
    from streamlens.replay.divergence import _same_output_kind
    from streamlens.replay.engine import replay_definition

    _same_output_kind(baseline, candidate)
    definition = None
    if model is not None:
        baseline.inputs()  # explains why there are none, if so
        definition = replay_definition(baseline, model, preprocess)
    return await study(
        baseline,
        candidate.frames,
        name=candidate.name,
        record=candidate.record,
        model=definition,
        tolerance=tolerance,
        comparator=comparator,
        executors=executors,
    )


def investigate(baseline: Session, candidate: Session, **options: Any) -> Investigation:
    """Look for the reason why ``candidate`` differs from ``baseline``.

    Both must come from the same inputs. Pass the candidate's function as ``model`` to test each
    suspected cause: StreamLens then corrects the property, such as the brightness, and checks
    whether the baseline's answers come back. ``preprocess``, ``tolerance``, and ``comparator``
    work as in `Session.replay`.
    """
    return run_sync(ainvestigate(baseline, candidate, **options))


__all__ = ["Investigation", "ainvestigate", "investigate"]
