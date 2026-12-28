from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from streamlens.config import RuntimeConfig
from streamlens.core.types import InputItem
from streamlens.errors import ConfigurationError
from streamlens.inputs import IterableSource, resolve_source, supports_source
from streamlens.inputs.base import iterate
from streamlens.profiling.environment import capture_environment
from streamlens.profiling.metrics import MetricsCollector
from streamlens.profiling.resources import ResourceSampler
from streamlens.profiling.stats import summarize
from streamlens.recording.recorder import snapshot_value
from streamlens.recording.session import Frame, Session, load_session
from streamlens.recording.store import Store
from streamlens.replay.divergence import Comparator, Tolerance, diff_frames
from streamlens.replay.engine import MemoryRecorder
from streamlens.runtime.engine import Executors, StreamSession
from streamlens.schemas.records import RegressionReport, ResourceUsage, Summary
from streamlens.utils import echo, run_sync, utc_now


class ModelResult(BaseModel):
    """Measurements of one model over all trials."""

    name: str
    frames: int
    errors: int
    #: Per-item processing time in milliseconds, without queueing.
    latency: Summary | None
    #: Items per second over the measured trials.
    throughput: float
    resources: ResourceUsage
    #: Share of correct top predictions. ``None`` without ground-truth labels.
    accuracy: float | None = None
    labelled: int = 0


class ComparisonReport(BaseModel):
    """Results of `compare`. The first model is the baseline."""

    created_at: str
    baseline: str
    inputs: int
    warmup: int
    trials: int
    models: dict[str, ModelResult]
    regressions: dict[str, RegressionReport]
    environment: dict[str, Any] = Field(default_factory=dict)

    def show(self) -> None:
        """Print a readable summary."""
        from streamlens.evaluation.report import comparison_text

        echo(comparison_text(self))

    def to_markdown(self) -> str:
        from streamlens.evaluation.report import comparison_markdown

        return comparison_markdown(self)

    def save(self, path: str | Path) -> Path:
        """Write ``.md`` or ``.json`` depending on the suffix."""
        target = Path(path)
        if target.suffix == ".md":
            content = self.to_markdown()
        elif target.suffix == ".json":
            content = json.dumps(self.model_dump(mode="json"), indent=2)
        else:
            raise ConfigurationError(
                f"Unsupported report type '{target.suffix}'.", hint="Use a .md or .json path."
            )
        target.write_text(content, encoding="utf-8")
        return target


def compare(models: Mapping[str, Any], dataset: Any, **options: Any) -> ComparisonReport:
    """Run several models on the same inputs and compare outputs, speed, and accuracy.

    ``dataset`` is a recorded `Session`, an input source, or an iterable of
    inputs, ``(input, label)`` pairs, or mappings. See `acompare` for all options.
    """
    return run_sync(acompare(models, dataset, **options))


async def acompare(
    models: Mapping[str, Any],
    dataset: Any,
    *,
    input: str | None = None,
    output: str | None = None,
    input_key: str = "input",
    label_key: str = "label",
    limit: int | None = None,
    warmup: int = 3,
    trials: int = 1,
    tolerance: Tolerance | None = None,
    comparator: Comparator | None = None,
    store: Store | None = None,
    **config: Any,
) -> ComparisonReport:
    """Asynchronous `compare`.

    ``warmup`` items run first and are not measured. With several ``trials`` the models take
    turns, so slow drift such as thermal throttling affects them equally; outputs are compared
    on the first trial.
    """
    from streamlens.core.app import definition_of

    if len(models) < 1:
        raise ConfigurationError(
            "compare() needs at least one model.",
            hint='compare(models={"baseline": f, "candidate": g}, dataset=inputs)',
        )
    if trials < 1 or warmup < 0:
        raise ConfigurationError("trials must be at least 1 and warmup must not be negative.")
    if isinstance(dataset, str) and not dataset.startswith("synthetic"):
        dataset = load_session(dataset, store=store)
    declared = [getattr(model, "__streamlens__", None) for model in models.values()]
    output = output or (
        dataset.record.output_kind
        if isinstance(dataset, Session)
        # Undecorated candidates are compared under the declaration of a decorated baseline.
        else next((d.output for d in declared if d is not None), None)
    )
    kind = input or (
        dataset.record.input_kind
        if isinstance(dataset, Session)
        else dataset.kind
        if supports_source(dataset)
        else next((d.input for d in declared if d is not None), None)
    )
    definitions = {
        name: definition_of(model, input=kind, output=output, default_input="json", name=name)
        for name, model in models.items()
    }
    outputs = {definition.output for definition in definitions.values()}
    if len(outputs) > 1:
        raise ConfigurationError(
            f"The models return different kinds: {', '.join(sorted(outputs))}.",
            hint="Compare models with the same output, or pass output=... to override it.",
        )
    output_kind = outputs.pop()
    input_kind = next(iter(definitions.values())).input
    items = await _materialize(dataset, input_kind, input_key, label_key, limit)
    runtime = RuntimeConfig.build(RuntimeConfig.build(backpressure="block", queue_size=1), **config)

    executors = Executors()
    collected: dict[str, list[list[Frame]]] = {name: [] for name in definitions}
    elapsed = dict.fromkeys(definitions, 0.0)
    usage: dict[str, ResourceUsage] = {}
    try:
        for definition in definitions.values():
            if warmup:
                await _run(definition, items[:warmup], runtime, executors)
        for _ in range(trials):
            for name, definition in definitions.items():
                with ResourceSampler() as sampler:
                    frames, seconds = await _run(definition, items, runtime, executors)
                    current = sampler.overall()
                collected[name].append(frames)
                elapsed[name] += seconds
                usage[name] = _merge_usage(usage.get(name), current)
    finally:
        executors.shutdown(wait=False)

    names = list(definitions)
    baseline = names[0]
    results = {
        name: _summarize_model(name, collected[name], elapsed[name], usage[name], output_kind)
        for name in names
    }
    regressions = {
        name: diff_frames(
            collected[baseline][0],
            collected[name][0],
            kind=output_kind,
            baseline_name=baseline,
            candidate_name=name,
            tolerance=tolerance,
            comparator=comparator,
        )
        for name in names[1:]
    }
    return ComparisonReport(
        created_at=utc_now(),
        baseline=baseline,
        inputs=len(items),
        warmup=min(warmup, len(items)),
        trials=trials,
        models=results,
        regressions=regressions,
        environment=capture_environment(),
    )


async def _materialize(
    dataset: Any, kind: str, input_key: str, label_key: str, limit: int | None
) -> list[InputItem]:
    """Load the inputs once so every model sees exactly the same values."""
    if isinstance(dataset, Session):
        source: Any = dataset.inputs()
    elif supports_source(dataset) or isinstance(dataset, str):
        source = resolve_source(dataset, kind=kind)
    elif isinstance(dataset, Iterable) or hasattr(dataset, "__aiter__"):
        source = IterableSource(dataset, kind=kind)
    else:
        raise ConfigurationError(
            f"{type(dataset).__name__} is not a dataset.",
            hint="Pass a recorded session, an input source, or an iterable of examples.",
        )
    items: list[InputItem] = []
    if limit is None or limit > 0:
        async with aclosing(iterate(source)) as stream:
            async for item in stream:
                items.append(_example(item, input_key, label_key))
                if len(items) == limit:  # before asking for another one, which may be costly
                    break
    if not items:
        raise ConfigurationError("The dataset is empty.")
    return items


def _example(item: InputItem, input_key: str, label_key: str) -> InputItem:
    value = item.value
    if isinstance(value, Mapping) and input_key in value:
        label = value.get(label_key)
        return InputItem(value[input_key], item.timestamp, item.label or label, None, item.meta)
    if isinstance(value, tuple) and len(value) == 2:
        return InputItem(value[0], item.timestamp, value[1], None, item.meta)
    return item


async def _run(
    definition: Any, items: list[InputItem], config: RuntimeConfig, executors: Executors
) -> tuple[list[Frame], float]:
    memory, metrics = MemoryRecorder(), MetricsCollector()
    session = StreamSession(definition, config=config, sinks=[metrics, memory], executors=executors)
    # Each run gets its own copies: a model may modify its input in place.
    fresh: Iterator[InputItem] = (replace(i, value=snapshot_value(i.value)) for i in items)
    source = IterableSource(fresh, kind=definition.input)
    source.in_memory = True
    async with session:
        await session.run(iterate(source))
        seconds = session.elapsed
    return memory.ordered(), seconds


def _merge_usage(previous: ResourceUsage | None, current: ResourceUsage) -> ResourceUsage:
    if previous is None:
        return current
    peaks = [p for p in (previous.peak_memory_mb, current.peak_memory_mb) if p is not None]
    return current.model_copy(update={"peak_memory_mb": max(peaks, default=None)})


def _summarize_model(
    name: str, trials: list[list[Frame]], seconds: float, usage: ResourceUsage, kind: str
) -> ModelResult:
    from streamlens.replay.divergence import _top

    ok = [frame for frames in trials for frame in frames if frame.status == "ok"]
    total = sum(len(frames) for frames in trials)
    correct = labelled = 0
    for frame in trials[0]:
        if frame.label is None:
            continue
        # A failed frame is a wrong answer; leaving it out would flatter an unstable model.
        if kind == "predictions":
            top = _top(frame.output or []) if frame.status == "ok" else None
            labelled += 1
            correct += int(top is not None and top["label"] == str(frame.label))
        elif kind == "json" and (frame.status != "ok" or isinstance(frame.output, (str, int))):
            labelled += 1
            correct += int(frame.status == "ok" and frame.output == frame.label)
    return ModelResult(
        name=name,
        frames=total,
        errors=total - len(ok),
        latency=summarize(f.timing.processing_ms for f in ok if f.timing is not None),
        throughput=len(ok) / seconds if seconds > 0 else 0.0,
        resources=usage,
        accuracy=correct / labelled if labelled else None,
        labelled=labelled,
    )
