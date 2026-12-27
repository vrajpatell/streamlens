"""Repeatable measurement of a single processor."""

from __future__ import annotations

import json
import logging
import re
import statistics
from collections.abc import Callable
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from streamlens.config import RuntimeConfig
from streamlens.errors import ConfigurationError
from streamlens.profiling.environment import capture_environment
from streamlens.schemas.records import ResourceUsage, Summary
from streamlens.utils import echo, run_sync, utc_now

if TYPE_CHECKING:
    from streamlens.core.types import InputItem

logger = logging.getLogger(__name__)


class BenchmarkResult(BaseModel):
    """Measured performance with everything needed to interpret it."""

    name: str
    created_at: str
    source: str
    inputs: int
    input_shape: str
    warmup: int
    trials: int
    duration_s: float
    #: Processing time per item in milliseconds, pooled over trials.
    latency: dict[str, Summary]
    throughput: float
    #: Items per second for each trial; the spread shows how stable the result is.
    trial_throughput: list[float]
    trial_spread: float
    errors: int
    tokens_per_second: float | None = None
    resources: ResourceUsage
    model: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)

    def show(self) -> None:
        echo(self.to_text())

    def to_text(self) -> str:
        from streamlens.evaluation.report import table

        rows = [
            [name, f"{s.p50:.3f}", f"{s.p90:.3f}", f"{s.p95:.3f}", f"{s.p99:.3f}", f"{s.std:.3f}"]
            for name, s in self.latency.items()
        ]
        return "\n".join(
            [
                f"{self.name}: {self.throughput:.1f} items/s "
                f"({self.inputs} inputs x {self.trials} trials, "
                f"trial spread {self.trial_spread:.1%}, {self.errors} errors)",
                "",
                table(["stage", "p50 ms", "p90 ms", "p95 ms", "p99 ms", "std"], rows),
            ]
        )

    def to_markdown(self) -> str:
        from streamlens.evaluation.report import environment_markdown, markdown_table

        rows = [
            [n, *(f"{v:.3f}" for v in (s.mean, s.p50, s.p90, s.p95, s.p99, s.std)), s.count]
            for n, s in self.latency.items()
        ]
        header = ["Stage", "mean ms", "p50", "p90", "p95", "p99", "std", "samples"]
        return "\n".join(
            [
                f"# Benchmark: {self.name}",
                "",
                f"{self.throughput:.1f} items/s over {self.duration_s:.2f} s. {self.trials} trials "
                f"of {self.inputs} inputs ({self.input_shape}) from `{self.source}`, after "
                f"{self.warmup} warmup items. Trials varied by {self.trial_spread:.1%}.",
                "",
                markdown_table(header, rows),
                "",
                environment_markdown(self.environment),
                "",
                "Limitations:",
                "",
                *(f"- {item}" for item in self.limitations),
                "",
            ]
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix not in (".md", ".json"):
            raise ConfigurationError("Benchmark reports use a .md or .json path.")
        target.write_text(
            self.to_markdown()
            if target.suffix == ".md"
            else json.dumps(self.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        return target


def save_history(result: BenchmarkResult, root: Path) -> Path:
    """Keep ``result`` with the session store so the dashboard and MCP server can show it."""
    directory = root / "benchmarks"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = re.sub(r"[^0-9]", "", result.created_at)[:20]
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", result.name).strip("-.") or "benchmark"
    return result.save(directory / f"{stamp}-{name[:80]}.json")


def load_history(root: Path, *, limit: int = 100) -> list[BenchmarkResult]:
    """Saved results, newest first. Unreadable files are skipped."""
    results: list[BenchmarkResult] = []
    for path in sorted((root / "benchmarks").glob("*.json"), reverse=True):
        if len(results) >= limit:
            break
        try:
            results.append(BenchmarkResult.model_validate_json(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            logger.warning("Ignoring unreadable benchmark result %s", path.name)
    return results


def benchmark(processor: Any, source: Any = "synthetic", **options: Any) -> BenchmarkResult:
    """Measure ``processor`` on ``source`` with warmup and repeated trials.

    Options: ``inputs`` (default 200), ``warmup`` (20), ``trials`` (3), ``name``, ``input``, and
    any `RuntimeConfig` field.
    """
    return run_sync(abenchmark(processor, source, **options))


async def abenchmark(
    processor: Any,
    source: Any = "synthetic",
    *,
    inputs: int = 200,
    warmup: int = 20,
    trials: int = 3,
    name: str | None = None,
    input: str | None = None,
    on_trial: Callable[[int], None] | None = None,
    **config: Any,
) -> BenchmarkResult:
    from streamlens.core.app import definition_of
    from streamlens.core.processor import describe_target
    from streamlens.inputs import IterableSource, resolve_source, supports_source
    from streamlens.inputs.base import iterate
    from streamlens.profiling.metrics import MetricsCollector
    from streamlens.profiling.resources import ResourceSampler
    from streamlens.profiling.stats import summarize
    from streamlens.recording.recorder import snapshot_value
    from streamlens.replay.engine import MemoryRecorder
    from streamlens.runtime.engine import Executors, StreamSession

    if inputs < 1 or trials < 1 or warmup < 0:
        raise ConfigurationError("inputs and trials must be positive; warmup must not be negative.")
    definition = definition_of(
        processor,
        input=input or (source.kind if supports_source(source) else None),
        default_input="video",
        name=name,
    )
    resolved = resolve_source(source, kind=definition.input)
    # Inputs are prepared up front so decoding or rendering does not distort the measurement.
    items: list[InputItem] = []
    async with aclosing(iterate(resolved)) as stream:
        async for item in stream:
            items.append(item)
            if len(items) >= inputs:
                break
    if not items:
        raise ConfigurationError("The benchmark source produced no inputs.")

    runtime = RuntimeConfig.build(
        RuntimeConfig.build(backpressure="block", queue_size=1, metrics_window=max(16, len(items))),
        **{**definition.options, **config},
    )
    executors = Executors()
    series: dict[str, list[float]] = {}
    rates: list[float] = []
    token_rates: list[float] = []
    errors = 0
    duration = 0.0

    async def one_pass(batch: list[InputItem]) -> tuple[StreamSession, MetricsCollector, float]:
        # Copied before the clock starts: a processor may modify its input in place.
        batch = [replace(item, value=snapshot_value(item.value)) for item in batch]
        metrics, memory = MetricsCollector(), MemoryRecorder()
        session = StreamSession(
            definition, config=runtime, sinks=[metrics, memory], executors=executors
        )
        async with session:
            await session.run(iterate(IterableSource(batch, kind=definition.input)))
            seconds = session.elapsed
        return session, metrics, seconds

    try:
        if warmup:
            repeated = [items[i % len(items)] for i in range(warmup)]
            await one_pass(repeated)
        with ResourceSampler() as sampler:
            for trial in range(trials):
                session, metrics, seconds = await one_pass(items)
                duration += seconds
                rates.append(session.counters.completed / seconds)
                errors += session.counters.errors + session.counters.timeouts
                snapshot = metrics.snapshot(resources=False)
                if snapshot.tokens_per_second is not None:
                    token_rates.append(snapshot.tokens_per_second)
                for stage in snapshot.latency:
                    if stage not in ("total", "queue"):  # meaningless for a saturated feeder
                        series.setdefault(stage, []).extend(metrics.recent(stage, limit=len(items)))
                if on_trial is not None:
                    on_trial(trial)
            usage = sampler.overall()
    finally:
        executors.shutdown(wait=False)

    shape = getattr(items[0].value, "shape", None)
    return BenchmarkResult(
        name=definition.name,
        created_at=utc_now(),
        source=resolved.description,
        inputs=len(items),
        input_shape="x".join(map(str, shape)) if shape else type(items[0].value).__name__,
        warmup=warmup,
        trials=trials,
        duration_s=duration,
        latency={k: s for k, v in series.items() if (s := summarize(v)) is not None},
        throughput=statistics.fmean(rates),
        trial_throughput=rates,
        trial_spread=(max(rates) - min(rates)) / max(rates) if max(rates) > 0 else 0.0,
        errors=errors,
        tokens_per_second=statistics.fmean(token_rates) if token_rates else None,
        resources=usage,
        model=describe_target(definition.target, definition.revision),
        environment=capture_environment(),
        limitations=[
            "Single process on a shared machine; other load affects the result.",
            "Memory covers the whole Python process, not only the model.",
            "Inputs are preloaded, so decoding and network time are excluded.",
        ],
    )
