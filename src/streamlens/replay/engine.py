"""Feed recorded inputs back through a model."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from streamlens.config import RuntimeConfig
from streamlens.core.types import InputItem
from streamlens.errors import ConfigurationError
from streamlens.inputs.base import iterate
from streamlens.profiling.metrics import MetricsCollector
from streamlens.recording.recorder import execute_run, snapshot_value
from streamlens.recording.session import Frame, Session
from streamlens.replay.divergence import Comparator, Tolerance, diff_frames
from streamlens.runtime.engine import EventSink, Executors, ItemResult, StreamSession, WorkItem
from streamlens.schemas.records import FrameRecord, MetricsSnapshot, RegressionReport
from streamlens.utils import echo, run_sync

if TYPE_CHECKING:
    from streamlens.core.processor import StreamDefinition
    from streamlens.replay.investigate import Investigation

ReplayMode = Literal["fast", "original"]


class MemoryRecorder(EventSink):
    """Collect results in memory, for comparisons that need no persistence."""

    def __init__(self, *, keep_inputs: bool = False) -> None:
        self.frames: list[Frame] = []
        self._keep_inputs = keep_inputs
        self._inputs: dict[int, Any] = {}

    async def on_input(self, item: WorkItem) -> None:
        if self._keep_inputs:
            self._inputs[item.seq] = snapshot_value(item.value)

    async def on_dropped(self, item: WorkItem, reason: str) -> None:
        record = FrameRecord(
            seq=item.seq,
            trace_id=item.trace_id,
            status="dropped",
            timestamp=item.timestamp,
            drop_reason=reason,
        )
        self._add(item, record, None)

    async def on_result(self, item: WorkItem, result: ItemResult) -> None:
        record = FrameRecord(
            seq=item.seq,
            trace_id=item.trace_id,
            status=result.status,
            timestamp=item.timestamp,
            label=item.label,
            chunks=result.chunks,
            timing=result.timing,
            error=result.error,
        )
        self._add(item, record, snapshot_value(result.output))

    def _add(self, item: WorkItem, record: FrameRecord, output: Any) -> None:
        self.frames.append(Frame(record, input=self._inputs.pop(item.seq, None), output=output))

    def ordered(self) -> list[Frame]:
        # Drops are reported when they happen, which may precede older results.
        return sorted(self.frames, key=lambda frame: frame.seq)


class _Progress(EventSink):
    def __init__(self, callback: Callable[[int], None]) -> None:
        self._callback = callback
        self._done = 0

    async def on_result(self, item: WorkItem, result: ItemResult) -> None:
        self._done += 1
        self._callback(self._done)


class ReplayResult:
    """Outputs of a replay and their comparison with the original session."""

    def __init__(
        self,
        baseline: Session,
        frames: Callable[[], Iterator[Frame]],
        report: RegressionReport,
        metrics: MetricsSnapshot,
        session: Session | None,
        explain: Callable[[bool], Coroutine[Any, Any, Investigation]],
    ) -> None:
        self.baseline = baseline
        self.report = report
        self.metrics = metrics
        #: The stored replay, or ``None`` when ``record=False``.
        self.session = session
        self._frames = frames
        self._explain = explain

    def __iter__(self) -> Iterator[Frame]:
        return self._frames()

    def __len__(self) -> int:
        completed = self.metrics.counters
        return completed.accepted

    @property
    def outputs(self) -> list[Any]:
        """Every output in input order. Loads all of them; iterate the result to stream."""
        return [frame.output for frame in self]

    @property
    def first_divergence(self) -> int | None:
        found = self.report.first_divergence
        return found.seq if found is not None else None

    def show(self) -> None:
        from streamlens.evaluation.report import regression_text

        echo(regression_text(self.report))

    def investigate(self, *, test: bool = True) -> Investigation:
        """Look for the reason of the differences. See `Session.investigate`.

        The replayed model is at hand, so suspected causes are tested unless ``test=False``.
        """
        return run_sync(self.ainvestigate(test=test))

    async def ainvestigate(self, *, test: bool = True) -> Investigation:
        return await self._explain(test)

    def save(self, path: str | Path) -> Path:
        """Write the comparison as Markdown (``.md``) or JSON (``.json``)."""
        from streamlens.evaluation.report import regression_markdown, write_report

        report = self.report
        return write_report(
            path, lambda: regression_markdown(report), report.model_dump(mode="json")
        )


def _definition(session: Session, model: Any, preprocess: Any) -> StreamDefinition:
    from streamlens.core.app import definition_of

    if model is None:
        raise ConfigurationError(
            "Replay needs a model to run.",
            hint="Recordings store data, not code. Pass the function: session.replay(predict).",
        )
    declared = getattr(model, "__streamlens__", None)
    return definition_of(
        model,
        input=session.record.input_kind,
        output=None if declared is not None else session.record.output_kind,
        preprocess=preprocess,
    )


def replay_definition(session: Session, model: Any, preprocess: Any) -> StreamDefinition:
    """Declare ``model`` for the inputs of ``session``, and check that its outputs compare."""
    definition = _definition(session, model, preprocess)
    if definition.output != session.record.output_kind:
        raise ConfigurationError(
            f"The model returns {definition.output} but the session holds "
            f"{session.record.output_kind} outputs, so they cannot be compared."
        )
    return definition


def _replay_config(session: Session, options: dict[str, Any]) -> RuntimeConfig:
    # Every recorded input is processed unless the caller asks for a lossy policy.
    base = RuntimeConfig.build(backpressure="block", seed=session.record.seed)
    return RuntimeConfig.build(base, **options)


async def areplay(
    session: Session,
    model: Any,
    *,
    mode: ReplayMode = "fast",
    speed: float = 1.0,
    start: int | None = None,
    end: int | None = None,
    preprocess: Any = None,
    record: bool = True,
    name: str | None = None,
    tolerance: Tolerance | None = None,
    comparator: Comparator | str | None = None,
    executors: Executors | None = None,
    on_progress: Callable[[int], None] | None = None,
    **options: Any,
) -> ReplayResult:
    """Run the recorded inputs of ``session`` through ``model`` in their original order.

    ``mode="fast"`` runs at maximum throughput; ``mode="original"`` follows recorded
    timestamps, scaled by ``speed``. ``start`` (inclusive) and ``end`` (exclusive) select
    frames. ``preprocess`` replaces the model's preprocessing stages. ``options`` are
    `RuntimeConfig` fields, for example ``queue_size=2,
    backpressure="drop_oldest"`` to reproduce drops under load.

    Inputs are reproduced exactly. Outputs are only as deterministic as the model.
    """
    if mode not in ("fast", "original"):
        raise ConfigurationError(
            f"Unknown replay mode {mode!r}.",
            hint='Use "fast" or "original"; for single steps call session.step(model).',
        )
    if isinstance(comparator, str):
        from streamlens.core.app import current_app

        comparator = current_app().plugins.lookup("comparators", comparator)
    if speed <= 0:
        raise ConfigurationError("Playback speed must be greater than zero.")
    definition = replay_definition(session, model, preprocess)
    source = session.inputs(start=start, end=end)
    config = _replay_config(session, options)
    realtime = mode == "original"
    progress: tuple[EventSink, ...] = (_Progress(on_progress),) if on_progress else ()

    stored: Session | None = None
    if record:
        stored = await execute_run(
            definition,
            iterate(source),
            store=session.store,
            name=name or f"{session.name} / {definition.name}",
            config=config,
            source=source.description,
            kind="replay",
            parent_id=session.id,
            consent=session.record.consent,
            realtime=realtime,
            speed=speed,
            executors=executors,
            extra_sinks=progress,
        )
        replayed = stored
        frames: Callable[[], Iterator[Frame]] = lambda: replayed.frames()  # noqa: E731
        assert stored.metrics is not None
        metrics = stored.metrics
    else:
        memory, collector = MemoryRecorder(), MetricsCollector()
        run = StreamSession(
            definition, config=config, sinks=[collector, memory, *progress], executors=executors
        )
        async with run:
            await run.run(iterate(source), realtime=realtime, speed=speed)
        ordered = memory.ordered()
        frames = lambda: iter(ordered)  # noqa: E731
        metrics = collector.snapshot()

    tolerance = (tolerance or Tolerance()).for_model(session.record.model)
    report = await asyncio.to_thread(
        lambda: diff_frames(
            session.frames(start=start, end=end),
            frames(),
            kind=session.record.output_kind,
            baseline_name=session.name,
            candidate_name=definition.name,
            tolerance=tolerance,
            comparator=comparator,
        )
    )

    async def explain(test: bool) -> Investigation:
        from streamlens.replay.investigate import study

        return await study(
            session,
            frames,
            name=definition.name,
            record=stored.record if stored else None,
            model=definition if test else None,
            start=start,
            end=end,
            tolerance=tolerance,
            comparator=comparator,
            executors=executors,
        )

    return ReplayResult(session, frames, report, metrics, stored, explain)


class Stepper:
    """Interactive replay: advance, jump, and inspect one frame at a time::

    with session.step(new_model) as debugger:
        frame = debugger.next()
        debugger.seek(120)
        print(debugger.next().output)
    """

    def __init__(self, session: Session, model: Any, *, preprocess: Any = None, **options: Any):
        self.session = session
        self._definition = _definition(session, model, preprocess)
        self._config = _replay_config(session, options)
        session.inputs()  # fail early when inputs are missing
        self._position: int | None = None

    def __enter__(self) -> Stepper:
        return self

    def __exit__(self, *_: object) -> None: ...

    def __iter__(self) -> Iterator[Frame]:
        while (frame := self.next()) is not None:
            yield frame

    @property
    def position(self) -> int | None:
        """Sequence number of the last processed frame."""
        return self._position

    def seek(self, seq: int) -> None:
        """Make ``seq`` the next frame."""
        self._position = seq - 1

    def next(self) -> Frame | None:
        """Process the next recorded input, or return ``None`` at the end.

        Every step uses a fresh processor instance, so stepping suits stateless models; use
        ``replay(start=0, end=n)`` when state has to build up.
        """
        start = None if self._position is None else self._position + 1
        item = next(self.session.inputs(start=start).items(), None)
        if item is None:
            return None
        frame = run_sync(self._process(item))
        self._position = frame.seq
        return frame

    def original(self) -> Frame | None:
        """The recorded frame at the current position, for comparison."""
        return None if self._position is None else self.session.frame(self._position)

    async def _process(self, item: InputItem) -> Frame:
        memory = MemoryRecorder(keep_inputs=True)

        async def single() -> AsyncIterator[InputItem]:
            yield item

        async with StreamSession(self._definition, config=self._config, sinks=[memory]) as run:
            await run.run(single())
        return memory.frames[0]
