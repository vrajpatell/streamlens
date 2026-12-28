"""Read-side API: a recorded session and its frames."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from streamlens.core.types import InputItem
from streamlens.errors import RecordingError
from streamlens.recording.store import Store, VerificationReport
from streamlens.schemas.records import (
    Annotation,
    ErrorInfo,
    FrameRecord,
    MetricsSnapshot,
    RegressionReport,
    SessionRecord,
    Timing,
)

if TYPE_CHECKING:
    from streamlens.replay import ReplayResult, Stepper
    from streamlens.replay.investigate import Investigation

_UNSET: Any = object()


class Frame:
    """One input with its result. Payloads load on first access."""

    __slots__ = ("_input", "_output", "_store", "record")

    def __init__(
        self,
        record: FrameRecord,
        store: Store | None = None,
        *,
        input: Any = _UNSET,
        output: Any = _UNSET,
    ) -> None:
        self.record = record
        self._store = store
        self._input = input
        self._output = output

    def __repr__(self) -> str:
        return f"Frame(seq={self.seq}, status={self.status!r})"

    @property
    def seq(self) -> int:
        return self.record.seq

    @property
    def status(self) -> str:
        return self.record.status

    @property
    def label(self) -> Any:
        return self.record.label

    @property
    def timing(self) -> Timing | None:
        return self.record.timing

    @property
    def error(self) -> ErrorInfo | None:
        return self.record.error

    @property
    def input(self) -> Any:
        """The original input, or ``None`` if inputs were not recorded."""
        if self._input is _UNSET:
            ref = self.record.input
            self._input = self._store.get_payload(ref) if self._store and ref else None
        return self._input

    @property
    def output(self) -> Any:
        if self._output is _UNSET:
            ref = self.record.output
            self._output = self._store.get_payload(ref) if self._store and ref else None
        return self._output


class RecordedSource:
    """Replays the stored inputs of a session, preserving identifiers and timestamps."""

    def __init__(
        self, session: Session, *, start: int | None = None, end: int | None = None
    ) -> None:
        self.session = session
        self.start, self.end = start, end
        self.kind = session.record.input_kind
        self.description = f"session:{session.id}"

    def items(self) -> Iterator[InputItem]:
        for frame in self.session.frames(start=self.start, end=self.end):
            record = frame.record
            if record.input is None:
                continue
            value = frame.input
            yield InputItem(
                value,
                timestamp=record.timestamp,
                label=record.label,
                meta={
                    **record.meta,
                    "seq": record.seq,
                    "trace_id": record.trace_id,
                    "_input_ref": record.input,
                },
            )


class Session:
    """A recorded session that can be inspected, replayed, compared, and exported."""

    def __init__(self, store: Store, record: SessionRecord) -> None:
        self.store = store
        self.record = record

    def __repr__(self) -> str:
        r = self.record
        return f"Session(id={r.id!r}, name={r.name!r}, status={r.status!r}, frames={r.frames})"

    def __len__(self) -> int:
        return self.record.frames

    @property
    def id(self) -> str:
        return self.record.id

    @property
    def name(self) -> str:
        return self.record.name

    @property
    def status(self) -> str:
        return self.record.status

    @property
    def metrics(self) -> MetricsSnapshot | None:
        """Aggregated measurements captured while the session ran."""
        return self.record.metrics

    def refresh(self) -> Session:
        self.record = self.store.get_record(self.id)
        return self

    def frames(
        self,
        *,
        start: int | None = None,
        end: int | None = None,
        status: str | list[str] | None = None,
        limit: int | None = None,
    ) -> Iterator[Frame]:
        """Iterate frames in input order without loading the whole session."""
        for record in self.store.iter_frames(
            self.id, start=start, end=end, status=status, limit=limit
        ):
            yield Frame(record, self.store)

    def frame(self, seq: int) -> Frame:
        for frame in self.frames(start=seq, end=seq + 1):
            return frame
        raise RecordingError(f"Session {self.id} has no frame {seq}.")

    def inputs(self, *, start: int | None = None, end: int | None = None) -> RecordedSource:
        """The recorded inputs as a source, for replay or as an evaluation dataset."""
        if not self.record.inputs_recorded:
            raise RecordingError(
                f"Session '{self.name}' was recorded without inputs, so it cannot be replayed.",
                hint="Record camera or microphone sessions with consent=True to keep raw inputs.",
            )
        return RecordedSource(self, start=start, end=end)

    # -- annotations and maintenance -----------------------------------------------------

    def annotate(self, text: str, *, seq: int | None = None, value: Any = None) -> Annotation:
        return self.store.add_annotation(self.id, text, seq=seq, value=value)

    def annotations(self) -> list[Annotation]:
        return self.store.annotations(self.id)

    def verify(self) -> VerificationReport:
        return self.store.verify(self.id)

    def export(self, path: str | Path | None = None, *, include_inputs: bool = True) -> Path:
        """Write a portable ``.slens`` bundle and return its path."""
        from streamlens.recording.bundle import export_bundle

        return export_bundle(self, path, include_inputs=include_inputs)

    def delete(self) -> None:
        self.store.delete(self.id)

    # -- debugging -----------------------------------------------------------------------

    def replay(self, model: Any, **options: Any) -> ReplayResult:
        """Run the recorded inputs through ``model``. See `replay.areplay`."""
        from streamlens.replay import areplay
        from streamlens.utils import run_sync

        return run_sync(areplay(self, model, **options))

    async def areplay(self, model: Any, **options: Any) -> ReplayResult:
        from streamlens.replay import areplay

        return await areplay(self, model, **options)

    def step(self, model: Any, **options: Any) -> Stepper:
        """Replay one frame at a time under your control."""
        from streamlens.replay import Stepper

        return Stepper(self, model, **options)

    def diff(
        self, candidate: Session, *, comparator: Callable[..., Any] | None = None, **tolerance: Any
    ) -> RegressionReport:
        """Compare this session (the baseline) with another run of the same inputs."""
        from streamlens.replay import diff_sessions

        return diff_sessions(self, candidate, comparator=comparator, **tolerance)

    def investigate(self, candidate: Session, **options: Any) -> Investigation:
        """Look for the reason why ``candidate``, a run of the same inputs, differs.

        Pass its function as ``model`` to test each suspected cause: StreamLens corrects the
        property, such as the brightness, and checks whether this session's answers come back.
        ``preprocess``, ``tolerance``, and ``comparator`` work as in `replay`.
        """
        from streamlens.replay.investigate import investigate

        return investigate(self, candidate, **options)


def load_session(id_or_name: str, *, store: Store | str | Path | None = None) -> Session:
    """Open a recorded session by id, id prefix, or name (the newest match wins)."""
    resolved = store if isinstance(store, Store) else Store(store)
    return Session(resolved, resolved.resolve(id_or_name))


def list_sessions(*, store: Store | str | Path | None = None, **filters: Any) -> list[Session]:
    """Recorded sessions, newest first. Accepts the filters of ``Store.list_records``."""
    resolved = store if isinstance(store, Store) else Store(store)
    return resolved.sessions(**filters)
