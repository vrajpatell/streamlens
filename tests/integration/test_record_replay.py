from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.errors import (
    ConfigurationError,
    ConsentRequiredError,
    CorruptSessionError,
    RecordingError,
    SessionNotFoundError,
)
from streamlens.recording.recorder import Recorder
from streamlens.recording.store import FileBlobs
from tests.fixtures import DIVERGES_AT, FRAMES, SlowConsumer, baseline, candidate, frames


@pytest.fixture
def recorded(store: sl.Store) -> sl.Session:
    with sl.record("fixture", store=store) as session:
        return session.run(baseline, source=frames(), output="predictions")


# -- the deterministic regression fixture ------------------------------------------------


def test_replay_retains_every_input_in_order(recorded: sl.Session) -> None:
    result = recorded.replay(baseline)
    replayed = list(result)
    assert [f.seq for f in replayed] == list(range(FRAMES))
    source = frames()
    for frame in (replayed[0], replayed[DIVERGES_AT], replayed[-1]):
        np.testing.assert_array_equal(frame.input, source.frame(frame.seq))
    original = [f.record.input_digest for f in recorded.frames()]
    assert [f.record.input_digest for f in replayed] == original


def test_identical_models_do_not_diverge(recorded: sl.Session) -> None:
    report = recorded.replay(baseline).report
    assert report.compared == FRAMES
    assert (report.divergent, report.first_divergence, report.input_mismatches) == (0, None, 0)
    assert report.max_confidence_delta == 0.0


def test_first_divergence_is_exactly_the_controlled_change(recorded: sl.Session) -> None:
    result = recorded.replay(candidate)
    assert result.first_divergence == DIVERGES_AT
    assert result.report.divergent == FRAMES - DIVERGES_AT == result.report.label_changes
    assert result.report.verdict == "regression"  # labelled data: accuracy fell
    assert result.report.baseline_accuracy == 1.0
    assert result.report.candidate_accuracy == DIVERGES_AT / FRAMES


def test_slow_consumer_drops_are_counted_exactly(recorded: sl.Session) -> None:
    result = recorded.replay(
        SlowConsumer(0.01), mode="original", speed=20, queue_size=4, backpressure="drop_oldest"
    )
    counters = result.metrics.counters
    statuses = [f.status for f in result]
    assert result.metrics.queue_high_watermark <= 4
    assert counters.accepted == FRAMES == len(statuses)
    assert counters.dropped == statuses.count("dropped") == result.report.candidate_dropped > 0
    assert counters.completed == statuses.count("ok") == FRAMES - counters.dropped
    assert any("dropped frames rose" in reason for reason in result.report.reasons)


# -- replay options ----------------------------------------------------------------------


def test_replay_range_and_storage(recorded: sl.Session) -> None:
    result = recorded.replay(candidate, start=115, end=125, name="slice")
    assert [f.seq for f in result] == list(range(115, 125))
    assert result.report.compared == 10
    assert result.first_divergence == DIVERGES_AT
    assert result.session is not None
    reopened = sl.load_session("slice", store=recorded.store)
    assert reopened.record.parent_id == recorded.id
    assert reopened.record.kind == "replay"
    # A stored replay keeps identifiers and can itself be replayed.
    assert reopened.replay(baseline, record=False).report.divergent == 5


def test_replays_share_input_payloads(recorded: sl.Session) -> None:
    assert isinstance(recorded.store.blobs, FileBlobs)
    before = len(list(recorded.store.blobs.directory.glob("*/*")))
    recorded.replay(baseline)
    assert len(list(recorded.store.blobs.directory.glob("*/*"))) == before


def test_replay_without_recording_stores_nothing(recorded: sl.Session) -> None:
    result = recorded.replay(candidate, record=False, end=10)
    assert result.session is None
    assert len(result.outputs) == 10
    assert len(recorded.store.sessions()) == 1


def test_replay_with_modified_preprocessing(recorded: sl.Session) -> None:
    def darken(frame: np.ndarray) -> np.ndarray:
        return (frame * 0.05).astype(np.uint8)

    result = recorded.replay(baseline, preprocess=darken, end=20)
    assert result.first_divergence == 0
    assert result.session is not None
    assert result.session.record.preprocessing[0]["name"] == "darken"


def test_replay_at_original_timing(recorded: sl.Session) -> None:
    started = time.perf_counter()
    recorded.replay(baseline, mode="original", speed=2.0, end=31, record=False)
    assert time.perf_counter() - started >= 0.5  # 1 s of recording at double speed


def test_original_timing_survives_early_wake_ups(
    recorded: sl.Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    # asyncio.sleep may return up to one clock tick early, which is 16 ms on Windows.
    sleep = asyncio.sleep

    async def early(delay: float) -> None:
        await sleep(max(delay - 0.016, 0))

    monkeypatch.setattr("streamlens.runtime.engine.asyncio.sleep", early)
    started = time.perf_counter()
    recorded.replay(baseline, mode="original", speed=2.0, end=31, record=False)
    assert time.perf_counter() - started >= 0.5


def test_stepper_moves_and_compares(recorded: sl.Session) -> None:
    with recorded.step(candidate) as debugger:
        assert debugger.original() is None
        first = debugger.next()
        assert first is not None and first.seq == 0 == debugger.position
        debugger.seek(DIVERGES_AT)
        changed, original = debugger.next(), debugger.original()
        assert changed is not None and original is not None
        assert changed.seq == original.seq == DIVERGES_AT
        assert changed.output[0]["label"] == f"not-{original.output[0]['label']}"
        debugger.seek(FRAMES - 2)
        assert [f.seq for f in debugger] == [FRAMES - 2, FRAMES - 1]
        assert debugger.next() is None


def test_custom_comparator_and_tolerance(recorded: sl.Session) -> None:
    ignored = recorded.replay(candidate, comparator=lambda a, b: True, record=False)
    assert ignored.report.divergent == 0
    described = recorded.replay(
        candidate,
        comparator=lambda a, b: a[0]["label"] == b[0]["label"] or sl.Difference("mine", "changed"),
        record=False,
    )
    assert described.report.first_divergence is not None
    assert described.report.first_divergence.kind == "mine"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"mode": "step"}, "Unknown replay mode"),
        ({"speed": 0}, "greater than zero"),
        ({"queue_sizes": 1}, "queue_sizes"),
        ({"comparator": lambda a: True, "record": False}, "two arguments"),
    ],
)
def test_invalid_replay_options(
    recorded: sl.Session, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        recorded.replay(baseline, end=2, **options)
    with pytest.raises(ConfigurationError, match="needs a model"):
        recorded.replay(None)


async def test_synchronous_api_works_inside_a_running_loop(store: sl.Store) -> None:
    with sl.record("nested", store=store) as session:
        session.run(baseline, source=frames(5))
    assert len(session.session) == 5


async def test_async_api(store: sl.Store) -> None:
    async with sl.record("native", store=store) as recording:
        session = await recording.arun(baseline, source=frames(5))
    result = await session.areplay(baseline)
    assert result.report.divergent == 0


# -- other modalities --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("processor", "source", "input_kind", "output_kind"),
    [
        (lambda c: c, sl.SyntheticAudio(0.5), "audio", "audio"),
        (lambda f: f[::2], sl.SyntheticFrames(5), "video", "image"),
        (lambda t: iter([t, "!"]), ["one", "two"], "text", "text"),
        (lambda v: {"mean": float(np.mean(v))}, [np.arange(4.0), np.ones(3)], "tensor", "json"),
        (lambda v: v * 0.5, [np.arange(4.0)], "tensor", "tensor"),
        (lambda v: v, [{"a": [1, None, "x"]}], "json", "json"),
    ],
)
def test_round_trip_of_every_payload_kind(
    store: sl.Store, processor: Any, source: Any, input_kind: str, output_kind: str
) -> None:
    with sl.record("kinds", store=store) as recording:
        session = recording.run(processor, source=source, input=input_kind, output=output_kind)
    assert session.record.counters.completed == len(session) > 0, [
        f.error for f in session.frames()
    ]
    report = session.replay(processor).report
    assert (report.verdict, report.input_mismatches) == ("match", 0), report.reasons


def test_in_place_mutation_does_not_corrupt_the_recording(store: sl.Store) -> None:
    def vandal(frame: np.ndarray) -> np.ndarray:
        frame[:] = 0
        return frame

    source = [np.full((40, 40, 3), n, np.uint8) for n in (10, 20)]
    with sl.record("mutate", store=store) as recording:
        session = recording.run(vandal, source=source, input="video", output="image")
    assert [int(f.input.max()) for f in session.frames()] == [10, 20]


# -- recording semantics -----------------------------------------------------------------


def test_metadata_describes_the_run(store: sl.Store) -> None:
    app = sl.App()
    app.stream(baseline, name="detector", input="video", output="predictions", revision="abc")
    with sl.record("meta", store=store, tags=["nightly"], seed=3) as recording:
        recording.annotate("before run")
        recording.run(app.get("detector"), source=frames(3))
        recording.annotate("odd frame", seq=1, value={"by": "me"})
    record = sl.load_session("meta", store=store).record
    assert record.model["revision"] == "abc"
    assert len(record.model["source_hash"]) == 12
    assert record.seed == 3 and record.tags == ["nightly"]
    assert record.environment["packages"]["numpy"] == np.__version__
    assert record.metrics is not None and record.metrics.latency["inference"].count == 3
    notes = sl.load_session(record.id, store=store).annotations()
    assert [(n.text, n.seq, n.value) for n in notes] == [
        ("before run", None, None),
        ("odd frame", 1, {"by": "me"}),
    ]


def test_processor_annotations_and_errors_are_stored(store: sl.Store) -> None:
    def picky(value: int, ctx: sl.Context) -> int:
        ctx.annotate("looked at", value)
        if value == 2:
            raise ValueError("two is not allowed")
        return value

    with sl.record("errors", store=store) as recording:
        session = recording.run(picky, source=[1, 2, 3], input="json")
    [failed] = session.frames(status="error")
    assert failed.error is not None and failed.error.message == "two is not allowed"
    assert [n.value for n in session.annotations()] == [1, 2, 3]
    fixed = session.replay(lambda v: v)
    assert fixed.report.new_errors == 0
    broken = fixed.session.replay(picky) if fixed.session else None
    assert broken is not None and broken.report.new_errors == 1
    assert broken.first_divergence == 1


async def _live(
    store: sl.Store, output: str, kind: str = "webcam", value: Any = None, **options: Any
) -> sl.Session:
    app = sl.App()
    app.stream(lambda f: f if output == "image" else {"x": 1.0}, name="cam", input=kind,
               output=output)  # type: ignore[arg-type]  # fmt: skip
    recorder = Recorder(store, "live", kind="live", **options)
    async with app.open_session("cam", sinks=[recorder]) as session:
        await session.submit(np.zeros((32, 32, 3), np.uint8) if value is None else value)
        await session.drain()
    app.close()
    return sl.load_session("live", store=store)


async def test_camera_media_is_never_stored_without_consent(store: sl.Store) -> None:
    session = await _live(store, "image")
    [frame] = session.frames()
    assert not session.record.inputs_recorded
    assert frame.input is None and frame.output is None  # an echoed frame is raw media too
    assert store.blobs.directory.exists() is False or not list(  # type: ignore[attr-defined]
        store.blobs.directory.glob("*/*")  # type: ignore[attr-defined]
    )
    with pytest.raises(RecordingError, match="without inputs"):
        await session.areplay(baseline)
    with pytest.raises(ConsentRequiredError):
        await _live(store, "image", record_inputs=True)


@pytest.mark.parametrize("kind", ["image", "video", "microphone", "audio"])
async def test_live_media_needs_consent_for_every_input_kind(store: sl.Store, kind: str) -> None:
    audio = kind in ("microphone", "audio")
    value = sl.AudioChunk(np.zeros(160, np.float32), 16000) if audio else None
    session = await _live(store, "json", kind, value)
    [frame] = session.frames()
    assert not session.record.inputs_recorded and frame.input is None
    assert frame.output == {"x": 1.0}


async def test_camera_media_is_stored_with_consent(store: sl.Store) -> None:
    session = await _live(store, "image", consent=True)
    [frame] = session.frames()
    assert session.record.consent and frame.input.shape == (32, 32, 3)


def test_recording_misuse(store: sl.Store) -> None:
    recording = sl.record("misuse", store=store)
    with pytest.raises(RecordingError, match="not open"):
        recording.run(baseline, source=frames(1))
    with recording as session:
        with pytest.raises(RecordingError, match="Nothing has been recorded"):
            _ = session.id
        session.run(baseline, source=frames(1))
        with pytest.raises(RecordingError, match="already holds"):
            session.run(baseline, source=frames(1))
    with pytest.raises(ConfigurationError, match="captured by the browser"), recording:
        sl.record("x", store=store).__enter__().run(baseline, source="webcam")
    with pytest.raises(ConfigurationError, match="1-200"), sl.record("", store=store) as session:
        session.run(baseline, source=frames(1))


def test_storage_failure_surfaces(store: sl.Store, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(self: FileBlobs, sha256: str, data: bytes) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(FileBlobs, "write", full)
    with pytest.raises(RecordingError, match="No space left"), sl.record("x", store=store) as s:
        s.run(baseline, source=frames(50))


# -- store -------------------------------------------------------------------------------


def test_sessions_resolve_by_id_name_and_prefix(store: sl.Store) -> None:
    ids = []
    for _ in range(2):
        with sl.record("same", store=store) as recording:
            ids.append(recording.run(baseline, source=frames(1)).id)
        time.sleep(0.002)
    assert sl.load_session("same", store=store).id == ids[1]
    assert sl.load_session(ids[0], store=store).id == ids[0]
    assert sl.load_session(ids[0][:-1], store=store).id == ids[0]
    with pytest.raises(SessionNotFoundError, match="streamlens sessions list"):
        sl.load_session("missing", store=store)


def test_listing_filters_sorts_and_escapes(store: sl.Store) -> None:
    for name, count in (("100%_a", 1), ("100xxa", 2), ("other", 3)):
        with sl.record(name, store=store) as recording:
            recording.run(baseline, source=frames(count))
    records, total = store.list_records(query="100%_")
    assert ([r.name for r in records], total) == (["100%_a"], 1)
    by_size, _ = store.list_records(sort="frames", descending=False)
    assert [r.frames for r in by_size] == [1, 2, 3]
    page, total = store.list_records(limit=1, offset=1, sort="name", descending=False)
    assert (page[0].name, total) == ("100xxa", 3)
    assert store.list_records(sort="name; DROP TABLE sessions")[1] == 3
    assert len(sl.list_sessions(store=store, stream="baseline")) == 3


def test_delete_keeps_payloads_other_sessions_use(recorded: sl.Session) -> None:
    replayed = recorded.replay(baseline).session
    assert replayed is not None
    recorded.delete()
    assert replayed.verify().ok
    assert replayed.frame(5).input is not None
    replayed.delete()
    assert isinstance(recorded.store.blobs, FileBlobs)
    assert not [p for p in recorded.store.blobs.directory.glob("*/*") if p.is_file()]
    with pytest.raises(SessionNotFoundError):
        recorded.delete()


def test_corruption_is_detected(recorded: sl.Session) -> None:
    assert recorded.verify().ok
    assert isinstance(recorded.store.blobs, FileBlobs)
    ref, other = recorded.frame(3).record.input, recorded.frame(4).record.input
    assert ref is not None and other is not None and ref.sha256 and other.sha256
    path = recorded.store.blobs.path(ref.sha256)
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    recorded.store.blobs.path(other.sha256).unlink()
    report = recorded.verify()
    assert not report.ok
    assert any("Frame 3 input" in p and "checksum" in p for p in report.problems)
    assert any("Frame 4 input" in p and "missing" in p for p in report.problems)
    with pytest.raises(CorruptSessionError):
        _ = recorded.frame(3).input


def test_missing_rows_and_interrupted_sessions_are_reported(recorded: sl.Session) -> None:
    store = recorded.store
    with store._db() as db:
        db.execute("DELETE FROM frames WHERE seq = 7")
        db.execute("UPDATE sessions SET record = replace(record, '\"complete\"', '\"recording\"')")
        db.execute("UPDATE sessions SET status = 'recording', updated_at = 0")
    assert sl.load_session("fixture", store=store).status == "interrupted"
    assert len(store.list_records(status="interrupted")[0]) == 1
    assert "interrupted" in recorded.verify().problems[0]


def test_retention_policy(store: sl.Store) -> None:
    for index in range(4):
        with sl.record(f"r{index}", store=store) as recording:
            recording.run(baseline, source=frames(1))
        time.sleep(0.002)
    assert [r.name for r in store.prune(max_sessions=2, dry_run=True)] == ["r0", "r1"]
    assert len(store.sessions()) == 4
    store.prune(max_sessions=2)
    assert [s.name for s in store.sessions()] == ["r3", "r2"]
    assert store.prune(max_age_days=1) == []
    assert len(store.prune(max_bytes=0)) == 2


def test_garbage_collection_removes_only_orphans(recorded: sl.Session) -> None:
    orphan = recorded.store.write_blob(b"orphan")
    assert recorded.store.collect_garbage() == 0  # too young
    assert recorded.store.collect_garbage(min_age=-1) == len(b"orphan")
    assert isinstance(recorded.store.blobs, FileBlobs)
    assert not recorded.store.blobs.path(orphan).exists()
    assert recorded.verify().ok


async def test_concurrent_recordings_share_one_store(store: sl.Store) -> None:
    async def one(index: int) -> sl.Session:
        async with sl.record(f"parallel-{index}", store=store) as recording:
            return await recording.arun(baseline, source=sl.SyntheticFrames(40, seed=index))

    sessions = await asyncio.gather(*(one(i) for i in range(6)))
    assert all(s.verify().ok and len(s) == 40 for s in sessions)


def test_unwritable_store_is_explained(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("")
    with pytest.raises(RecordingError, match="STREAMLENS_HOME"):
        sl.Store(tmp_path / "file" / "store").list_records()


def test_newer_store_schema_is_refused(store: sl.Store) -> None:
    store.list_records()
    with store._db() as db:
        db.execute("PRAGMA user_version = 99")
    with pytest.raises(RecordingError, match="Upgrade"):
        sl.Store(store.root).list_records()


def test_custom_blob_backend(tmp_path: Path) -> None:
    class Memory:
        def __init__(self) -> None:
            self.data: dict[str, bytes] = {}

        def write(self, sha256: str, data: bytes) -> None:
            self.data[sha256] = data

        def read(self, sha256: str) -> bytes:
            return self.data[sha256]

        def delete(self, sha256: str) -> None:
            self.data.pop(sha256, None)

    backend = Memory()
    store = sl.Store(tmp_path, blobs=backend)
    with sl.record("memory", store=store) as recording:
        session = recording.run(baseline, source=frames(3))
    assert len(backend.data) == 3 and session.verify().ok
    backend.data.clear()
    assert not session.verify().ok
    session.delete()
    assert store.collect_garbage() == 0


def test_streamed_results_keep_chunks_and_first_output(store: sl.Store) -> None:
    def talk(prompt: str) -> Iterator[str]:
        for word in prompt.split():
            time.sleep(0.002)
            yield word + " "

    with sl.record("talk", store=store) as recording:
        session = recording.run(talk, source=["a b c"], input="text", output="text")
    frame = session.frame(0)
    assert (frame.output, frame.record.chunks) == ("a b c ", 3)
    assert frame.timing is not None and frame.timing.first_output_ms is not None
    assert session.metrics is not None and session.metrics.tokens_per_second is not None


def test_many_connections_can_open_a_new_store_at_once(tmp_path: Path) -> None:
    def first_use(root: Path, barrier: threading.Barrier) -> None:
        store = sl.Store(root)
        barrier.wait()
        store.list_records()

    with ThreadPoolExecutor(8) as pool:
        for attempt in range(150):  # failed about once in 25 attempts
            barrier = threading.Barrier(8)
            tries = [pool.submit(first_use, tmp_path / str(attempt), barrier) for _ in range(8)]
            for future in tries:
                future.result()


def test_locked_store_is_not_called_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("streamlens.recording.store.BUSY_SECONDS", 0.05)
    with contextlib.closing(sqlite3.connect(tmp_path / "streamlens.db")) as other:
        other.execute("BEGIN EXCLUSIVE")
        with pytest.raises(RecordingError, match="locked by another program"):
            sl.Store(tmp_path).list_records()
        other.execute("ROLLBACK")
    assert sl.Store(tmp_path).list_records() == ([], 0)


def test_recorded_inputs_are_what_the_processor_received(store: sl.Store) -> None:
    def careless(value: dict[str, Any]) -> int:
        value["n"] += 1000
        value["seen"].append(True)
        return int(value["n"])

    inputs = [{"n": i, "seen": []} for i in range(300)]
    with sl.record("careless", store=store) as recorder:
        session = recorder.run(careless, inputs)
    assert [frame.input for frame in session.frames()] == [{"n": i, "seen": []} for i in range(300)]
    assert session.verify().ok
    replay = session.replay(careless)
    assert (replay.report.verdict, replay.report.input_mismatches) == ("match", 0)
    with session.step(careless) as debugger:
        stepped = debugger.next()
    assert stepped is not None and (stepped.input, stepped.output) == ({"n": 0, "seen": []}, 1000)
