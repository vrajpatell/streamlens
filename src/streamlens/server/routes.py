"""REST API under ``/api``. Blocking storage access runs in FastAPI's thread pool."""

from __future__ import annotations

import asyncio
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, Depends, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from streamlens._version import __version__
from streamlens.config import Backpressure
from streamlens.core.types import AudioChunk
from streamlens.errors import (
    ConfigurationError,
    PayloadTooLargeError,
    RecordingError,
    SessionNotFoundError,
)
from streamlens.outputs import codec
from streamlens.profiling.benchmark import BenchmarkResult, load_history
from streamlens.profiling.environment import capture_environment
from streamlens.profiling.resources import ResourceSampler
from streamlens.recording import Session, import_bundle, load_session
from streamlens.replay import Tolerance, diff_sessions
from streamlens.replay.investigate import Investigation, ainvestigate, investigate
from streamlens.schemas.protocol import PROTOCOL_VERSION, StreamInfo
from streamlens.schemas.records import (
    Annotation,
    FrameRecord,
    MetricsSnapshot,
    RegressionReport,
    ResourceUsage,
    SessionRecord,
)
from streamlens.server.jobs import Job, JobRunner
from streamlens.server.live import SessionHub, stream_info
from streamlens.server.logs import LogEntry


class ServerInfo(BaseModel):
    name: str
    version: str
    protocol_version: str
    demo_mode: bool
    read_only: bool
    max_payload_bytes: int
    streams: list[StreamInfo]
    environment: dict[str, Any]


class SessionPage(BaseModel):
    total: int
    sessions: list[SessionRecord]


class TimelinePoint(BaseModel):
    """One frame, reduced to what a timeline needs."""

    seq: int
    timestamp: float
    status: str
    #: Processing time without queue wait.
    ms: float | None = None
    queue_ms: float | None = None
    label: str | None = None
    score: float | None = None


class Timeline(BaseModel):
    session_id: str
    points: list[TimelinePoint]
    annotations: list[Annotation]


class LiveSessionInfo(BaseModel):
    session_id: str
    stream: str
    connected: bool
    recording: bool
    metrics: MetricsSnapshot


class LiveOverview(BaseModel):
    active: int
    capacity: int
    resources: ResourceUsage
    sessions: list[LiveSessionInfo]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReplayRequest(_Request):
    stream: str
    start: int | None = None
    end: int | None = None
    mode: Literal["fast", "original"] = "fast"
    speed: float = Field(1.0, gt=0, le=100)
    name: str | None = Field(None, min_length=1, max_length=200)
    confidence: float | None = Field(None, ge=0)
    queue_size: int | None = Field(None, ge=1, le=256)
    backpressure: Backpressure | None = None


class CompareRequest(_Request):
    streams: list[str] = Field(min_length=1, max_length=8)
    #: Recorded session whose inputs are used; synthetic frames otherwise.
    session_id: str | None = None
    synthetic_frames: int = Field(300, ge=1, le=5000)
    trials: int = Field(1, ge=1, le=10)
    warmup: int = Field(3, ge=0, le=100)
    confidence: float | None = Field(None, ge=0)


class InvestigationRequest(_Request):
    baseline: str
    #: Recorded run of a stream of this server; its suspected causes are tested.
    candidate: str
    confidence: float | None = Field(None, ge=0)
    #: Compare only labels with a score above this. For predictions.
    labels_above: float | None = Field(None, ge=0)


class AnnotationRequest(_Request):
    text: str = Field(min_length=1, max_length=2000)
    seq: int | None = None


def _tolerance(confidence: float | None, labels_above: float | None = None) -> Tolerance:
    tolerance = Tolerance(labels_above=labels_above)
    return tolerance if confidence is None else replace(tolerance, confidence=confidence)


def _query_tolerance(
    confidence: Annotated[float | None, Query(ge=0)] = None,
    labels_above: Annotated[float | None, Query(ge=0)] = None,
) -> Tolerance:
    return _tolerance(confidence, labels_above)


QueryTolerance = Annotated[Tolerance, Depends(_query_tolerance)]


def create_router(hub: SessionHub, jobs: JobRunner) -> APIRouter:
    router = APIRouter(prefix="/api")
    sampler = ResourceSampler()

    def session(identifier: str) -> Session:
        return load_session(identifier, store=hub.app.store)

    def writable() -> None:
        if hub.config.read_only:
            raise PermissionError("This server is read-only.")

    # -- server --------------------------------------------------------------------------

    @router.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @router.get("/info")
    async def info() -> ServerInfo:
        return ServerInfo(
            name=hub.app.name,
            version=__version__,
            protocol_version=PROTOCOL_VERSION,
            demo_mode=hub.config.demo_mode,
            read_only=hub.config.read_only,
            max_payload_bytes=hub.config.max_payload_bytes,
            streams=[stream_info(d) for d in hub.app.streams.values()],
            environment=capture_environment(),
        )

    @router.get("/live")
    async def live() -> LiveOverview:
        return LiveOverview(
            active=len(hub.sessions),
            capacity=hub.config.max_sessions,
            resources=sampler.sample(),
            sessions=[
                LiveSessionInfo(
                    session_id=s.id,
                    stream=s.definition.name,
                    connected=s.connection is not None,
                    recording=s.recorder is not None,
                    metrics=s.metrics.snapshot(resources=False),
                )
                for s in hub.sessions.values()
            ],
        )

    @router.get("/logs")
    async def logs(
        after: int = -1,
        level: Literal["debug", "info", "warning", "error"] | None = None,
        session_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=2000)] = 500,
    ) -> list[LogEntry]:
        return hub.log.query(after=after, level=level, session_id=session_id, limit=limit)

    @router.get("/benchmarks")
    def benchmarks(limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[BenchmarkResult]:
        """Results saved by ``streamlens benchmark``, newest first."""
        return load_history(hub.app.store.root, limit=limit)

    # -- recorded sessions ---------------------------------------------------------------

    @router.get("/sessions")
    def list_sessions(
        query: Annotated[str | None, Query(max_length=200)] = None,
        status: Literal["recording", "complete", "interrupted", "failed"] | None = None,
        kind: Literal["live", "run", "replay", "import"] | None = None,
        stream: str | None = None,
        parent_id: str | None = None,
        sort: Literal["created", "name", "frames", "size", "duration"] = "created",
        order: Literal["asc", "desc"] = "desc",
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> SessionPage:
        records, total = hub.app.store.list_records(
            query=query,
            status=status,
            kind=kind,
            stream=stream,
            parent_id=parent_id,
            sort=sort,
            descending=order == "desc",
            limit=limit,
            offset=offset,
        )
        return SessionPage(total=total, sessions=records)

    @router.get("/sessions/{session_id}")
    def get_session(session_id: str) -> SessionRecord:
        return session(session_id).record

    @router.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str) -> None:
        writable()
        found = session(session_id)
        if found.status == "recording":
            raise ConfigurationError("The session is still being recorded.", hint="Stop it first.")
        found.delete()
        hub.log.add("session.deleted", f"Deleted '{found.name}'", session_id=found.id)

    @router.get("/sessions/{session_id}/frames")
    def frames(
        session_id: str,
        start: int = 0,
        end: int | None = None,
        status: Literal["ok", "error", "timeout", "dropped", "cancelled", "pending"] | None = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> list[FrameRecord]:
        found = session(session_id)
        return list(
            found.store.iter_frames(found.id, start=start, end=end, status=status, limit=limit)
        )

    @router.get("/sessions/{session_id}/timeline")
    def timeline(session_id: str) -> Timeline:
        found = session(session_id)
        points = []
        for frame in found.store.iter_frames(found.id, limit=50_000):
            point = TimelinePoint(
                seq=frame.seq,
                timestamp=frame.timestamp,
                status=frame.status,
                ms=frame.timing.processing_ms if frame.timing else None,
                queue_ms=frame.timing.queue_ms if frame.timing else None,
            )
            output = frame.output.inline if frame.output else None
            if found.record.output_kind == "predictions" and output:
                top = max(output, key=lambda p: p.get("score") or 0.0)
                point.label, point.score = top["label"], top.get("score")
            points.append(point)
        return Timeline(session_id=found.id, points=points, annotations=found.annotations())

    @router.get("/sessions/{session_id}/frames/{seq}/{side}")
    def media(session_id: str, seq: int, side: Literal["input", "output"]) -> Response:
        """The payload in a form a browser can show: image, WAV audio, or JSON."""
        frame = session(session_id).frame(seq)
        ref = frame.record.input if side == "input" else frame.record.output
        if ref is None:
            raise RecordingError(f"Frame {seq} has no recorded {side}.")
        cache = {"cache-control": "private, max-age=3600"}
        if ref.media_type in codec.IMAGE_TYPES and ref.sha256:
            data = hub.app.store.read_blob(ref.sha256)
            return Response(data, media_type=ref.media_type, headers=cache)
        value = frame.input if side == "input" else frame.output
        if isinstance(value, AudioChunk):
            return Response(codec.encode_wav(value), media_type="audio/wav", headers=cache)
        if ref.kind == "image" and isinstance(value, np.ndarray):
            return Response(codec.encode_png(value), media_type="image/png", headers=cache)
        import json

        return Response(
            json.dumps(codec.to_jsonable(value)), media_type="application/json", headers=cache
        )

    @router.post("/sessions/{session_id}/annotations", status_code=201)
    def annotate(session_id: str, body: AnnotationRequest) -> Annotation:
        writable()
        return session(session_id).annotate(body.text, seq=body.seq)

    @router.get("/sessions/{session_id}/verify")
    def verify(session_id: str) -> dict[str, Any]:
        report = session(session_id).verify()
        return {"ok": report.ok, "frames": report.frames, "problems": report.problems}

    @router.get("/sessions/{session_id}/export")
    def export(session_id: str, include_inputs: bool = True) -> FileResponse:
        found = session(session_id)
        directory = tempfile.TemporaryDirectory(prefix="streamlens-export-")
        path = found.export(Path(directory.name), include_inputs=include_inputs)
        return FileResponse(
            path,
            filename=path.name,
            media_type="application/octet-stream",
            background=BackgroundTask(directory.cleanup),
        )

    @router.post("/sessions/import", status_code=201)
    def import_session(file: UploadFile) -> SessionRecord:
        writable()
        with tempfile.TemporaryDirectory(prefix="streamlens-import-") as directory:
            path = Path(directory, "upload.slens")
            size = 0
            with path.open("wb") as target:
                while chunk := file.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > hub.config.max_import_bytes:
                        raise PayloadTooLargeError(
                            f"The upload exceeds {hub.config.max_import_bytes} bytes."
                        )
                    target.write(chunk)
            imported = import_bundle(
                path, store=hub.app.store, max_total_bytes=hub.config.max_import_bytes * 2
            )
        hub.log.add("session.imported", f"Imported '{imported.name}'", session_id=imported.id)
        return imported.record

    # -- comparison and replay -----------------------------------------------------------

    @router.get("/compare")
    def compare(baseline: str, candidate: str, tolerance: QueryTolerance) -> RegressionReport:
        return diff_sessions(session(baseline), session(candidate), tolerance=tolerance)

    @router.get("/compare/report.md")
    def compare_report(
        baseline: str, candidate: str, tolerance: QueryTolerance
    ) -> PlainTextResponse:
        from streamlens.evaluation.report import environment_markdown, regression_markdown

        report = compare(baseline, candidate, tolerance)
        environment = environment_markdown(session(candidate).record.environment)
        return _markdown(f"{regression_markdown(report)}\n{environment}\n", "regression-report.md")

    @router.get("/investigate")
    def explain(baseline: str, candidate: str, tolerance: QueryTolerance) -> Investigation:
        """Measure what sets the changed frames apart. Runs no model."""
        return investigate(session(baseline), session(candidate), tolerance=tolerance)

    @router.get("/investigate/report.md")
    def explain_report(
        baseline: str, candidate: str, tolerance: QueryTolerance
    ) -> PlainTextResponse:
        return _markdown(explain(baseline, candidate, tolerance).to_markdown(), "investigation.md")

    @router.post("/investigations", status_code=202)
    async def test_causes(body: InvestigationRequest) -> Job:
        """Investigate, and run the candidate on adjusted inputs to test each suspected cause."""
        writable()
        baseline, candidate = await asyncio.gather(
            asyncio.to_thread(session, body.baseline), asyncio.to_thread(session, body.candidate)
        )
        baseline.inputs()
        definition = hub.app.get(candidate.record.stream)

        async def work(job: Job) -> Any:
            report = await ainvestigate(
                baseline,
                candidate,
                model=definition,
                tolerance=_tolerance(body.confidence, body.labels_above),
                executors=hub.app.executors,
            )
            return report.model_dump(mode="json")

        return jobs.submit("investigation", work)

    @router.post("/sessions/{session_id}/replays", status_code=202)
    async def replay(session_id: str, body: ReplayRequest) -> Job:
        writable()
        definition = hub.app.get(body.stream)
        found = await asyncio.to_thread(session, session_id)
        found.inputs()
        options = {
            k: v
            for k, v in (("queue_size", body.queue_size), ("backpressure", body.backpressure))
            if v is not None
        }

        async def work(job: Job) -> Any:
            def progress(done: int) -> None:
                job.done = done

            result = await found.areplay(
                definition,
                start=body.start,
                end=body.end,
                mode=body.mode,
                speed=body.speed,
                name=body.name,
                tolerance=_tolerance(body.confidence),
                executors=hub.app.executors,
                on_progress=progress,
                **options,
            )
            job.session_id = result.session.id if result.session else None
            return result.report.model_dump(mode="json")

        lower = max(0, body.start or 0)
        upper = len(found) if body.end is None else min(len(found), body.end)
        job = jobs.submit("replay", work, total=max(0, upper - lower))
        hub.log.add(
            "replay.started", f"Replaying '{found.name}' through '{body.stream}'",
            session_id=found.id, job=job.id,
        )  # fmt: skip
        return job

    @router.post("/comparisons", status_code=202)
    async def compare_models(body: CompareRequest) -> Job:
        from streamlens.evaluation import acompare
        from streamlens.inputs import resolve_source

        writable()
        definitions = {name: hub.app.get(name) for name in body.streams}
        first = definitions[body.streams[0]]
        if body.session_id is not None:
            dataset: Any = await asyncio.to_thread(session, body.session_id)
            dataset.inputs()
            total = len(dataset)
        else:
            dataset = resolve_source(f"synthetic:frames={body.synthetic_frames}", kind=first.input)
            total = body.synthetic_frames

        async def work(job: Job) -> Any:
            report = await acompare(
                definitions,
                dataset,
                trials=body.trials,
                warmup=body.warmup,
                tolerance=_tolerance(body.confidence),
            )
            return report.model_dump(mode="json")

        return jobs.submit("comparison", work, total=total * body.trials * len(definitions))

    def job(job_id: str) -> Job:
        if job_id not in jobs.jobs:
            raise SessionNotFoundError(f"There is no job '{job_id}'.")
        return jobs.jobs[job_id]

    @router.get("/jobs/{job_id}")
    async def get_job(job_id: str) -> Job:
        return job(job_id)

    @router.delete("/jobs/{job_id}", status_code=204)
    async def cancel_job(job_id: str) -> None:
        writable()
        jobs.cancel(job(job_id).id)

    @router.get("/jobs/{job_id}/report.md")
    async def job_report(job_id: str) -> PlainTextResponse:
        from streamlens.evaluation import ComparisonReport
        from streamlens.evaluation.report import regression_markdown

        found = job(job_id)
        if found.status != "succeeded":
            raise RecordingError(f"The job has no report; its status is '{found.status}'.")
        if found.kind == "comparison":
            text = ComparisonReport.model_validate(found.result).to_markdown()
        elif found.kind == "investigation":
            text = Investigation.model_validate(found.result).to_markdown()
        else:
            text = regression_markdown(RegressionReport.model_validate(found.result))
        return _markdown(text, f"{found.kind}-report.md")

    return router


def _markdown(text: str, filename: str) -> PlainTextResponse:
    return PlainTextResponse(
        text,
        media_type="text/markdown",
        headers={"content-disposition": f'attachment; filename="{filename}"'},
    )
