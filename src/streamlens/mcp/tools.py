"""The questions an agent can ask. Independent of the MCP SDK."""

from __future__ import annotations

from typing import Any, Literal

from streamlens.profiling.benchmark import load_history
from streamlens.recording import Session, Store, load_session
from streamlens.replay import Tolerance, diff_sessions
from streamlens.schemas.records import FrameRecord, RegressionReport, SessionRecord

MAX_ITEMS = 100
MAX_TEXT = 300


class Inspector:
    """Read-only questions about one session store."""

    def __init__(self, store: Store) -> None:
        self._store = store

    def _session(self, session: str) -> Session:
        return load_session(session, store=self._store)

    def list_sessions(
        self,
        query: str | None = None,
        status: Literal["recording", "complete", "interrupted", "failed"] | None = None,
        kind: Literal["live", "run", "replay", "import"] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """List recorded sessions, newest first. `query` matches names, ids, and streams."""
        records, total = self._store.list_records(
            query=query, status=status, kind=kind, limit=_clamp(limit)
        )
        return {"total": total, "sessions": [_overview(r) for r in records]}

    def inspect_session(self, session: str) -> dict[str, Any]:
        """Describe one session: model, configuration, environment, counters, and notes.

        `session` is a session id or name.
        """
        found = self._session(session)
        record = found.record
        return {
            **_overview(record),
            "input_kind": record.input_kind,
            "output_kind": record.output_kind,
            "inputs_recorded": record.inputs_recorded,
            "can_replay": record.inputs_recorded,
            "model": record.model,
            "preprocessing": record.preprocessing,
            "config": record.config,
            "environment": record.environment,
            "counters": record.counters.model_dump(),
            "annotations": [
                {"seq": a.seq, "text": _short(a.text)} for a in found.annotations()[:MAX_ITEMS]
            ],
            "warnings": record.warnings,
        }

    def get_session_metrics(self, session: str) -> dict[str, Any]:
        """Latency percentiles in milliseconds, throughput, drops, and memory of a session."""
        found = self._session(session)
        metrics = found.metrics
        return {
            "session": found.id,
            "name": found.name,
            "metrics": metrics.model_dump(mode="json") if metrics else None,
        }

    def get_failed_events(self, session: str, limit: int = 20) -> dict[str, Any]:
        """Frames that failed, timed out, were cancelled, or were dropped, with the reason."""
        found = self._session(session)
        failed = list(
            found.store.iter_frames(
                found.id,
                status=["error", "timeout", "cancelled", "dropped"],
                limit=_clamp(limit) + 1,
            )
        )
        shown = failed[: _clamp(limit)]
        return {
            "session": found.id,
            "events": [_failure(frame) for frame in shown],
            "more": len(failed) > len(shown),
        }

    def compare_runs(
        self,
        baseline: str,
        candidate: str,
        confidence_tolerance: float | None = None,
        labels_above: float | None = None,
    ) -> dict[str, Any]:
        """Compare two sessions recorded from the same inputs, frame by frame.

        For object detectors, `labels_above=0.7` compares only which labels score higher than that.
        """
        report = self._diff(baseline, candidate, _tolerance(confidence_tolerance, labels_above))
        data = report.model_dump(mode="json")
        data["divergences"] = [_divergence(d) for d in data["divergences"][:10]]
        data["first_divergence"] = _divergence(data["first_divergence"])
        return data

    def find_first_divergence(
        self,
        baseline: str,
        candidate: str,
        confidence_tolerance: float | None = None,
        labels_above: float | None = None,
    ) -> dict[str, Any]:
        """The earliest frame where the candidate's output differs from the baseline's."""
        report = self._diff(baseline, candidate, _tolerance(confidence_tolerance, labels_above))
        first = report.first_divergence
        return {
            "diverged": first is not None,
            "compared": report.compared,
            "divergent": report.divergent,
            "first": _divergence(first.model_dump(mode="json")) if first else None,
        }

    def investigate_regression(
        self,
        baseline: str,
        candidate: str,
        confidence_tolerance: float | None = None,
        labels_above: float | None = None,
    ) -> dict[str, Any]:
        """What sets the frames that changed apart from the others, and possible causes.

        Suspicions are correlations, not proof. A person can test them with
        `streamlens investigate BASELINE CANDIDATE --app APP.PY`.
        """
        report = self._session(baseline).investigate(
            self._session(candidate), tolerance=_tolerance(confidence_tolerance, labels_above)
        )
        data = report.model_dump(mode="json", exclude={"factors": {"__all__": {"points"}}})
        for part in ("patterns", "settings"):
            data[part] = [_short(entry) for entry in data[part]]
        return data

    def get_benchmark_results(self, name: str | None = None, limit: int = 10) -> dict[str, Any]:
        """Saved results of `streamlens benchmark`, newest first, with hardware details."""
        results = [
            r for r in load_history(self._store.root, limit=500) if name is None or r.name == name
        ]
        return {
            "total": len(results),
            "results": [r.model_dump(mode="json") for r in results[: _clamp(limit)]],
        }

    def summarize_regressions(self, baseline: str, limit: int = 20) -> dict[str, Any]:
        """Compare a session with every replay of it and list verdicts, worst first."""
        source = self._session(baseline)
        replays, total = self._store.list_records(
            parent_id=source.id, kind="replay", status="complete", limit=_clamp(limit)
        )
        rows = []
        for record in replays:
            report = diff_sessions(source, Session(self._store, record))
            first = report.first_divergence
            rows.append(
                {
                    "candidate": record.id,
                    "name": record.name,
                    "stream": record.stream,
                    "verdict": report.verdict,
                    "reasons": report.reasons,
                    "divergent": report.divergent,
                    "compared": report.compared,
                    "first_divergence": first.seq if first else None,
                    "median_latency_ratio": report.latency.median_ratio if report.latency else None,
                }
            )
        order = {"regression": 0, "inconclusive": 1, "changed": 2, "match": 3}
        rows.sort(key=lambda row: order[str(row["verdict"])])
        return {
            "baseline": source.id,
            "name": source.name,
            "replays": total,
            "regressions": sum(row["verdict"] == "regression" for row in rows),
            "results": rows,
        }

    def _diff(self, baseline: str, candidate: str, tolerance: Tolerance) -> RegressionReport:
        return diff_sessions(
            self._session(baseline),
            self._session(candidate),
            tolerance=tolerance,
        )


TOOLS = (
    "list_sessions",
    "inspect_session",
    "get_session_metrics",
    "get_failed_events",
    "compare_runs",
    "find_first_divergence",
    "investigate_regression",
    "get_benchmark_results",
    "summarize_regressions",
)


def _tolerance(confidence: float | None, labels_above: float | None) -> Tolerance:
    given = {"confidence": confidence, "labels_above": labels_above}
    return Tolerance.build(**{name: value for name, value in given.items() if value is not None})


def _clamp(limit: int) -> int:
    return max(1, min(limit, MAX_ITEMS))


def _short(value: Any) -> Any:
    """Shorten text and cut large containers; agents need the gist, not the payload."""
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + "…"
    if isinstance(value, dict):
        return {str(k)[:MAX_TEXT]: _short(v) for k, v in list(value.items())[:20]}
    if isinstance(value, list):
        return [_short(v) for v in value[:10]]
    return value


def _divergence(data: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if data is None else {k: _short(v) for k, v in data.items()}


def _overview(record: SessionRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "name": record.name,
        "stream": record.stream,
        "status": record.status,
        "kind": record.kind,
        "parent_id": record.parent_id,
        "created_at": record.created_at,
        "duration_s": record.duration_s,
        "frames": record.frames,
        "errors": record.counters.errors + record.counters.timeouts,
        "dropped": record.counters.dropped,
    }


def _failure(frame: FrameRecord) -> dict[str, Any]:
    return {
        "seq": frame.seq,
        "trace_id": frame.trace_id,
        "status": frame.status,
        "timestamp_s": frame.timestamp,
        "reason": frame.drop_reason,
        "error": {k: _tail(v) for k, v in frame.error.model_dump().items()}
        if frame.error
        else None,
    }


def _tail(value: str | None) -> str | None:
    """The end of a traceback holds the cause."""
    return value if value is None or len(value) <= 2000 else "…" + value[-2000:]
