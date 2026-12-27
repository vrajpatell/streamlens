"""Local experiment tracking with Trackio (``pip install "streamlens-ml[tracking]"``)."""

from __future__ import annotations

from typing import Any

from streamlens.utils import require


class TrackioTracker:
    """Log each streaming session as a Trackio run.

    Uses only ``trackio.init`` and the public methods of the returned run, so concurrent
    sessions never share Trackio's module-level "current run". Data stays local unless you pass
    ``space_id`` or another remote option in ``init_options``.
    """

    def __init__(self, project: str, *, group: str | None = None, **init_options: Any) -> None:
        self.project = project
        self.group = group
        self._options = init_options
        self._run: Any = None

    def start(self, name: str, config: dict[str, Any]) -> None:
        trackio = require("trackio", extra="tracking", feature="Trackio tracking")
        self._run = trackio.init(
            project=self.project, name=name, group=self.group, config=config, **self._options
        )

    def log(self, metrics: dict[str, float], step: int) -> None:
        if self._run is None:
            raise RuntimeError("start() must be called before log()")
        self._run.log(metrics, step=step)

    def finish(self) -> None:
        if self._run is not None:
            run, self._run = self._run, None
            run.finish()


def log_comparison(report: Any, project: str, **init_options: Any) -> None:
    """Store a :class:`~streamlens.ComparisonReport` as one Trackio run per model."""
    for name, result in report.models.items():
        tracker = TrackioTracker(project, group=f"compare-{report.created_at}", **init_options)
        tracker.start(
            f"{name}-{report.created_at}", {"baseline": report.baseline, "inputs": report.inputs}
        )
        metrics: dict[str, float] = {"throughput": result.throughput, "errors": result.errors}
        if result.latency is not None:
            metrics |= {
                f"latency/{p}_ms": getattr(result.latency, p) for p in ("p50", "p95", "p99")
            }
        if result.accuracy is not None:
            metrics["accuracy"] = result.accuracy
        regression = report.regressions.get(name)
        if regression is not None:
            metrics["divergent_frames"] = regression.divergent
            if regression.first_divergence is not None:
                metrics["first_divergence"] = regression.first_divergence.seq
        tracker.log(metrics, 0)
        tracker.finish()
