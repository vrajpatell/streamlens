"""Persistent and REST-visible records. These models are the source of the TypeScript types."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RECORD_SCHEMA_VERSION = 1

FrameStatus = Literal["ok", "error", "timeout", "dropped", "cancelled", "pending"]
SessionStatus = Literal["recording", "complete", "interrupted", "failed"]


class Record(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Timing(Record):
    """Durations in milliseconds, measured on the server with a monotonic clock."""

    queue_ms: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    #: Acceptance to completion, including queue wait.
    total_ms: float = 0.0
    #: Processing start to first streamed output. Only set for generators.
    first_output_ms: float | None = None
    #: User-defined sections recorded with ``ctx.stage(name)``.
    stages: dict[str, float] = Field(default_factory=dict)

    @property
    def processing_ms(self) -> float:
        """Pipeline time without queue wait; the fair basis for comparing models."""
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms


class ErrorInfo(Record):
    code: str
    message: str
    exception: str | None = None
    traceback: str | None = None


class PayloadRef(Record):
    """A stored value: small JSON inline, everything else by content hash."""

    kind: str
    media_type: str
    size: int
    sha256: str | None = None
    inline: Any = None
    meta: dict[str, Any] = Field(default_factory=dict)


class Annotation(Record):
    id: int | None = None
    seq: int | None = None
    text: str
    value: Any = None
    created_at: str = ""


class FrameRecord(Record):
    """Everything known about one input and its result."""

    seq: int
    trace_id: str
    status: FrameStatus = "pending"
    #: Seconds since the session started, on the input timeline.
    timestamp: float = 0.0
    label: Any = None
    input: PayloadRef | None = None
    #: Digest of the decoded value the processor received; proves replay input fidelity.
    input_digest: str | None = None
    output: PayloadRef | None = None
    chunks: int = 0
    timing: Timing | None = None
    error: ErrorInfo | None = None
    drop_reason: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class Counters(Record):
    received: int = 0
    accepted: int = 0
    completed: int = 0
    errors: int = 0
    timeouts: int = 0
    dropped: int = 0
    cancelled: int = 0
    sampled_out: int = 0
    duplicates: int = 0
    out_of_order: int = 0
    #: Sequence numbers never received, e.g. frames the client skipped.
    gaps: int = 0


class Summary(Record):
    """Descriptive statistics. Percentiles use linear interpolation."""

    count: int
    mean: float
    median: float
    std: float
    min: float
    max: float
    p50: float
    p90: float
    p95: float
    p99: float


class ResourceUsage(Record):
    """Process-level usage. ``None`` means the platform cannot report the value."""

    cpu_percent: float | None = None
    memory_mb: float | None = None
    peak_memory_mb: float | None = None
    gpu_memory_mb: float | None = None


class MetricsSnapshot(Record):
    """Aggregated measurements for one session over the recent window."""

    elapsed_s: float
    counters: Counters
    queue_depth: int
    queue_capacity: int
    queue_high_watermark: int
    #: Completed items per second over the last few seconds.
    fps: float
    #: Completed items divided by total elapsed time.
    throughput: float
    dropped_ratio: float
    error_rate: float
    tokens_per_second: float | None = None
    #: Keyed by stage: total, processing, queue, preprocess, inference, postprocess, ...
    latency: dict[str, Summary] = Field(default_factory=dict)
    resources: ResourceUsage = Field(default_factory=ResourceUsage)
    #: Values of plugin metrics by name.
    custom: dict[str, float | None] = Field(default_factory=dict)


class SessionRecord(Record):
    schema_version: int = RECORD_SCHEMA_VERSION
    id: str
    name: str
    status: SessionStatus = "recording"
    kind: Literal["live", "run", "replay", "import"] = "run"
    parent_id: str | None = None
    created_at: str
    duration_s: float | None = None
    stream: str
    input_kind: str
    output_kind: str
    source: str = ""
    model: dict[str, Any] = Field(default_factory=dict)
    preprocessing: list[dict[str, Any]] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = None
    tags: list[str] = Field(default_factory=list)
    inputs_recorded: bool = False
    consent: bool = False
    frames: int = 0
    counters: Counters = Field(default_factory=Counters)
    metrics: MetricsSnapshot | None = None
    storage_bytes: int = 0
    warnings: list[str] = Field(default_factory=list)


class Divergence(Record):
    """One frame whose candidate output differs from the baseline."""

    seq: int
    kind: str
    message: str
    baseline: Any = None
    candidate: Any = None
    delta: float | None = None


class LatencyComparison(Record):
    baseline: Summary
    candidate: Summary
    #: Candidate divided by baseline median. Above 1.0 is slower.
    median_ratio: float
    p95_ratio: float
    regression: bool


class RegressionReport(Record):
    """Result of comparing two runs over the same inputs."""

    baseline: str
    candidate: str
    compared: int
    #: Frames in only one run, or whose baseline produced no output to compare against.
    skipped: int
    divergent: int
    first_divergence: Divergence | None = None
    #: The first entries only; ``divergent`` always holds the full count.
    divergences: list[Divergence] = Field(default_factory=list)
    #: Runs of divergent frames as inclusive ``[first, last]`` sequence numbers, at most 1000.
    divergent_ranges: list[tuple[int, int]] = Field(default_factory=list)
    label_changes: int = 0
    max_confidence_delta: float | None = None
    max_numeric_delta: float | None = None
    new_errors: int = 0
    baseline_dropped: int = 0
    candidate_dropped: int = 0
    input_mismatches: int = 0
    latency: LatencyComparison | None = None
    baseline_accuracy: float | None = None
    candidate_accuracy: float | None = None
    tolerance: dict[str, Any] = Field(default_factory=dict)
    #: ``inconclusive`` means that no frame could be compared.
    verdict: Literal["match", "changed", "regression", "inconclusive"] = "match"
    reasons: list[str] = Field(default_factory=list)
