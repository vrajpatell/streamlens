"""Plain-text and Markdown rendering of comparison results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from streamlens.evaluation.compare import ComparisonReport
    from streamlens.schemas.records import RegressionReport


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Align columns for a terminal; numbers are right-aligned."""
    cells = [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in [list(header), *cells]) for i in range(len(header))]

    def line(row: Sequence[str], original: Sequence[Any]) -> str:
        return "  ".join(
            cell.rjust(w) if isinstance(o, (int, float)) or _numeric(cell) else cell.ljust(w)
            for cell, w, o in zip(row, widths, original, strict=True)
        ).rstrip()

    body = [line(cell, row) for cell, row in zip(cells, rows, strict=True)]
    return "\n".join([line(list(header), header), line(["-" * w for w in widths], header), *body])


def _numeric(text: str) -> bool:
    return bool(text) and text[0].isdigit()


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in lines)


def _model_rows(report: ComparisonReport) -> tuple[list[str], list[list[str]]]:
    show_accuracy = any(m.accuracy is not None for m in report.models.values())
    header = ["model", "p50 ms", "p95 ms", "p99 ms", "items/s", "peak MB", "errors"]
    if show_accuracy:
        header.append("accuracy")
    rows = []
    for result in report.models.values():
        latency = result.latency
        peak = result.resources.peak_memory_mb
        row = [
            result.name,
            *(
                (f"{latency.p50:.3f}", f"{latency.p95:.3f}", f"{latency.p99:.3f}")
                if latency
                else ("n/a",) * 3
            ),
            f"{result.throughput:.1f}",
            f"{peak:.0f}" if peak is not None else "n/a",
            str(result.errors),
        ]
        if show_accuracy:
            row.append(f"{result.accuracy:.1%}" if result.accuracy is not None else "n/a")
        rows.append(row)
    return header, rows


def comparison_text(report: ComparisonReport) -> str:
    header, rows = _model_rows(report)
    parts = [
        f"{report.inputs} inputs, {report.trials} trial(s), {report.warmup} warmup item(s)",
        "",
        table(header, rows),
    ]
    for regression in report.regressions.values():
        parts += ["", regression_text(regression)]
    return "\n".join(parts)


def regression_text(report: RegressionReport) -> str:
    lines = [f"{report.candidate} vs {report.baseline}: {report.verdict.upper()}"]
    lines += [f"  - {reason}" for reason in report.reasons]
    if not report.reasons:
        lines.append(f"  - all {report.compared} compared outputs match within tolerance")
    if report.skipped:
        lines.append(f"  - {report.skipped} frames could not be compared")
    return "\n".join(lines)


def regression_markdown(report: RegressionReport) -> str:
    lines = [
        f"## {report.candidate} vs {report.baseline}",
        "",
        f"**Verdict: {report.verdict}**",
        "",
        *(f"- {reason}" for reason in report.reasons),
    ]
    if not report.reasons:
        lines.append(f"- All {report.compared} compared outputs match within tolerance.")
    facts = [
        ("Compared frames", report.compared),
        ("Divergent frames", report.divergent),
        ("Changed labels", report.label_changes),
        ("New errors", report.new_errors),
        (
            "Dropped (baseline / candidate)",
            f"{report.baseline_dropped} / {report.candidate_dropped}",
        ),
        ("Not comparable", report.skipped),
    ]
    if report.max_confidence_delta is not None:
        facts.append(("Largest confidence change", f"{report.max_confidence_delta:.4f}"))
    if report.max_numeric_delta is not None:
        facts.append(("Largest numeric change", f"{report.max_numeric_delta:.4g}"))
    lines += ["", markdown_table(["Measure", "Value"], facts)]
    if report.latency is not None:
        before, after = report.latency.baseline, report.latency.candidate
        lines += [
            "",
            markdown_table(
                ["Processing time", "p50 ms", "p90 ms", "p95 ms", "p99 ms", "samples"],
                [
                    [n, f"{s.p50:.3f}", f"{s.p90:.3f}", f"{s.p95:.3f}", f"{s.p99:.3f}", s.count]
                    for n, s in ((report.baseline, before), (report.candidate, after))
                ],
            ),
        ]
    if report.divergences:
        lines += [
            "",
            f"First {min(20, len(report.divergences))} of {report.divergent} divergent frames:",
            "",
            markdown_table(
                ["Frame", "Kind", "Change"],
                [[d.seq, d.kind, d.message] for d in report.divergences[:20]],
            ),
        ]
    return "\n".join(lines) + "\n"


def environment_markdown(environment: dict[str, Any]) -> str:
    packages = environment.get("packages", {})
    rows = [
        ("CPU", f"{environment.get('cpu')} ({environment.get('cpu_count')} logical cores)"),
        ("Memory", f"{environment.get('memory_gb')} GB"),
        ("Operating system", environment.get("os")),
        ("Python", environment.get("python")),
        ("StreamLens", environment.get("streamlens")),
        ("Packages", ", ".join(f"{k} {v}" for k, v in packages.items())),
    ]
    return markdown_table(["Environment", ""], rows)


def comparison_markdown(report: ComparisonReport) -> str:
    header, rows = _model_rows(report)
    parts = [
        "# Model comparison",
        "",
        f"Generated {report.created_at}. {report.inputs} inputs, {report.trials} trial(s), "
        f"{report.warmup} warmup item(s) excluded. Latency is processing time per item without "
        "queueing. Peak memory covers the whole process, including models loaded earlier.",
        "",
        markdown_table(header, rows),
    ]
    for regression in report.regressions.values():
        parts += ["", regression_markdown(regression)]
    parts += ["", environment_markdown(report.environment), ""]
    return "\n".join(parts)
