"""Plain-text and Markdown rendering of comparison results."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from streamlens.errors import ConfigurationError

if TYPE_CHECKING:
    from streamlens.evaluation.compare import ComparisonReport
    from streamlens.replay.investigate import Investigation, Suspicion
    from streamlens.schemas.records import RegressionReport


def write_report(path: str | Path, markdown: Callable[[], str], data: Any) -> Path:
    """Write ``.md`` or ``.json`` depending on the suffix."""
    target = Path(path)
    if target.suffix not in (".md", ".json"):
        raise ConfigurationError(
            f"Unsupported report type '{target.suffix}'.", hint="Use a .md or .json path."
        )
    text = markdown() if target.suffix == ".md" else json.dumps(data, indent=2, default=str)
    target.write_text(text, encoding="utf-8")
    return target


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
    def cell(value: Any) -> str:
        return " ".join(str(value).split()).replace("|", "\\|")  # error messages span lines

    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(cell, r)) + " |" for r in lines)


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


def _scope(labels_above: float | None) -> list[str]:
    """What a comparison left out."""
    if labels_above is None:
        return []
    return [f"only labels with a score above {labels_above:g} were compared"]


def regression_text(report: RegressionReport) -> str:
    lines = [f"{report.candidate} vs {report.baseline}: {report.verdict.upper()}"]
    lines += [f"  - {reason}" for reason in report.reasons]
    if not report.reasons:
        lines.append(f"  - all {report.compared} compared outputs match within tolerance")
    lines += [f"  - {note}" for note in _scope(report.tolerance.get("labels_above"))]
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
    lines += [
        f"- {note[0].upper()}{note[1:]}." for note in _scope(report.tolerance.get("labels_above"))
    ]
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


def _suspicion_lines(suspicion: Suspicion) -> list[str]:
    lines = [f"Measured: {suspicion.basis}"]
    if suspicion.experiment is not None:
        lines.append(f"Test: {suspicion.experiment.outcome}. {suspicion.experiment.summary}")
    elif suspicion.testable:
        lines.append("Not tested: run the investigation with the candidate's code to test it.")
    else:
        lines.append("Not tested: no experiment exists for this.")
    return [*lines, f"Next: {suspicion.next_step}"]


def investigation_text(report: Investigation) -> str:
    lines = [f"{report.candidate} vs {report.baseline}: {report.verdict.upper()}"]
    lines += [f"  - {reason}" for reason in report.reasons]
    lines += [f"  - {note}" for note in _scope(report.labels_above)]
    if report.suspicions:
        lines += ["", "Possible causes, most likely first:"]
    for number, suspicion in enumerate(report.suspicions, 1):
        lines.append(f"  {number}. {suspicion.title}")
        lines += [f"     {line}" for line in _suspicion_lines(suspicion)]
    if report.patterns:
        lines += ["", "What changed:"]
        lines += [
            f"  - {p.change}: {_frames(p.frames)}, first at frame {p.first}"
            for p in report.patterns
        ]
    if report.settings:
        lines += ["", "Settings that differ:"]
        lines += [f"  - {s.name}: {s.baseline} -> {s.candidate}" for s in report.settings]
    if report.limits:
        lines += ["", "Limits:", *(f"  - {limit}" for limit in report.limits)]
    return "\n".join(lines)


def _frames(count: int) -> str:
    return f"{count} frame{'' if count == 1 else 's'}"


def investigation_markdown(report: Investigation) -> str:
    """The investigation as a section that can stand alone or follow a regression report."""
    lines = [f"## Why {report.candidate} differs from {report.baseline}", ""]
    for note in _scope(report.labels_above):
        lines += [f"{note[0].upper()}{note[1:]}.", ""]
    if not report.divergent and not report.suspicions:
        return "\n".join([*lines, f"Nothing to explain; the verdict is {report.verdict}.", ""])
    if report.suspicions:
        lines += [
            "Possible causes, most likely first. Only a supported test speaks for a cause.",
            "",
        ]
    for number, suspicion in enumerate(report.suspicions, 1):
        lines += [f"{number}. **{suspicion.title}**", ""]
        lines += [f"    - {line}" for line in _suspicion_lines(suspicion)]
        lines.append("")
    if report.factors:
        rows = [
            [
                f"{f.name}{f' ({f.unit.strip()})' if f.unit.strip() else ''}",
                f"{f.changed:.4g}",
                f"{f.unchanged:.4g}",
                f"{f.separation:.2f}",
            ]
            for f in report.factors
        ]
        header = ["Property", "Changed frames", "Unchanged frames", "Separation"]
        lines += [markdown_table(header, rows), ""]
        lines += [
            "Medians. A separation of 1 means that the property tells both groups apart fully.",
            "",
        ]
    if report.patterns:
        rows = [[p.change, str(p.frames), str(p.first)] for p in report.patterns]
        lines += [markdown_table(["What changed", "Frames", "First"], rows), ""]
    if report.classes:
        rows = [[c.label, f"{c.changed} of {c.total}"] for c in report.classes]
        lines += [markdown_table(["Baseline answer", "Changed"], rows), ""]
    if report.stages:
        rows = [[s.stage, f"{s.baseline_ms:.3f}", f"{s.candidate_ms:.3f}"] for s in report.stages]
        lines += [markdown_table(["Stage", "Baseline p50 ms", "Candidate p50 ms"], rows), ""]
    if report.settings:
        rows = [[s.name, str(s.baseline), str(s.candidate)] for s in report.settings]
        lines += [markdown_table(["Setting", "Baseline", "Candidate"], rows), ""]
    if report.limits:
        lines += ["Limits:", "", *(f"- {limit}" for limit in report.limits), ""]
    if report.examples:
        lines += ["### Regression test", "", *_regression_test(report), ""]
    return "\n".join(lines)


def _regression_test(report: Investigation) -> list[str]:
    frames = ", ".join(map(str, report.examples))
    options = "start=frame, end=frame + 1, record=False"
    if report.labels_above is not None:
        options += f", tolerance=sl.Tolerance(labels_above={report.labels_above:g})"
    return [
        "If the baseline is right, this test keeps the change from coming back. It needs a bundle "
        "of the baseline from `streamlens export`, and your model in place of `my_app.model`.",
        "",
        "```python",
        "import pytest",
        "import streamlens as sl",
        "from my_app import model",
        "",
        "",
        f'@pytest.mark.parametrize("frame", [{frames}])',
        "def test_answers_like_the_baseline(frame, tmp_path):",
        '    session = sl.import_bundle("baseline.slens", store=tmp_path)',
        f"    result = session.replay(model, {options})",
        "    assert result.report.divergent == 0, result.report.reasons",
        "```",
    ]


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
