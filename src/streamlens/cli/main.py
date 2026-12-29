"""``streamlens`` command. Built on argparse to keep the core dependency-free.

Exit codes: 0 success, 1 runtime error, 2 invalid usage, 3 regression or integrity problem found,
130 interrupted.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import runpy
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from streamlens._version import __version__
from streamlens.errors import ConfigurationError, StreamLensError

if TYPE_CHECKING:
    from streamlens.core.app import App
    from streamlens.recording import Session, Store

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_FINDING, EXIT_INTERRUPTED = 0, 1, 2, 3, 130

TEMPLATES = {
    "webcam": "Webcam image classification",
    "audio": "Microphone audio processing",
    "text": "Streaming text generation",
    "benchmark": "Model benchmarking and comparison",
    "custom": "Custom inference application",
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] | None = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return EXIT_USAGE
    if isinstance(sys.stdout, io.TextIOWrapper):
        # Escape what the terminal cannot show instead of failing, as stderr does.
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        return handler(args)
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        # The reader (e.g. `head`) closed the pipe; silence the interpreter's flush at exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_OK
    except StreamLensError as exc:
        if getattr(args, "json", False):
            payload = {"error": {"code": exc.code, "message": exc.message, "hint": exc.hint}}
            print(json.dumps(payload))
        else:
            print(f"error: {exc.message}", file=sys.stderr)
            if exc.hint:
                print(f"hint: {exc.hint}", file=sys.stderr)
        return EXIT_USAGE if isinstance(exc, ConfigurationError) else EXIT_ERROR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="streamlens",
        description="Build, record, replay, and benchmark real-time ML applications.",
        epilog="Start with 'streamlens demo'. Documentation: "
        "https://github.com/vrajpatell/streamlens",
    )
    parser.add_argument("--version", action="version", version=f"streamlens {__version__}")
    commands = parser.add_subparsers(title="commands", metavar="COMMAND")

    def add(
        name: str, handler: Callable[[argparse.Namespace], int], summary: str, **kw: Any
    ) -> Any:
        sub = commands.add_parser(name, help=summary, description=summary, **kw)
        sub.set_defaults(handler=handler)
        return sub

    demo = add("demo", _demo, "Run the offline demo with synthetic inputs")
    _server_options(demo)
    demo.add_argument("--no-seed", action="store_true", help="do not record the example sessions")

    init = add("init", _init, "Create a new project from a template")
    init.add_argument("directory", nargs="?", default="streamlens-app")
    init.add_argument(
        "--template",
        choices=sorted(TEMPLATES),
        default="custom",
        help="; ".join(f"{k}: {v}" for k, v in TEMPLATES.items()),
    )
    init.add_argument("--force", action="store_true", help="overwrite existing template files")

    run = add("run", _run, "Serve the streams defined in a Python file")
    run.add_argument("app", metavar="APP.PY")
    run.add_argument("--tracking", action="store_true", help="log metrics to Trackio")
    run.add_argument("--plugin", action="append", default=[], help="enable an installed plugin")
    _server_options(run)

    serve = add("serve", _serve, "Open the dashboard for recorded sessions only")
    _server_options(serve)

    _session_commands(commands)

    replay = add("replay", _replay, "Replay a recorded session through a stream of an app")
    replay.add_argument("session", metavar="SESSION_ID")
    _app_options(replay)
    replay.add_argument("--start", type=int, help="first frame (inclusive)")
    replay.add_argument("--end", type=int, help="last frame (exclusive)")
    replay.add_argument("--mode", choices=("fast", "original"), default="fast")
    replay.add_argument("--speed", type=float, default=1.0, help="playback speed for original mode")
    replay.add_argument("--no-record", action="store_true", help="do not store the replay")
    _tolerance_options(replay)
    _output_options(replay)

    compare = add("compare", _compare, "Compare two recorded sessions, or two streams on a source")
    compare.add_argument("baseline", help="session id or name, or a stream name with --app")
    compare.add_argument("candidate", help="session id or name, or a stream name with --app")
    compare.add_argument("--app", help="Python file that defines both streams (or 'demo')")
    compare.add_argument("--source", default="synthetic", help="inputs or session used with --app")
    compare.add_argument("--fail-on-change", action="store_true", help="exit 3 on any difference")
    _tolerance_options(compare)
    _output_options(compare)
    compare.add_argument("--store", help="session store directory")

    why = add("investigate", _investigate, "Look for the reason why two recorded sessions differ")
    why.add_argument("baseline", help="session id or name")
    why.add_argument("candidate", help="session id or name of a run on the same inputs")
    why.add_argument("--app", help="Python file with the candidate, to test the causes (or 'demo')")
    why.add_argument("--stream", help="stream to test (default: the one that was recorded)")
    _tolerance_options(why)
    _output_options(why)
    why.add_argument("--store", help="session store directory")

    bench = add("benchmark", _benchmark, "Measure a stream with warmup and repeated trials")
    bench.add_argument("app", metavar="APP.PY", help="Python file, or 'demo'")
    bench.add_argument("--stream", help="stream to measure (default: the only one)")
    bench.add_argument("--source", default="synthetic")
    bench.add_argument("--inputs", type=int, default=200)
    bench.add_argument("--warmup", type=int, default=20)
    bench.add_argument("--trials", type=int, default=3)
    _output_options(bench)

    export = add("export", _export, "Write a session to a portable bundle")
    export.add_argument("session", metavar="SESSION_ID")
    export.add_argument("-o", "--output", help="file or directory")
    export.add_argument("--without-inputs", action="store_true", help="omit raw inputs")
    _store_options(export)

    imported = add("import", _import, "Validate and import a session bundle")
    imported.add_argument("bundle", metavar="FILE.slens")
    imported.add_argument("--name", help="rename the imported session")
    _store_options(imported)

    mcp = add("mcp", _mcp, "Run the read-only MCP server for coding agents (stdio)")
    mcp.add_argument("--store", help="session store directory")

    doctor = add("doctor", _doctor, "Check the installation and optional dependencies")
    doctor.add_argument("--json", action="store_true", help="machine-readable output")

    version = add("version", _version, "Print the version")
    version.add_argument("--json", action="store_true", help="machine-readable output")
    return parser


def _session_commands(commands: Any) -> None:
    summary = "List, inspect, verify, and delete recorded sessions"
    sessions = commands.add_parser("sessions", help=summary, description=summary)
    actions = sessions.add_subparsers(title="actions", metavar="ACTION", required=True)

    def add(name: str, handler: Callable[[argparse.Namespace], int], summary: str) -> Any:
        sub = actions.add_parser(name, help=summary, description=summary)
        sub.set_defaults(handler=handler)
        _store_options(sub)
        return sub

    listing = add("list", _sessions_list, "List sessions, newest first")
    listing.add_argument("--query", help="filter by name, id, or stream")
    listing.add_argument(
        "--status", choices=("recording", "complete", "interrupted", "failed"), default=None
    )
    listing.add_argument("--limit", type=int, default=50)
    inspect = add("inspect", _sessions_inspect, "Show metadata, metrics, and problem frames")
    inspect.add_argument("session", metavar="SESSION_ID")
    verify = add("verify", _sessions_verify, "Check the integrity of a session")
    verify.add_argument("session", metavar="SESSION_ID")
    delete = add("delete", _sessions_delete, "Delete a session")
    delete.add_argument("session", metavar="SESSION_ID")
    delete.add_argument("--yes", action="store_true", help="confirm the deletion")
    prune = add("prune", _sessions_prune, "Apply a retention policy")
    prune.add_argument("--max-age-days", type=float)
    prune.add_argument("--max-sessions", type=int)
    prune.add_argument("--max-mb", type=float)
    prune.add_argument("--yes", action="store_true", help="delete instead of only listing")


def _store_options(parser: Any) -> None:
    parser.add_argument("--store", help="session store directory (default: STREAMLENS_HOME)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")


def _output_options(parser: Any) -> None:
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("-o", "--output", help="also write a .md or .json report")


def _app_options(parser: Any) -> None:
    parser.add_argument("--app", required=True, help="Python file that defines the stream")
    parser.add_argument("--stream", help="stream to use (default: the only one)")
    parser.add_argument("--store", help="session store directory")


def _tolerance_options(parser: Any) -> None:
    group = parser.add_argument_group("tolerances")
    group.add_argument("--confidence", type=float, help="allowed score change (default 0.05)")
    group.add_argument(
        "--labels-above", type=float, metavar="SCORE",
        help="compare only which labels score higher than this, not scores or boxes",
    )  # fmt: skip
    group.add_argument("--absolute", type=float, help="absolute numeric tolerance")
    group.add_argument("--relative", type=float, help="relative numeric tolerance")
    group.add_argument("--latency", type=float, help="allowed median growth (default 0.25)")


def _server_options(parser: Any) -> None:
    parser.add_argument("--host", help="interface to bind (default 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port (default 7860; 0 picks a free one)")
    parser.add_argument("--allow-public", action="store_true", help="permit a non-local --host")
    parser.add_argument("--read-only", action="store_true", help="disable all modifications")
    parser.add_argument("--config", help="TOML file (default: ./streamlens.toml if present)")
    parser.add_argument("--store", help="session store directory")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")


# -- helpers -----------------------------------------------------------------------------


def _emit(args: argparse.Namespace, data: Any, text: Callable[[], str]) -> None:
    print(json.dumps(data, indent=2, default=str) if args.json else text())


def _fail(message: str, hint: str | None = None) -> NoReturn:
    raise ConfigurationError(message, hint=hint)


def _store(args: argparse.Namespace) -> Store:
    from streamlens.recording import Store

    return Store(args.store)


def _session(args: argparse.Namespace, identifier: str) -> Session:
    from streamlens.recording import load_session

    return load_session(identifier, store=_store(args))


def load_app(path: str, *, store: str | None = None, plugins: Sequence[str] = ()) -> App:
    """Execute a Python file and return the application it defines, without launching it.

    ``if __name__ == "__main__":`` blocks do not run, and calls to ``launch()`` are intercepted.
    """
    from streamlens.core import app as app_module

    if path == "demo":
        from streamlens.demo import create_demo_app

        return create_demo_app(store=store)
    target = Path(path)
    if not target.is_file():
        _fail(f"Application file not found: {path}", "Create one with 'streamlens init'.")
    scoped = app_module.App(target.stem, store=store, plugins=plugins)
    captured: list[App] = []

    def capture(self: App, **_: Any) -> None:
        captured.append(self)

    original = app_module.App.launch
    app_module.App.launch = capture  # type: ignore[method-assign]  # scripts may call launch()
    directory = str(target.resolve().parent)
    if directory not in sys.path:  # stays: processors may import sibling modules lazily
        sys.path.insert(0, directory)
    try:
        with app_module.use_app(scoped):
            namespace = runpy.run_path(str(target), run_name="__streamlens__")
    finally:
        app_module.App.launch = original  # type: ignore[method-assign]
    candidates = [*captured, *(v for v in namespace.values() if isinstance(v, app_module.App))]
    chosen = next((a for a in candidates if a.streams), scoped)
    if not chosen.streams:
        _fail(
            f"{path} does not define any streams.",
            "Decorate a function with @streamlens.stream(input=..., output=...).",
        )
    if store is not None:
        chosen._store = store
    return chosen


def _launch(
    app: App, args: argparse.Namespace, *, tracking: bool = False, demo: bool = False
) -> int:
    from streamlens.config import load_file, resolve_server
    from streamlens.server import launch

    file = load_file(args.config)
    config = resolve_server(
        file.get("server"),
        host=args.host,
        port=args.port,
        allow_public=args.allow_public or None,
        read_only=args.read_only or None,
        demo_mode=demo or None,
    )
    if file.get("runtime"):
        from streamlens.config import resolve_runtime

        app.config = resolve_runtime(file["runtime"], base=app.config)
    launch(app, config, tracking=tracking, open_browser=False if args.no_browser else None)
    return EXIT_OK


# -- commands ----------------------------------------------------------------------------


def _demo(args: argparse.Namespace) -> int:
    from streamlens.demo import create_demo_app, seed_demo_sessions

    app = create_demo_app(store=args.store)
    if not args.no_seed and seed_demo_sessions(app):
        print("Recorded the example sessions 'demo-regression'.", file=sys.stderr)
    return _launch(app, args, demo=True)


def _init(args: argparse.Namespace) -> int:
    source = Path(__file__).parent / "templates" / args.template
    target = Path(args.directory)
    files = {
        path: target / path.relative_to(source).with_suffix("")
        for path in sorted(source.rglob("*.tmpl"))
    }
    conflicts = [str(p) for p in files.values() if p.exists()]
    if conflicts and not args.force:
        _fail(f"Files already exist: {', '.join(conflicts)}", "Use --force to overwrite them.")
    for template, destination in files.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Created {TEMPLATES[args.template].lower()} project in {target}/")
    print(f"Next: cd {target} && streamlens run app.py")
    return EXIT_OK


def _run(args: argparse.Namespace) -> int:
    app = load_app(args.app, store=args.store, plugins=args.plugin)
    return _launch(app, args, tracking=args.tracking)


def _serve(args: argparse.Namespace) -> int:
    from streamlens.core.app import App

    return _launch(App("StreamLens", store=args.store), args)


def _sessions_list(args: argparse.Namespace) -> int:
    from streamlens.evaluation.report import table

    records, total = _store(args).list_records(
        query=args.query, status=args.status, limit=args.limit
    )

    def text() -> str:
        if not records:
            return "No sessions recorded yet. Try 'streamlens demo'."
        rows = [
            [
                r.id,
                r.name[:40],
                r.status,
                r.kind,
                str(r.frames),
                f"{r.duration_s:.1f}s" if r.duration_s is not None else "-",
                f"{r.storage_bytes / 2**20:.1f} MB",
            ]
            for r in records
        ]
        body = table(["ID", "NAME", "STATUS", "KIND", "FRAMES", "DURATION", "SIZE"], rows)
        more = f"\n{total - len(records)} more; use --limit." if total > len(records) else ""
        return body + more

    data = {"total": total, "sessions": [r.model_dump(mode="json") for r in records]}
    _emit(args, data, text)
    return EXIT_OK


def _sessions_inspect(args: argparse.Namespace) -> int:
    from streamlens.evaluation.report import table

    session = _session(args, args.session)
    record = session.record
    failed = [
        {"seq": f.seq, "status": f.status, "error": f.error.message if f.error else None}
        for f in session.frames(status=["error", "timeout"], limit=20)
    ]
    notes = [a.model_dump(mode="json") for a in session.annotations()]

    def text() -> str:
        c = record.counters
        lines = [
            f"{record.name}  ({record.id})",
            f"  status      {record.status}",
            f"  model       {record.model.get('name')} {record.model.get('revision', '')}".rstrip(),
            f"  stream      {record.stream}: {record.input_kind} -> {record.output_kind}",
            f"  source      {record.source or '-'}",
            f"  frames      {record.frames} ({c.completed} ok, {c.errors + c.timeouts} failed, "
            f"{c.dropped} dropped)",
            f"  inputs      {'recorded' if record.inputs_recorded else 'not recorded'}",
            f"  created     {record.created_at}",
        ]
        lines += [f"  warning     {w}" for w in record.warnings]
        if record.metrics and record.metrics.latency:
            rows = [
                [n, f"{s.p50:.3f}", f"{s.p95:.3f}", f"{s.p99:.3f}", f"{s.max:.3f}"]
                for n, s in record.metrics.latency.items()
            ]
            lines += ["", table(["stage", "p50 ms", "p95 ms", "p99 ms", "max ms"], rows)]
        lines += [f"\nframe {f['seq']} {f['status']}: {f['error']}" for f in failed]
        lines += [f"\nnote at frame {n['seq']}: {n['text']}" for n in notes]
        return "\n".join(lines)

    data = {"session": record.model_dump(mode="json"), "failed": failed, "annotations": notes}
    _emit(args, data, text)
    return EXIT_OK


def _sessions_verify(args: argparse.Namespace) -> int:
    report = _session(args, args.session).verify()
    data = {
        "session_id": report.session_id,
        "ok": report.ok,
        "frames": report.frames,
        "payloads": report.payloads,
        "problems": report.problems,
    }
    _emit(
        args,
        data,
        lambda: "\n".join(
            [f"{'ok' if report.ok else 'DAMAGED'}: {report.frames} frames, {report.payloads} "
             "payloads checked", *(f"  - {p}" for p in report.problems)]
        ),
    )  # fmt: skip
    return EXIT_OK if report.ok else EXIT_FINDING


def _sessions_delete(args: argparse.Namespace) -> int:
    session = _session(args, args.session)
    if not args.yes:
        _fail(
            f"This deletes '{session.name}' ({session.id}, {len(session)} frames) permanently.",
            "Repeat the command with --yes to confirm.",
        )
    session.delete()
    _emit(args, {"deleted": session.id}, lambda: f"Deleted {session.id}")
    return EXIT_OK


def _sessions_prune(args: argparse.Namespace) -> int:
    if args.max_age_days is None and args.max_sessions is None and args.max_mb is None:
        _fail("No policy given.", "Use --max-age-days, --max-sessions, or --max-mb.")
    store = _store(args)
    removed = store.prune(
        max_age_days=args.max_age_days,
        max_sessions=args.max_sessions,
        max_bytes=int(args.max_mb * 2**20) if args.max_mb is not None else None,
        dry_run=not args.yes,
    )
    if args.yes:
        store.collect_garbage()
    verb = "Deleted" if args.yes else "Would delete"
    _emit(
        args,
        {"dry_run": not args.yes, "sessions": [r.id for r in removed]},
        lambda: "\n".join(
            [f"{verb} {len(removed)} session(s)", *(f"  {r.id}  {r.name}" for r in removed)]
            + ([] if args.yes or not removed else ["Repeat with --yes to delete them."])
        ),
    )
    return EXIT_OK


def _tolerances(args: argparse.Namespace) -> Any:
    from streamlens.replay import Tolerance

    names = ("confidence", "labels_above", "absolute", "relative", "latency")
    return Tolerance.build(**{n: v for n in names if (v := getattr(args, n)) is not None})


def _write_report(args: argparse.Namespace, data: Any, markdown: Callable[[], str]) -> None:
    if not args.output:
        return
    path = Path(args.output)
    if path.suffix not in (".md", ".json"):
        _fail(f"Unsupported report type '{path.suffix}'.", "Use a .md or .json path.")
    path.write_text(
        markdown() if path.suffix == ".md" else json.dumps(data, indent=2, default=str),
        encoding="utf-8",
    )


def _replay(args: argparse.Namespace) -> int:
    from streamlens.evaluation.report import regression_markdown, regression_text

    session = _session(args, args.session)
    app = load_app(args.app, store=args.store)
    result = session.replay(
        app.get(args.stream),
        mode=args.mode,
        speed=args.speed,
        start=args.start,
        end=args.end,
        record=not args.no_record,
        tolerance=_tolerances(args),
    )
    stored = result.session.id if result.session else None
    data = {"replay_id": stored, "report": result.report.model_dump(mode="json")}
    _write_report(args, data, lambda: regression_markdown(result.report))
    _emit(
        args,
        data,
        lambda: regression_text(result.report) + (f"\nStored as {stored}" if stored else ""),
    )
    return EXIT_FINDING if result.report.verdict in ("regression", "inconclusive") else EXIT_OK


def _compare(args: argparse.Namespace) -> int:
    from streamlens.evaluation.report import (
        comparison_text,
        regression_markdown,
        regression_text,
    )

    if args.app:
        from streamlens.evaluation import compare
        from streamlens.inputs import resolve_source

        if args.baseline == args.candidate:
            _fail("Baseline and candidate are the same stream.", "Name two different streams.")
        app = load_app(args.app, store=args.store)
        models = {name: app.get(name) for name in (args.baseline, args.candidate)}
        kind = models[args.baseline].input
        if args.source.startswith("synthetic") or Path(args.source).exists():
            dataset: Any = resolve_source(args.source, kind=kind)
        else:
            dataset = _session(args, args.source)
        report = compare(models, dataset, tolerance=_tolerances(args))
        data = report.model_dump(mode="json")
        _write_report(args, data, report.to_markdown)
        _emit(args, data, lambda: comparison_text(report))
        regression = report.regressions[args.candidate]
    else:
        baseline, candidate = _session(args, args.baseline), _session(args, args.candidate)
        regression = baseline.diff(candidate, tolerance=_tolerances(args))
        data = regression.model_dump(mode="json")
        _write_report(args, data, lambda: regression_markdown(regression))
        _emit(args, data, lambda: regression_text(regression))
    failing = {"regression", "inconclusive", *(["changed"] if args.fail_on_change else [])}
    return EXIT_FINDING if regression.verdict in failing else EXIT_OK


def _investigate(args: argparse.Namespace) -> int:
    from streamlens.evaluation.report import investigation_text

    baseline, candidate = _session(args, args.baseline), _session(args, args.candidate)
    model = None
    if args.app:
        app = load_app(args.app, store=args.store)
        recorded = candidate.record.stream
        model = app.get(args.stream or (recorded if recorded in app.streams else None))
    elif args.stream:
        _fail("--stream needs --app.", "Name the Python file that defines the stream.")
    report = baseline.investigate(candidate, model=model, tolerance=_tolerances(args))
    data = report.model_dump(mode="json")
    _write_report(args, data, report.to_markdown)
    _emit(args, data, lambda: investigation_text(report))
    return EXIT_FINDING if report.verdict in ("regression", "inconclusive") else EXIT_OK


def _benchmark(args: argparse.Namespace) -> int:
    from streamlens.profiling.benchmark import benchmark, save_history

    app = load_app(args.app)
    result = benchmark(
        app.get(args.stream),
        args.source,
        inputs=args.inputs,
        warmup=args.warmup,
        trials=args.trials,
    )
    data = result.model_dump(mode="json")
    _write_report(args, data, result.to_markdown)
    save_history(result, app.store.root)
    _emit(args, data, result.to_text)
    return EXIT_ERROR if result.errors else EXIT_OK


def _export(args: argparse.Namespace) -> int:
    path = _session(args, args.session).export(args.output, include_inputs=not args.without_inputs)
    size = path.stat().st_size
    _emit(args, {"path": str(path), "bytes": size}, lambda: f"Wrote {path} ({size / 2**20:.1f} MB)")
    return EXIT_OK


def _import(args: argparse.Namespace) -> int:
    from streamlens.recording import import_bundle

    session = import_bundle(args.bundle, store=_store(args), name=args.name)
    _emit(
        args,
        {"id": session.id, "name": session.name, "frames": len(session)},
        lambda: f"Imported '{session.name}' as {session.id} ({len(session)} frames)",
    )
    return EXIT_OK


def _mcp(args: argparse.Namespace) -> int:
    from streamlens.mcp import serve

    serve(args.store)
    return EXIT_OK


def _doctor(args: argparse.Namespace) -> int:
    from streamlens.cli.doctor import diagnose, format_report

    report = diagnose()
    _emit(args, report, lambda: format_report(report))
    return EXIT_OK if report["ok"] else EXIT_ERROR


def _version(args: argparse.Namespace) -> int:
    from streamlens.schemas.records import RECORD_SCHEMA_VERSION

    data = {"version": __version__, "record_schema": RECORD_SCHEMA_VERSION}
    _emit(args, data, lambda: f"streamlens {__version__}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
