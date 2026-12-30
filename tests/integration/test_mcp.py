from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import streamlens as sl
from streamlens.demo import create_demo_app, seed_demo_sessions
from streamlens.mcp import Inspector
from streamlens.profiling.benchmark import load_history, save_history

mcp = pytest.importorskip("mcp")


@pytest.fixture
def seeded(tmp_path: Path) -> tuple[sl.Store, str, str]:
    app = create_demo_app(store=tmp_path / "store")
    baseline, candidate = seed_demo_sessions(app)
    with sl.record("broken", store=app.store) as recorder:

        def fail(value: Any) -> Any:
            raise ValueError("bad weights at /models, password=hunter2hunter2")

        recorder.run(fail, [1, 2, 3])
    return app.store, baseline, candidate


async def test_agent_workflow_in_process(seeded: tuple[sl.Store, str, str]) -> None:
    store, baseline, candidate = seeded
    from streamlens.mcp import create_server

    async with mcp.Client(create_server(store)) as client:
        tools = (await client.list_tools()).tools
        assert {t.name for t in tools} == {
            "list_sessions", "inspect_session", "get_session_metrics", "get_failed_events",
            "compare_runs", "find_first_divergence", "investigate_regression",
            "get_benchmark_results", "summarize_regressions",
        }  # fmt: skip
        assert all(t.annotations.read_only_hint and t.description for t in tools)

        async def call(name: str, **arguments: Any) -> dict[str, Any]:
            result = await client.call_tool(name, arguments)
            assert not result.is_error, result.content
            return json.loads(result.content[0].text)

        listed = await call("list_sessions")
        assert listed["total"] == 3
        details = await call("inspect_session", session=baseline)
        assert details["can_replay"] and details["model"]
        assert (await call("get_session_metrics", session=baseline))["metrics"]["latency"]
        first = await call("find_first_divergence", baseline=baseline, candidate=candidate)
        assert first["first"]["seq"] == 120
        report = await call("compare_runs", baseline=baseline, candidate=candidate)
        assert report["verdict"] == "regression" and len(report["divergences"]) <= 10
        why = await call("investigate_regression", baseline=baseline, candidate=candidate)
        assert why["suspicions"][0]["factor"] == "brightness"
        assert why["suspicions"][0]["experiment"] is None and "points" not in why["factors"][0]
        loose = await call(
            "find_first_divergence", baseline=baseline, candidate=baseline, confidence_tolerance=0.5
        )
        assert not loose["diverged"]
        labels = await call(
            "compare_runs", baseline=baseline, candidate=candidate, labels_above=0.5
        )
        assert labels["tolerance"]["labels_above"] == 0.5
        assert labels["first_divergence"]["message"] == "label 'square' became 'nothing'"
        failed = await call("get_failed_events", session="broken", limit=2)
        assert len(failed["events"]) == 2 and failed["more"]
        assert "ValueError" in failed["events"][0]["error"]["exception"]
        assert "hunter2" not in json.dumps(failed)
        summary = await call("summarize_regressions", baseline=baseline)
        assert summary["regressions"] == 1 and summary["results"][0]["first_divergence"] == 120

        missing = await client.call_tool("inspect_session", {"session": "../../etc/passwd"})
        assert missing.is_error and "Traceback" not in missing.content[0].text


async def test_stdio_server_process(seeded: tuple[sl.Store, str, str]) -> None:
    store, *_ = seeded
    parameters = mcp.StdioServerParameters(
        command=sys.executable,
        args=["-m", "streamlens", "mcp", "--store", str(store.root)],
        env=dict(os.environ),
    )
    async with mcp.Client(parameters) as client:
        result = await client.call_tool("list_sessions", {"limit": 1})
        data = json.loads(result.content[0].text)
        assert data["total"] == 3 and len(data["sessions"]) == 1


def test_media_is_never_disclosed(tmp_path: Path) -> None:
    store = sl.Store(tmp_path)
    for name, offset in (("a", 0), ("b", 90)):
        with sl.record(name, store=store) as recorder:
            recorder.run(
                lambda frame, offset=offset: np.clip(frame.astype(int) + offset, 0, 255).astype(
                    np.uint8
                ),
                sl.SyntheticFrames(3),
                output="image",
            )
    inspector = Inspector(store)
    report = inspector.compare_runs("a", "b")
    assert report["divergent"] == 3
    text = json.dumps([report, inspector.inspect_session("a")])
    assert len(text) < 20_000 and "sha256" not in text


def test_benchmark_history_round_trip(tmp_path: Path) -> None:
    result = sl.benchmark(lambda v: v, [1, 2, 3], warmup=0, name="../id entity")
    path = save_history(result, tmp_path)
    assert path.parent == tmp_path / "benchmarks"
    (path.parent / "junk.json").write_text("{")
    assert [r.name for r in load_history(tmp_path)] == [result.name]
    inspector = Inspector(sl.Store(tmp_path))
    assert inspector.get_benchmark_results()["total"] == 1
    assert inspector.get_benchmark_results(name="other")["results"] == []
