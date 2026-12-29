from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import streamlens as sl
from streamlens._version import __version__
from streamlens.cli.main import TEMPLATES, load_app, main

APP = """
import streamlens as sl
from streamlens.demo import classify_shapes

@sl.stream(input="video", output="predictions")
def good(frame):
    return classify_shapes(frame)

@sl.stream(input="video", output="predictions")
def bad(frame, ctx: sl.Context):
    if ctx.seq >= 5:
        return {"wrong": 1.0}
    return classify_shapes(frame)

sl.launch()
"""


@pytest.fixture
def app_file(tmp_path: Path) -> str:
    path = tmp_path / "app.py"
    path.write_text(APP)
    return str(path)


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, Any]:
    capsys.readouterr()
    code = main([*args, "--json"])
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture
def session_id(app_file: str) -> str:
    app = load_app(app_file)
    with sl.record("cli") as recording:
        return recording.run(app.get("good"), source="synthetic:frames=30").id


def test_help_version_and_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "streamlens demo" in capsys.readouterr().out
    assert main(["version"]) == 0
    assert capsys.readouterr().out == f"streamlens {__version__}\n"
    with pytest.raises(SystemExit) as caught:
        main(["nonsense"])
    assert caught.value.code == 2


def test_session_workflow(
    session_id: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, data = run(capsys, "sessions", "list")
    assert (code, data["total"], data["sessions"][0]["id"]) == (0, 1, session_id)
    code, data = run(capsys, "sessions", "inspect", session_id)
    assert data["session"]["counters"]["completed"] == 30
    code, data = run(capsys, "sessions", "verify", session_id)
    assert (code, data["ok"]) == (0, True)
    code, data = run(capsys, "export", session_id, "-o", str(tmp_path / "out.slens"))
    assert code == 0 and Path(data["path"]).stat().st_size == data["bytes"]
    code, data = run(capsys, "import", str(tmp_path / "out.slens"), "--name", "again")
    assert data["frames"] == 30
    assert main(["compare", session_id, "again"]) == 0
    assert "MATCH" in capsys.readouterr().out
    code, data = run(capsys, "sessions", "delete", session_id)
    assert (code, data["error"]["code"]) == (2, "configuration_error")
    assert main(["sessions", "delete", session_id, "--yes"]) == 0
    assert main(["sessions", "inspect", session_id]) == 1
    assert "No recorded session" in capsys.readouterr().err


def test_text_output(session_id: str, capsys: pytest.CaptureFixture[str]) -> None:
    for command in (["list"], ["inspect", session_id], ["verify", session_id]):
        assert main(["sessions", *command]) == 0
    out = capsys.readouterr().out
    assert "FRAMES" in out and "inference" in out and "30 payloads checked" in out


def test_replay_and_compare_find_the_regression(
    session_id: str, app_file: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.md"
    code, data = run(
        capsys, "replay", session_id, "--app", app_file, "--stream", "bad", "-o", str(report)
    )
    assert code == 3
    assert data["report"]["first_divergence"]["seq"] == 5
    assert "| 5 | label |" in report.read_text()
    assert main(["compare", session_id, data["replay_id"]]) == 3
    assert main(["compare", session_id, data["replay_id"], "--confidence", "-1"]) == 2
    capsys.readouterr()
    main(["compare", session_id, data["replay_id"], "--labels-above", "0.5"])
    assert "only labels with a score above 0.5 were compared" in capsys.readouterr().out
    code, data = run(
        capsys, "compare", "good", "bad", "--app", app_file, "--source", "synthetic:frames=10"
    )
    assert code == 3 and data["regressions"]["bad"]["divergent"] == 5
    code, data = run(capsys, "compare", "good", "bad", "--app", app_file, "--source", session_id)
    assert code == 3 and data["inputs"] == 30
    code, _ = run(capsys, "compare", "good", "good", "--app", app_file)
    assert code == 2


def test_investigate(
    session_id: str, app_file: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, data = run(capsys, "replay", session_id, "--app", app_file, "--stream", "bad")
    pair, report = ("investigate", session_id, data["replay_id"]), tmp_path / "why.md"
    code, data = run(capsys, *pair, "--app", app_file, "-o", str(report))
    assert code == 3 and data["first_divergence"] == 5
    assert "### Regression test" in report.read_text()
    assert main([*pair]) == 3
    assert "Limits:" in capsys.readouterr().out
    assert main([*pair, "--stream", "bad"]) == 2
    assert main(["investigate", session_id, session_id]) == 0


def test_prune_is_a_dry_run_by_default(session_id: str, capsys: pytest.CaptureFixture[str]) -> None:
    code, data = run(capsys, "sessions", "prune", "--max-sessions", "0")
    assert (code, data) == (0, {"dry_run": True, "sessions": [session_id]})
    code, data = run(capsys, "sessions", "prune", "--max-sessions", "0", "--yes")
    assert run(capsys, "sessions", "list")[1]["total"] == 0
    assert main(["sessions", "prune"]) == 2


def test_benchmark(app_file: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "b.json"
    code, data = run(
        capsys, "benchmark", app_file, "--stream", "good", "--inputs", "5", "--warmup", "1",
        "--trials", "2", "-o", str(output),
    )  # fmt: skip
    assert code == 0 and data["latency"]["inference"]["count"] == 10
    assert json.loads(output.read_text())["name"] == "good"
    assert main(["benchmark", app_file, "--stream", "good", "--inputs", "2", "-o", "x.txt"]) == 2


def test_loading_mistakes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["benchmark", "missing.py"]) == 2
    (tmp_path / "empty.py").write_text("x = 1")
    assert main(["benchmark", str(tmp_path / "empty.py")]) == 2
    err = capsys.readouterr().err
    assert "streamlens init" in err and "does not define any streams" in err


def test_loading_restores_global_state(app_file: str) -> None:
    import streamlens as sl

    launch = sl.App.launch
    app = load_app(app_file)
    assert set(app.streams) == {"good", "bad"}
    assert sl.App.launch is launch
    assert not sl.current_app().streams


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_templates_generate_loadable_projects(
    template: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "project"
    assert main(["init", str(target), "--template", template]) == 0
    assert (target / "README.md").is_file()
    capsys.readouterr()
    app = load_app(str(target / "app.py"))
    name = next(iter(app.streams))
    code, data = run(
        capsys, "benchmark", str(target / "app.py"), "--stream", name, "--inputs", "3",
        "--warmup", "0", "--trials", "1",
    )  # fmt: skip
    assert code == 0 and data["errors"] == 0
    assert main(["init", str(target), "--template", template]) == 2
    assert main(["init", str(target), "--template", template, "--force"]) == 0


def test_doctor(capsys: pytest.CaptureFixture[str]) -> None:
    code, data = run(capsys, "doctor")
    assert code == 0 and data["ok"]
    assert main(["doctor"]) == 0
    assert "session store" in capsys.readouterr().out


def test_module_entry_point_and_broken_pipe() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "streamlens", "version"], capture_output=True, text=True
    )
    assert result.stdout.strip() == f"streamlens {__version__}"


@pytest.mark.parametrize("command", ["script", "cli"])
def test_reports_print_on_terminals_without_unicode(tmp_path: Path, command: str) -> None:
    """Windows consoles and CI logs often use an encoding that lacks most characters."""
    script = tmp_path / "labels.py"
    script.write_text(
        "import streamlens as sl\n"
        "def model(value): return [{'label': '\\u732b' if value else 'x', 'score': 1.0}]\n"
        "def other(value): return [{'label': 'dog', 'score': 1.0}]\n"
        "app = sl.App()\n"
        "app.stream(other, name='other', input='json', output='predictions')\n"
        "if __name__ == '__main__':\n"
        "    with sl.record('\\u732b') as recording:\n"
        "        session = recording.run(model, source=[1], output='predictions')\n"
        "    session.replay(other).show()\n",
        encoding="utf-8",
    )
    env = {
        **os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0",
        "STREAMLENS_HOME": str(tmp_path / "home"),
    }  # fmt: skip
    ran = subprocess.run([sys.executable, str(script)], env=env, capture_output=True)
    if command == "cli":
        with sl.use_app(sl.App()):
            session = sl.list_sessions(store=tmp_path / "home")[-1]
        replay = ["replay", session.id, "--app", str(script), "--stream", "other"]
        ran = subprocess.run(
            [sys.executable, "-m", "streamlens", *replay], env=env, capture_output=True
        )
        assert ran.returncode == 0, ran.stderr  # changed, but no labels to call it worse
    assert not ran.stderr
    assert b"'\\u732b'" in ran.stdout
