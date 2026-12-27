"""Run the Python code of the documentation, and check commands and links.

Blocks of one page run in order and share their variables. A comment such as
``<!-- needs: gradio -->`` before a block skips it when that package is missing; ``needs: hub``
marks code that downloads a model. It is only compiled, unless ``STREAMLENS_TEST_HUB=1``.
"""

from __future__ import annotations

import os
import re
import shlex
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest

import streamlens as sl
from streamlens.cli.main import build_parser

ROOT = Path(__file__).parents[2]
PAGES = sorted([ROOT / "README.md", *(ROOT / "docs").rglob("*.md")])
BLOCK = re.compile(r"(?:<!-- needs: (\w+) -->\n)?^```(\w+)[^\n]*\n(.*?)^```", re.M | re.S)
LINK = re.compile(r"\]\((?!https?:|#|mailto:)([^)#\s]+)(?:#[^)]*)?\)")


def blocks(page: Path, language: str) -> list[tuple[str, str]]:
    return [
        (m[1] or "", m[3])
        for m in BLOCK.finditer(page.read_text(encoding="utf-8"))
        if m[2] == language
    ]


def available(needs: str) -> bool:
    if needs == "hub":
        return os.environ.get("STREAMLENS_TEST_HUB") == "1"
    return not needs or find_spec(needs) is not None


def name(page: Path) -> str:
    return page.relative_to(ROOT).as_posix()


@pytest.mark.parametrize("page", [p for p in PAGES if blocks(p, "python")], ids=name)
def test_python_blocks(page: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import threading

    monkeypatch.setenv("STREAMLENS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRACKIO_DIR", str(tmp_path / "trackio"))
    monkeypatch.chdir(tmp_path)
    launched: list[Any] = []
    monkeypatch.setattr(sl, "launch", lambda **options: launched.append(options))
    problems: list[BaseException] = []

    def run() -> None:
        # In a thread, because pages may call asyncio.run or enable a default application.
        namespace: dict[str, Any] = {"__name__": "docs"}
        with sl.use_app(sl.App()):
            for needs, code in blocks(page, "python"):
                compiled = compile(code, name(page), "exec")
                if not available(needs):
                    continue
                try:
                    exec(compiled, namespace)
                except BaseException as exc:
                    exc.add_note(f"In this block of {name(page)}:\n{code}")
                    problems.append(exc)
                    return

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(120)
    asyncio.set_event_loop(None)
    if problems:
        raise problems[0]


@pytest.mark.parametrize(
    "page", [*PAGES, *ROOT.glob("*.md"), ROOT / "examples/README.md"], ids=name
)
def test_commands_and_links(page: Path) -> None:
    parser = build_parser()
    for _, script in blocks(page, "bash"):
        for line in script.replace("\\\n", " ").splitlines():
            words = shlex.split(line, comments=True)
            while words and re.match(r"[A-Z_]+=", words[0]):
                words.pop(0)
            if words[:1] == ["streamlens"]:
                parser.parse_args(words[1 : words.index("|") if "|" in words else None])
    for target in LINK.findall(page.read_text(encoding="utf-8")):
        assert (page.parent / target).exists(), f"{name(page)} links to missing {target}"
    for path in re.findall(
        r"github\.com/vrajpatell/streamlens/(?:blob|tree)/main/([^)#\s\"]+)",
        page.read_text(encoding="utf-8"),
    ):
        assert (ROOT / path).exists(), f"{name(page)} links to missing {path}"


def test_example_configuration_shows_the_defaults() -> None:
    from streamlens.config import RuntimeConfig, ServerConfig, load_file

    data = load_file(ROOT / "streamlens.example.toml")
    assert RuntimeConfig.build(**data["runtime"]) == RuntimeConfig()
    assert ServerConfig.build(**data["server"]) == ServerConfig()
