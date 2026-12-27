from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

import pytest

import streamlens as sl
from streamlens.core import app as app_module


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    """Run ``async def`` tests and fail if they leave tasks behind."""
    if not inspect.iscoroutinefunction(pyfuncitem.obj):
        return None
    names = pyfuncitem._fixtureinfo.argnames
    kwargs = {name: pyfuncitem.funcargs[name] for name in names}

    async def runner() -> None:
        await asyncio.wait_for(pyfuncitem.obj(**kwargs), timeout=60)
        leftovers = [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and task.get_name().startswith("streamlens")
        ]
        assert not leftovers, f"leaked tasks: {leftovers}"

    asyncio.run(runner())
    return True


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    """Every test gets its own store and default application."""
    monkeypatch.setenv("STREAMLENS_HOME", str(tmp_path / "home"))
    yield
    app_module.reset()


@pytest.fixture
def store(tmp_path: Path) -> sl.Store:
    return sl.Store(tmp_path / "store")
