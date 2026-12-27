from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import streamlens as sl
from streamlens.inputs import SyntheticFrames

from .conftest import need

trackio = need("trackio")


@pytest.fixture
def project(tmp_path: Path) -> str:
    return f"streamlens-test-{tmp_path.name}"


def _runs(project: str) -> list[Any]:
    return list(trackio.Api().runs(project))


def test_a_run_is_stored_locally(project: str) -> None:
    from streamlens.integrations.trackio import TrackioTracker

    tracker = TrackioTracker(project)
    tracker.start("one", {"model": "a"})
    tracker.log({"fps": 10.0}, 1)
    tracker.log({"fps": 20.0}, 2)
    tracker.finish()
    [run] = _runs(project)
    assert run.name == "one"
    with pytest.raises(RuntimeError, match="start"):
        tracker.log({"fps": 1.0}, 3)


def test_comparison_becomes_one_run_per_model(project: str) -> None:
    from streamlens.integrations.trackio import log_comparison

    def constant(frame: Any) -> int:
        return 1

    def other(frame: Any) -> int:
        return 2

    report = sl.compare({"constant": constant, "other": other}, SyntheticFrames(3), trials=1)
    log_comparison(report, project)
    assert {run.name.split("-")[0] for run in _runs(project)} == {"constant", "other"}
