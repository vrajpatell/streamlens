"""Tests against real optional packages.

They are skipped when a package is not installed. The CI job that installs every extra sets
``STREAMLENS_REQUIRE_INTEGRATIONS=1``, which turns a missing package into a failure.
"""

from __future__ import annotations

import importlib
import os
import tempfile
from typing import Any

import pytest

import streamlens as sl

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# Read when Trackio is imported; keeps tests out of the developer's own tracking database.
os.environ["TRACKIO_DIR"] = tempfile.mkdtemp(prefix="streamlens-trackio-")


def need(name: str) -> Any:
    if os.environ.get("STREAMLENS_REQUIRE_INTEGRATIONS") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


def record_run(app: sl.App, stream: str, source: Any, name: str = "run") -> sl.Session:
    with sl.record(name, store=app.store) as recording:
        return recording.run(app.get(stream), source=source)
