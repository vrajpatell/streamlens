"""Hatch build hook: refuse to build a wheel that is missing the dashboard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class DashboardHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version == "editable" or os.environ.get("STREAMLENS_SKIP_FRONTEND") == "1":
            return
        index = Path(self.root, "src/streamlens/server/static/index.html")
        if not index.is_file():
            raise RuntimeError(
                "The dashboard bundle is missing. Run `npm ci && npm run build` in the repository "
                "root first, or set STREAMLENS_SKIP_FRONTEND=1 to build a wheel without the UI."
            )
