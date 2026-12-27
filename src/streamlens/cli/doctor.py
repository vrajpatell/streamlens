"""Installation diagnostics."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

from streamlens.config import home_dir
from streamlens.profiling.environment import capture_environment, package_version

#: extra name -> (import name, distribution name) pairs
EXTRAS = {
    "ui": [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("websockets", "websockets"),
        ("PIL", "pillow"),
        ("psutil", "psutil"),
    ],
    "video": [("av", "av")],
    "audio": [("av", "av")],
    "huggingface": [
        ("transformers", "transformers"),
        ("torch", "torch"),
        ("huggingface_hub", "huggingface-hub"),
        ("datasets", "datasets"),
    ],
    "gradio": [("gradio", "gradio")],
    "webrtc": [("fastrtc", "fastrtc")],
    "tracking": [("trackio", "trackio")],
    "onnx": [("onnxruntime", "onnxruntime")],
    "mcp": [("mcp", "mcp")],
}


def diagnose() -> dict[str, Any]:
    """Check everything a new user could trip over. Optional gaps are not failures."""
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str, *, required: bool = True, fix: str = "") -> None:
        checks.append({"name": name, "ok": ok, "required": required, "detail": detail, "fix": fix})

    version = ".".join(map(str, sys.version_info[:3]))
    check("python", sys.version_info >= (3, 11), version, fix="Install Python 3.11 or newer.")

    owner = _import_owner()
    check(
        "package",
        owner != "streamlens",
        "provided by streamlens-ml" if owner != "streamlens" else "shadowed by another project",
        fix="The unrelated PyPI project 'streamlens' uses the same import name. "
        "Run: pip uninstall streamlens && pip install --force-reinstall streamlens-ml",
    )

    home = home_dir()
    writable, detail = _writable(home)
    check("session store", writable, detail, fix="Set STREAMLENS_HOME to a writable directory.")

    static = Path(__file__).parents[1] / "server" / "static" / "index.html"
    check(
        "dashboard",
        static.is_file(),
        "bundled" if static.is_file() else "not built",
        required=False,
        fix="In a source checkout run: npm ci && npm run build",
    )
    for extra, packages in EXTRAS.items():
        missing = [dist for module, dist in packages if importlib.util.find_spec(module) is None]
        present = [f"{d} {package_version(d)}" for _, d in packages if d not in missing]
        check(
            f"extra: {extra}",
            not missing,
            ", ".join(present) if not missing else f"missing {', '.join(missing)}",
            required=False,
            fix=f'pip install "streamlens-ml[{extra}]"',
        )
    return {
        "ok": all(c["ok"] for c in checks if c["required"]),
        "checks": checks,
        "environment": capture_environment(),
    }


def _import_owner() -> str | None:
    """Detect the unrelated distribution that installs the same import package."""
    try:
        files = metadata.distribution("streamlens").files or []
    except metadata.PackageNotFoundError:
        return None
    return "streamlens" if any(str(f).startswith("streamlens/") for f in files) else None


def _writable(path: Path) -> tuple[bool, str]:
    existing = path
    while not existing.exists() and existing != existing.parent:
        existing = existing.parent
    try:
        with tempfile.TemporaryFile(dir=existing):
            pass
    except OSError as exc:
        return False, f"{path}: {exc.strerror or exc}"
    return os.access(existing, os.W_OK), str(path)


def format_report(report: dict[str, Any]) -> str:
    lines = []
    for item in report["checks"]:
        mark = "ok  " if item["ok"] else "FAIL" if item["required"] else "--  "
        lines.append(f"[{mark}] {item['name']:<20} {item['detail']}")
        if not item["ok"] and item["fix"]:
            lines.append(f"       {'':<20} {item['fix']}")
    env = report["environment"]
    lines += ["", f"{env['os']}, {env['cpu_count']} cores, streamlens {env['streamlens']}"]
    return "\n".join(lines)
