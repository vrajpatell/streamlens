"""Print the changelog section of a tag, after checking that all versions agree with it."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def npm_version(version: str) -> str:
    """``0.1.0a1`` in Python is ``0.1.0-alpha.1`` in npm."""
    names = {"a": "alpha", "b": "beta", "rc": "rc"}
    return re.sub(r"(a|b|rc)(\d+)$", lambda m: f"-{names[m[1]]}.{m[2]}", version)


def notes(tag: str) -> str:
    version = tag.removeprefix("v")
    declared = re.search(
        r'"(.+)"', (ROOT / "src/streamlens/_version.py").read_text(encoding="utf-8")
    )
    package = json.loads(
        (ROOT / "packages/typescript-client/package.json").read_text(encoding="utf-8")
    )
    if declared is None or declared[1] != version:
        sys.exit(f"Tag {tag} does not match _version.py ({declared and declared[1]}).")
    if package["version"] != npm_version(version):
        sys.exit(f"The npm package has version {package['version']}, not {npm_version(version)}.")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    section = re.search(
        rf"^## \[{re.escape(version)}\].*?\n(.*?)(?=^## \[|^\[|\Z)", changelog, re.M | re.S
    )
    if section is None or not section[1].strip():
        sys.exit(f"CHANGELOG.md has no section for {version}.")
    return section[1].strip()


if __name__ == "__main__":
    print(notes(sys.argv[1]))
