"""Fail unless every CI job of a workflow run succeeded.

Reads the answer of GitHub's "list jobs for a workflow run" endpoint. In a reusable workflow the
run also contains jobs of the caller; only those next to the gate are checked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

GATE = "ci-passed"


def problems(jobs: list[dict[str, Any]]) -> list[str]:
    """Describe the jobs that did not succeed."""
    prefix = next(
        (job["name"].removesuffix(GATE) for job in jobs if job["name"].endswith(GATE)), None
    )
    if prefix is None:
        return [f"there is no job '{GATE}' in this run"]
    checked = [
        job for job in jobs if job["name"].startswith(prefix) and job["name"] != prefix + GATE
    ]
    if not checked:
        return ["there are no jobs to check"]
    return [
        f"{job['name']}: {job['conclusion'] or job['status']}"
        for job in checked
        if job["conclusion"] != "success"
    ]


def main(path: str) -> int:
    answer = json.loads(Path(path).read_text(encoding="utf-8"))
    found = problems(answer["jobs"])
    if len(answer["jobs"]) < answer["total_count"]:
        found.append(f"only {len(answer['jobs'])} of {answer['total_count']} jobs were listed")
    print("\n".join(found) or f"All {len(answer['jobs']) - 1} other jobs succeeded")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
