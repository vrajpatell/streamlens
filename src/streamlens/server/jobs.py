"""Background replays and comparisons started from the dashboard."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import BaseModel

from streamlens.errors import CapacityError
from streamlens.schemas.records import ErrorInfo
from streamlens.server.live import error_info
from streamlens.utils import new_id, utc_now

MAX_KEPT = 50
MAX_RUNNING = 2

JobKind = Literal["replay", "comparison", "investigation"]


class Job(BaseModel):
    id: str
    kind: JobKind
    status: Literal["running", "succeeded", "failed", "cancelled"] = "running"
    created_at: str
    done: int = 0
    total: int | None = None
    #: Id of the stored replay, for replay jobs.
    session_id: str | None = None
    result: Any = None
    error: ErrorInfo | None = None


class JobRunner:
    def __init__(self) -> None:
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def submit(
        self,
        kind: JobKind,
        work: Callable[[Job], Awaitable[Any]],
        total: int | None = None,
    ) -> Job:
        if len(self._tasks) >= MAX_RUNNING:
            raise CapacityError(
                f"{MAX_RUNNING} jobs are already running.", hint="Wait for one to finish."
            )
        job = Job(id=new_id("j-"), kind=kind, created_at=utc_now(), total=total)
        self.jobs[job.id] = job

        async def run() -> Any:
            return await work(job)

        # A callback, because a task cancelled before its first step never runs any of its code.
        def finished(task: asyncio.Task[Any]) -> None:
            self._tasks.pop(job.id, None)
            if task.cancelled():
                job.status = "cancelled"
            elif (exc := task.exception()) is not None:
                job.status, job.error = "failed", error_info(exc)
            else:
                job.status, job.result = "succeeded", task.result()

        task = asyncio.create_task(run(), name=f"streamlens-job-{job.id}")
        self._tasks[job.id] = task
        task.add_done_callback(finished)
        removable = [key for key in self.jobs if key not in self._tasks]
        for key in removable[: max(0, len(self.jobs) - MAX_KEPT)]:
            del self.jobs[key]
        return job

    def cancel(self, job_id: str) -> None:
        task = self._tasks.get(job_id)
        if task is not None:
            task.cancel()

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
