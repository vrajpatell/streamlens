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


class Job(BaseModel):
    id: str
    kind: Literal["replay", "comparison"]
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
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def submit(
        self,
        kind: Literal["replay", "comparison"],
        work: Callable[[Job], Awaitable[Any]],
        total: int | None = None,
    ) -> Job:
        if len(self._tasks) >= MAX_RUNNING:
            raise CapacityError(
                f"{MAX_RUNNING} jobs are already running.", hint="Wait for one to finish."
            )
        job = Job(id=new_id("j-"), kind=kind, created_at=utc_now(), total=total)
        self.jobs[job.id] = job
        while len(self.jobs) > MAX_KEPT:
            oldest = next(iter(self.jobs))
            if oldest in self._tasks:
                break
            self.jobs.popitem(last=False)

        async def run() -> None:
            try:
                job.result = await work(job)
                job.status = "succeeded"
            except asyncio.CancelledError:
                job.status = "cancelled"
            except Exception as exc:
                job.status, job.error = "failed", error_info(exc)
            finally:
                self._tasks.pop(job.id, None)

        self._tasks[job.id] = asyncio.create_task(run(), name=f"streamlens-job-{job.id}")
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
