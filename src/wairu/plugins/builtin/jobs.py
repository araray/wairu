"""Start approved local commands and inspect jobs owned by this conversation."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from wairu.plugins.base import ToolDefinition, WairuPlugin, tool
from wairu.sessions.journal import default_journal
from wairu.sessions.process_jobs import (
    MAX_JOB_WAIT_SECONDS,
    START_CODE_INDEX,
    JobError,
    ProcessJobs,
    wait_for_job_output,
    wait_for_jobs,
)

job_binding: ContextVar[str | None] = ContextVar("background_job_binding", default=None)
job_wait_steering: ContextVar[Callable[[], bool] | None] = ContextVar("job_wait_steering", default=None)


class ProcessJobsPlugin(WairuPlugin):
    name = "jobs"
    version = "1.0.0"
    description = "Persistent local process jobs"

    async def initialize(self) -> None:
        self.enabled = self.config.get("enabled") is True and os.name == "posix"
        self.jobs: ProcessJobs | None = None
        self._llmcore = None

    async def on_session_start(self, session_id: str) -> None:
        self.jobs = ProcessJobs(default_journal(), Path.cwd(), session_id)

    def get_tools(self) -> list[ToolDefinition]:
        if not self.enabled or self.jobs is None:
            return []
        return [tool for tool in super().get_tools() if tool.name != START_CODE_INDEX or self._index_available()]

    def set_llmcore(self, client) -> None:
        self._llmcore = client

    def _index_available(self) -> bool:
        return (
            self.config.get("_index_settings") is not None
            and callable(getattr(self._llmcore, "get_runtime_config", None))
            and callable(getattr(self._llmcore, "get_config_file_path", None))
        )

    def prepare_index_launch(self, arguments):
        from wairu.sessions.code_index_job import IndexRequestError, prepare_session_index

        if not self._index_available() or not self.enabled or self.jobs is None:
            raise IndexRequestError("This session has no bound background code index.")
        launch = prepare_session_index(
            self._llmcore, self.config["_index_settings"], arguments,
            scope=self.config.get("_index_config_scope", "runtime"),
        )
        if launch.request.cwd != self.jobs.workspace:
            raise IndexRequestError("The code index request left the job workspace.")
        return launch

    @tool(
        description="Start a local command in the background and return its job ID. Use an argv array, "
        "a brief label and a workspace-relative working directory. The command can outlive this turn.",
        requires_approval=True,
        risk_level="high",
        permissions=["execute"],
        execution_target="local",
    )
    async def start_job(self, argv: list[str], label: str, cwd: str = ".", timeout_seconds: int = 1800) -> dict:
        jobs = self.jobs
        if jobs is None:
            return {"error": "No active job scope"}
        try:
            return await asyncio.to_thread(
                jobs.start, argv, label=label, cwd=cwd, timeout_seconds=timeout_seconds,
                blocked=self.config.get("blocked_commands", ("rm -rf /", ":(){ :|:& };:")), job_id=job_binding.get(),
            )
        except JobError as exc:
            return {"error": str(exc)}

    @tool(
        description="Start a background keyword and semantic index rebuild in this checkout. "
        "Returns a job ID immediately. Use read_job to find the published generation and "
        "wait_jobs or stop_job to control the rebuild. Search keeps serving the latest published generation.",
        requires_approval=True,
        risk_level="medium",
        execution_target="local",
    )
    async def start_code_index(
        self, target_path: str = "", collection: str = "", timeout_seconds: int = 1800,
    ) -> dict:
        from wairu.sessions.code_index_job import approved_index_launch

        jobs = self.jobs
        launch = approved_index_launch.get()
        if jobs is None or launch is None:
            raise JobError("A background code index requires its Wairu approval.")
        return await asyncio.to_thread(launch.start, jobs, job_id=job_binding.get())

    @tool(description="List recent local jobs owned by this conversation.", idempotent=True)
    async def list_jobs(self) -> dict:
        jobs = self.jobs
        return {"jobs": await asyncio.to_thread(jobs.list)} if jobs else {"error": "No active job scope"}

    @tool(
        description="Wait up to 10 seconds for all or any of one to four job IDs in this conversation. "
        "Returns job states in the supplied order. A wait timeout leaves the jobs running. "
        "Inspect each return code and use read_job for output.",
        idempotent=True,
        execution_target="local",
    )
    async def wait_jobs(
        self, job_ids: list[str], mode: Literal["all", "any"] = "all", wait_seconds: float = MAX_JOB_WAIT_SECONDS,
    ) -> dict:
        jobs = self.jobs
        if jobs is None:
            return {"error": "No active job scope"}
        try:
            return await wait_for_jobs(jobs, job_ids, wait_seconds, mode=mode, steering_pending=job_wait_steering.get())
        except JobError as exc:
            return {"error": str(exc)}

    @tool(
        description="Read a bounded stdout or stderr page for a job in this conversation. Reuse next_offset "
        "to continue and check gap for bytes evicted by retention. An optional wait of up to 10 seconds "
        "waits for output or settlement while leaving the command running.",
        idempotent=True,
    )
    async def read_job(
        self, job_id: str, stream: Literal["stdout", "stderr"] = "stdout",
        offset: int = 0, max_bytes: int = 4096, wait_seconds: float = 0,
    ) -> dict:
        jobs = self.jobs
        if jobs is None:
            return {"error": "No active job scope"}
        try:
            page, data = await wait_for_job_output(jobs, job_id, stream, offset, min(max_bytes, 8192), wait_seconds)
            return {**page, "text": data.decode("utf-8", errors="replace")}
        except (JobError, TypeError) as exc:
            return {"error": str(exc)}

    @tool(description="Stop a local background job owned by this conversation. Repeated requests are safe.",
          idempotent=True)
    async def stop_job(self, job_id: str) -> dict:
        jobs = self.jobs
        if jobs is None:
            return {"error": "No active job scope"}
        try:
            return await asyncio.to_thread(jobs.stop, job_id)
        except JobError as exc:
            return {"error": str(exc)}
