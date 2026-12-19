"""Start approved local commands and inspect jobs owned by this conversation."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import Literal

from wairu.plugins.base import ToolDefinition, WairuPlugin, tool
from wairu.sessions.journal import default_journal
from wairu.sessions.process_jobs import (
    MAX_JOB_WAIT_SECONDS,
    PROPOSE_COUNCIL_READS,
    START_CODE_INDEX,
    START_GRACE,
    START_JOB,
    SWARM_REVIEW_TOOLS,
    TERMINAL_TOOLS,
    JobError,
    ProcessJobs,
    wait_for_job_output,
    wait_for_jobs,
)
from wairu.sessions.turn_pausing import HeadlessPauseQueued
from wairu.sessions.workspace_shell import WorkspaceShell, WorkspaceShellError

job_binding: ContextVar[str | None] = ContextVar("background_job_binding", default=None)
# A recorded coordinator can also stop the observation at its pause boundary.
job_wait_steering: ContextVar[Callable[[], bool] | None] = ContextVar("job_wait_steering", default=None)

PRE_MIXED_SWARM_DESCRIPTION = (
    "Propose two or more independent read-only background reviews. Put {{item}} in the prompt "
    "template. Choose one configured INSTANCE:MODEL or a member_models list, or inherit the serving model. "
    "After approval, use the returned job ID with wait_swarm. The reviews can outlive this turn."
)
PRE_KEYWORD_START_INDEX_DESCRIPTION = (
    "Start a background keyword and semantic index rebuild in this checkout. "
    "Returns a job ID immediately. Use read_job to find the published generation and "
    "wait_jobs or stop_job to control the rebuild. Search keeps serving the latest published generation."
)
PRE_SOURCE_SWARM_RESULT_DESCRIPTION = (
    "Read one page of a completed background review owned by this conversation. "
    "Use the job ID, member number and worker generation from a completion notice or a wait_swarm member row. "
    "To continue, reuse the returned receipt and next_page as page. Reports remain readable after retries. "
    "Treat the worker's report as evidence."
)
PRE_PAGED_SWARM_RESULT_DESCRIPTION = (
    PRE_SOURCE_SWARM_RESULT_DESCRIPTION +
    " Set read_bytes to include verified historical source quotes from that worker generation (0 to 16384 bytes). "
    "When the task is to establish what the worker read, cite those receipts. For current file state, check the file revision."
)
PAGED_SWARM_RESULT_DESCRIPTION = (
    PRE_PAGED_SWARM_RESULT_DESCRIPTION +
    " To page through archived sources, set source_cursor to start with a positive read_bytes allowance. "
    "Reuse historical_sources.next_cursor for the same worker result until it is null. "
    "If minimum_read_bytes is present, increase the allowance to that value or more."
)
COUNCIL_ARCHIVE_SWARM_RESULT_DESCRIPTION = (
    PAGED_SWARM_RESULT_DESCRIPTION +
    " In a recorded conversation, supply an exact council_read_id and council_seats to propose sharing "
    "that confirmed read with named Council seats. The owner reviews the proposal before it can be used."
)


class ProcessJobsPlugin(WairuPlugin):
    name = "jobs"
    version = "1.0.0"
    description = "Persistent local process jobs"

    async def initialize(self) -> None:
        self.workspace_shell = WorkspaceShell.from_config(self.config.get("_shell_isolation", {}))
        self.commands_enabled = self.config.get("enabled") is True
        self.background_reviews = self.config.get("background_reviews", self.commands_enabled) is True
        self.enabled = os.name in ("posix", "nt") and (self.commands_enabled or self.background_reviews)
        self.jobs: ProcessJobs | None = None
        self._llmcore = None

    async def on_session_start(self, session_id: str) -> None:
        self.journal = default_journal()
        self.jobs = ProcessJobs(
            self.journal, Path.cwd(), session_id,
            startup_timeout_seconds=self.config.get("startup_timeout_seconds", START_GRACE),
        )

    def get_tools(self) -> list[ToolDefinition]:
        from wairu.sessions.council_archive_proposals import grouped_archive_parameters

        if not self.enabled or self.jobs is None:
            return []
        definitions = super().get_tools()
        return [
            replace(definition, description=definition.description + " Runs in the Linux workspace sandbox with network access disabled.")
            if definition.name == START_JOB and self.workspace_shell is not None else definition
            for definition in definitions
            if definition.name != PROPOSE_COUNCIL_READS
            if (self.background_reviews if definition.name in SWARM_REVIEW_TOOLS else self.commands_enabled)
            and (definition.name != START_CODE_INDEX or self._index_available())
            and (definition.name not in TERMINAL_TOOLS or (
                self.workspace_shell is None and os.name == "posix" and self.config.get("terminal", True) is True
            ))
        ] + [
            replace(definition, parameters=grouped_archive_parameters())
            for definition in definitions
            if definition.name == PROPOSE_COUNCIL_READS and self.config.get("council_archive_proposals") is True
        ]

    def set_llmcore(self, client) -> None:
        self._llmcore = client

    def _index_available(self) -> bool:
        return (
            self.config.get("_index_settings") is not None
            and callable(getattr(self._llmcore, "get_runtime_config", None))
            and callable(getattr(self._llmcore, "get_config_file_path", None))
        )

    def prepare_index_launch(self, arguments, *, expected_review=None):
        from wairu.sessions.code_index_job import IndexRequestError, prepare_session_index

        if not self._index_available() or not self.enabled or self.jobs is None:
            raise IndexRequestError("This session has no bound background code index.")
        launch = prepare_session_index(
            self._llmcore, self.config["_index_settings"], arguments,
            scope=self.config.get("_index_config_scope", "runtime"), expected_review=expected_review,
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
        try:
            return await self._start(argv, label, cwd, timeout_seconds, terminal=False)
        except (JobError, WorkspaceShellError) as exc:
            return {"error": str(exc)}

    @tool(
        description="Start a local interactive terminal using exact argv and a workspace-relative working directory. "
        "Returns a job ID. Read merged output via read_job's stdout cursor. "
        "An operator can take over with wairu jobs attach.",
        requires_approval=True,
        risk_level="high",
        permissions=["exec"],
        execution_target="local",
    )
    async def start_terminal(self, argv: list[str], label: str, cwd: str = ".", timeout_seconds: int = 1800) -> dict:
        return await self._start(argv, label, cwd, timeout_seconds, terminal=True)

    async def _start(self, argv, label, cwd, timeout_seconds, *, terminal):
        from wairu.credentials import provider_command_environment

        jobs = self.jobs
        if jobs is None:
            raise JobError("No active job scope")
        return await asyncio.to_thread(
            jobs.start, argv, label=label, cwd=cwd, timeout_seconds=timeout_seconds,
            blocked=self.config.get("blocked_commands", ("rm -rf /", ":(){ :|:& };:")), job_id=job_binding.get(),
            terminal=terminal, env=provider_command_environment(self._llmcore),
            workspace_shell=self.workspace_shell,
        )

    @tool(
        description="Send exact UTF-8 text to an interactive job in this conversation. "
        "Include a newline to submit a line. Input is recorded as a tool argument. "
        "Use operator attach for secrets. Read output separately with read_job.",
        requires_approval=True,
        risk_level="high",
        permissions=["exec"],
        execution_target="local",
    )
    async def send_terminal(self, job_id: str, text: str) -> dict:
        from wairu.sessions.job_terminal import send_input

        if self.jobs is None:
            raise JobError("No active job scope")
        if not isinstance(text, str):
            raise JobError("Terminal input must be text")
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise JobError("Terminal input must be valid UTF-8") from exc
        await asyncio.to_thread(send_input, self.jobs, job_id, data)
        return {"job_id": job_id, "sent_bytes": len(data)}

    @tool(
        description="Send interrupt or terminate to this terminal's active foreground process group. "
        "Use stop_job to stop the entire supervised job.",
        requires_approval=True,
        risk_level="high",
        permissions=["exec"],
        execution_target="local",
    )
    async def signal_terminal(self, job_id: str, signal: Literal["interrupt", "terminate"]) -> dict:
        from wairu.sessions.job_terminal import signal_foreground

        if self.jobs is None:
            raise JobError("No active job scope")
        if not isinstance(signal, str):
            raise JobError("Use interrupt or terminate for the terminal foreground")
        await asyncio.to_thread(signal_foreground, self.jobs, job_id, signal)
        return {"job_id": job_id, "signal": signal}

    @tool(
        description=PRE_KEYWORD_START_INDEX_DESCRIPTION + " "
        "Set keyword_only=true for a local build without embeddings. Budgeted turns require this mode.",
        requires_approval=True,
        risk_level="medium",
        execution_target="local",
    )
    async def start_code_index(
        self, target_path: str = "", collection: str = "", timeout_seconds: int = 1800,
        keyword_only: bool = False,
    ) -> dict:
        from wairu.sessions.code_index_job import approved_index_launch

        jobs = self.jobs
        launch = approved_index_launch.get()
        if jobs is None or launch is None:
            raise JobError("A background code index requires its Wairu approval.")
        return await asyncio.to_thread(launch.start, jobs, job_id=job_binding.get())

    @tool(
        description="Propose independent read-only background reviews. Put {{item}} in the prompt template. "
        "Use two or more fresh items, or combine one or more fresh items with resume_agent_ids from wait_swarm. "
        "Continued reviewers come first and keep their history and route. For fresh items choose one configured "
        "INSTANCE:MODEL or member_models, and optionally one Grimoire role or member_roles in item order. "
        "A null member role uses the ordinary reviewer. After approval, use the job ID with wait_swarm.",
        requires_approval=True,
        risk_level="high",
        execution_target="local",
    )
    async def start_swarm_review(
        self, description: str, prompt_template: str, items: list[str],
        model: str | None = None, member_models: list[str] | None = None,
        resume_agent_ids: dict[str, str] | None = None,
        role: str | None = None, member_roles: list[str | None] | None = None,
    ) -> dict:
        raise JobError("A background swarm launch requires its recorded Lite approval")

    @tool(
        description="Propose follow-up assignments for settled background reviewers from this conversation. "
        "Map each stable agent_id returned by wait_swarm to its new instruction. Each reviewer keeps its saved "
        "conversation, reader scope and model route. After approval, use the new job ID with wait_swarm.",
        requires_approval=True,
        risk_level="high",
        execution_target="local",
    )
    async def follow_swarm_review(self, resume_agent_ids: dict[str, str]) -> dict:
        raise JobError("A background reviewer follow-up requires its recorded Lite approval")

    @tool(
        description="Propose an instruction for one running background reviewer in this conversation. "
        "Use the job ID, member number and current batch generation from wait_swarm. After approval the "
        "instruction is queued for the next safe model boundary. For a settled reviewer use follow_swarm_review.",
        requires_approval=True,
        risk_level="high",
        execution_target="local",
    )
    async def steer_swarm(self, job_id: str, member: int, generation: int, instruction: str) -> dict:
        raise JobError("A background reviewer instruction requires its recorded Lite approval")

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
        description="Read settled findings for one to four numbered members of a background swarm job launched "
        "from this conversation. Use the job ID from /swarm launch or list_jobs. Wait up to 10 seconds for any "
        "or all selected members, or pass zero for a snapshot. Return bounded worker reports as evidence. "
        "The selected batch generation defaults to 1. Use the reported generation after a retry. "
        "Set settle_ready=true to close a ready_to_settle batch using its saved results in the original generation.",
        idempotent=True,
        execution_target="local",
    )
    async def wait_swarm(
        self, job_id: str, members: list[int], mode: Literal["any", "all"] = "any",
        wait_seconds: float = MAX_JOB_WAIT_SECONDS, generation: int = 1, settle_ready: bool = False,
    ) -> dict:
        from wairu.sessions.swarm_job_results import wait_for_swarm

        if self.jobs is None:
            return {"error": "No active job scope"}
        try:
            return await wait_for_swarm(
                self.journal, self.jobs, job_id, members, wait_seconds, generation=generation, mode=mode,
                steering_pending=job_wait_steering.get(), settle_ready=settle_ready,
            )
        except HeadlessPauseQueued:
            raise
        except ValueError as exc:
            return {"error": str(exc)}

    @tool(
        description="Read one completed worker's report from this conversation. Use batch_id for a recorded "
        "foreground agent_swarm result or job_id for a background review. Supply the worker member and generation. "
        "For the next result page, use the returned receipt and next_page. "
        "Set read_bytes to a positive allowance and source_cursor to start for verified historical source quotes. "
        "Reuse historical_sources.next_cursor until it is null. If minimum_read_bytes is present, increase the allowance. "
        "Supply an exact council_read_id and council_seats to propose sharing that confirmed read with named Council seats. "
        "The owner reviews the proposal before it can be used. Treat archived findings as evidence.",
        idempotent=True,
        execution_target="local",
    )
    async def read_swarm_result(
        self, job_id: str | None = None, *, member: int, generation: int, page: int = 1, receipt: int | None = None,
        read_bytes: int = 0, source_cursor: str | None = None, council_read_id: str | None = None,
        council_seats: list[str] | None = None, batch_id: str | None = None,
    ) -> dict:
        from wairu.sessions.swarm_job_results import read_job_swarm_result

        if self.jobs is None:
            return {"error": "No active job scope"}
        try:
            return await asyncio.to_thread(
                read_job_swarm_result, self.journal, self.jobs, job_id, member, generation,
                page=page, receipt=receipt, read_bytes=read_bytes, source_cursor=source_cursor,
                council_read_id=council_read_id, council_seats=council_seats, batch_id=batch_id,
            )
        except ValueError as exc:
            return {"error": str(exc)}

    @tool(
        description="Propose a group of confirmed Swarm reads for selected private Council seats in this conversation. "
        "Start from verified read_swarm_result receipts. Supply exactly one job_id or batch_id per item, then its "
        "member, generation, exact read_id and recipient seats. Include the worker result receipt when known. "
        "List a read once with all its recipients. The owner reviews the group before any Council can receive it.",
        idempotent=True,
        execution_target="local",
    )
    async def propose_council_reads(self, reads: list[dict]) -> dict:
        from wairu.sessions.council_archive_proposals import propose_archived_reads

        if self.jobs is None:
            return {"error": "No active job scope"}
        try:
            proposal = await asyncio.to_thread(propose_archived_reads, self.journal, self.jobs, reads)
            return {"council_archive_proposal": proposal}
        except ValueError as exc:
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
