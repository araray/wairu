"""Native controls for an opted-in, conversation-owned Docker execution target."""

from __future__ import annotations

import base64
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from wairu.plugins.base import WairuPlugin, tool
from wairu.sessions.managed_jobs import (
    ManagedJobError,
    ManagedJobScope,
    find_managed_job,
    list_managed_artifacts,
    read_managed_artifact,
)
from wairu.sessions.managed_source import read_source

PRE_WORKSPACE_START_DESCRIPTION = (
    "Start approved exact argv in the configured Docker image, with closed stdin and no host checkout. "
    "cwd is relative to the image workspace. Returns an operation key and generation for read_managed_job and "
    "wait_managed_job. Use in a recorded Lite turn."
)
PRE_ARTIFACT_START_DESCRIPTION = (
    "Start approved exact argv in the configured Docker image. Supply git_ref to stage the committed "
    "workspace files. cwd is relative to the staged workspace or image root. Returns a managed operation key "
    "and generation. Use in a recorded Lite turn."
)


class ManagedJobsPlugin(WairuPlugin):
    name = "managed_jobs"
    version = "1.0.0"
    description = "Run approved managed jobs in the configured Docker image"

    async def initialize(self):
        self.enabled = self.config.get("enabled") is True and self.config.get("native", True) is True
        self.scope: ManagedJobScope | None = None

    async def on_session_start(self, session_id: str):
        if self.enabled:
            self.scope = ManagedJobScope(self.config, str(Path.cwd().resolve()), session_id)

    def get_tools(self):
        return super().get_tools() if self.scope else []

    @tool(
        description="Start approved exact argv in the configured Docker image. Supply git_ref to stage the committed "
        "workspace files. Declare artifact paths relative to the job's $LLMCORE_ARTIFACT_DIR. "
        "Returns a managed operation key and generation. Use in a recorded Lite turn.",
        requires_approval=True, risk_level="high", permissions=["exec"], execution_target="sandbox",
    )
    async def start_managed_job(
        self, argv: list[str], cwd: str = ".", timeout_seconds: int = 60, output_limit: int = 512 * 1024,
        git_ref: str = "", artifacts: list[str] | None = None,
    ) -> dict:
        raise ManagedJobError("Start a managed job through an approved recorded Lite turn.")

    @tool(
        description="Read committed Git bytes that a managed Docker job can use. Pass the returned revision as "
        "git_ref when starting the job to bind it to the same files. Use next_offset to page.",
        idempotent=True, permissions=["read_fs"], execution_target="sandbox",
    )
    async def read_managed_source(
        self, git_ref: str, path: str, offset: int = 0, limit: int = 4096,
        encoding: Literal["text", "base64"] = "text",
    ) -> dict:
        return await read_source(
            self.scope.workspace, git_ref, path, offset, min(limit, 8192), encoding,
            allowed_dirs=self.scope.settings.get("files_allowed_dirs", ()),
        )

    @tool(
        description="Read managed Docker stdout or stderr for an operation key and generation in this conversation. "
        "Use next_offset to page and inspect dropped_bytes after settlement.",
        idempotent=True, execution_target="sandbox",
    )
    async def read_managed_job(
        self, operation_key: str, generation: str, stream: Literal["stdout", "stderr"] = "stdout",
        offset: int = 0, limit: int = 4096, encoding: Literal["text", "base64"] = "text",
    ) -> dict:
        if encoding not in ("text", "base64"):
            raise ManagedJobError("Choose text or base64 for managed output.")
        async with self.scope.backend() as backend:
            status = await find_managed_job(backend, operation_key, generation)
            page = asdict(await backend.read_output(status.handle, stream, offset, min(limit, 8192)))
        data = page.pop("data")
        page[encoding] = base64.b64encode(data).decode("ascii") if encoding == "base64" else data.decode(
            "utf-8", errors="replace",
        )
        return page

    @tool(
        description="List declared files retained by a settled Docker job. Requires its operation key and generation. "
        "Ready files include a byte count and SHA-256 for export.",
        idempotent=True, execution_target="sandbox",
    )
    async def list_managed_artifacts(self, operation_key: str, generation: str) -> dict:
        async with self.scope.backend() as backend:
            return await list_managed_artifacts(backend, operation_key, generation)

    @tool(
        description="Read a byte page of a declared artifact from a settled Docker job in this conversation. "
        "Use next_offset to continue and base64 for exact bytes.",
        idempotent=True, execution_target="sandbox",
    )
    async def read_managed_artifact(
        self, operation_key: str, generation: str, path: str, offset: int = 0, limit: int = 4096,
        encoding: Literal["text", "base64"] = "text",
    ) -> dict:
        if (type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1
                or encoding not in ("text", "base64")):
            raise ManagedJobError("Use a nonnegative artifact byte cursor, a positive page size and text or base64.")
        async with self.scope.backend() as backend:
            _, content = await read_managed_artifact(backend, operation_key, generation, path)
        if offset > len(content.data):
            raise ManagedJobError("Artifact byte cursor exceeds the retained size.")
        end = min(offset + limit, offset + 8192, len(content.data))
        data = content.data[offset:end]
        return {
            **asdict(content.receipt), "offset": offset, "next_offset": end, "eof": end == len(content.data),
            encoding: base64.b64encode(data).decode("ascii") if encoding == "base64" else data.decode("utf-8", "replace"),
        }

    @tool(
        description="Wait up to ten seconds for a managed Docker job identified by operation key and generation. "
        "Check state and returncode. An unfinished job keeps running when the wait ends.",
        idempotent=True, execution_target="sandbox",
    )
    async def wait_managed_job(self, operation_key: str, generation: str, wait_seconds: float = 10) -> dict:
        async with self.scope.backend() as backend:
            status = await find_managed_job(backend, operation_key, generation)
            return asdict(await backend.wait_process(status.handle, wait_seconds))

    @tool(
        description="Request cancellation of an approved managed Docker job in this conversation. "
        "Use wait_managed_job to observe settlement.",
        requires_approval=True, risk_level="high", permissions=["exec"], execution_target="sandbox",
    )
    async def stop_managed_job(self, operation_key: str, generation: str) -> dict:
        async with self.scope.backend() as backend:
            status = await find_managed_job(backend, operation_key, generation)
            return {"cancellation": await backend.cancel_process(status.handle)}
