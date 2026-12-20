# src/wairu/plugins/builtin/shell.py
"""
Shell Plugin — Built-in plugin providing filesystem and command tools.

Provides the agent with the ability to:

* Execute shell commands (with configurable approval).
* Read files from the filesystem.
* Write files to the filesystem.

All destructive operations (``run_command``, ``write_file``) default to
``requires_approval=True`` so the HITL escalation flow is triggered.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from io import TextIOWrapper
from pathlib import Path
from stat import S_ISREG
from threading import Event
from typing import Any, ClassVar

from wairu.credentials import provider_command_environment
from wairu.plugins.base import ToolDefinition, WairuPlugin, tool
from wairu.plugins.lexical_search import SearchSkip, snapshot_text
from wairu.plugins.patch_files import PatchDirectoryBusy, StalePatchTarget, write_revision_when_ready
from wairu.plugins.text_edits import REVISIONED_TEXT_FEEDBACK, byte_revision, decode_editable
from wairu.plugins.workspace import missing_workspace_read_path, open_canonical_file, resolve_workspace_path
from wairu.sessions.local_process import (
    BASH_PATH,
    DEFAULT_SPILL_BUFFER_BYTES,
    MAX_OUTPUT_TAIL_LINES,
    MAX_SPILL_BUFFER_BYTES,
    shell_command_argv,
    valid_output_tail_lines,
    valid_spill_buffer_bytes,
)
from wairu.sessions.local_process import (
    ShellOutputSink as ShellOutputSink,
)
from wairu.sessions.local_process import (
    run_local_command as run_local_command,
)
from wairu.sessions.local_process import (
    shell_output_sink as shell_output_sink,
)
from wairu.sessions.workspace_shell import WorkspaceShell, WorkspaceShellError

logger = logging.getLogger(__name__)

# Safety defaults
_DEFAULT_TIMEOUT: int = 30  # seconds
_DEFAULT_MAX_OUTPUT: int = 50_000  # characters
_DEFAULT_MAX_READ: int = 1_000_000  # characters
PRE_OUTPUT_TAIL_SHELL_DESCRIPTION = "Execute a shell command and return stdout/stderr"


shell_exit_receipt: ContextVar[Callable[[dict[str, Any]], Awaitable[None]] | None] = ContextVar(
    "shell_exit_receipt", default=None,
)
shell_output_excerpt: ContextVar[bool] = ContextVar("shell_output_excerpt", default=False)
shell_execution_cwd: ContextVar[Path | None] = ContextVar("shell_execution_cwd", default=None)
shell_resource_usage: ContextVar[Callable[[dict], None] | None] = ContextVar("shell_resource_usage", default=None)
shell_process_sample: ContextVar[Callable[[dict], None] | None] = ContextVar("shell_process_sample", default=None)


observe_text_read_source: ContextVar[bool] = ContextVar("observe_text_read_source", default=False)
observe_text_read_revision: ContextVar[bool] = ContextVar("observe_text_read_revision", default=False)
return_text_read_revision: ContextVar[bool] = ContextVar("return_text_read_revision", default=False)
bound_whole_file_read: ContextVar[tuple[Path, int] | None] = ContextVar("bound_whole_file_read", default=None)


@contextmanager
def track_text_read(*, source: bool = True, revision: bool = True, return_revision: bool = False):
    source_token = observe_text_read_source.set(source)
    revision_token = observe_text_read_revision.set(revision)
    return_token = return_text_read_revision.set(return_revision)
    try:
        yield
    finally:
        return_text_read_revision.reset(return_token)
        observe_text_read_revision.reset(revision_token)
        observe_text_read_source.reset(source_token)


class LocalTextRead(dict):
    """The text payload and the canonical source opened by the native reader."""

    def __init__(self, content: str, size: int, source: Path, revision: str | None = None):
        super().__init__(content=content, size=size)
        self.source = source
        self.revision = revision


def _text_read_result(content: str, size: int, path: Path, *,
                      revision_status: str | None = None, revision: str | None = None) -> dict:
    if observe_text_read_source.get():
        result = LocalTextRead(content, size, path, revision)
    else:
        result = {"content": content, "size": size}
    if revision_status is not None:
        result.update(feedback_format=REVISIONED_TEXT_FEEDBACK, revision_status=revision_status, revision=revision)
    return result


class ShellPlugin(WairuPlugin):
    """Built-in plugin for shell and filesystem operations.

    Configuration (via ``[wairu.plugins.shell]``)::

        timeout = 30            # command timeout in seconds
        max_output = 50000      # max stdout/stderr chars
        spill_buffer_bytes = 262144  # pending bytes before pausing both output pipes
        max_read_size = 1000000 # max file read size in chars
        pair_whole_file_read_receipts = true  # commit recorded local reads and their results together
        pipefail = false        # opt in to Bash pipeline exit statuses
        isolation = "host"     # "workspace" enables the local Linux sandbox
        runtime_read_only = []  # additional absolute runtime paths inside that sandbox
        allowed_dirs = []       # restrict file ops to these dirs (empty = no restriction)
        blocked_commands = ["rm -rf /", ":(){ :|:& };:"]
    """

    name = "shell"
    version = "1.0.0"
    description = "Shell commands and filesystem operations"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["shell", "filesystem", "builtin"]

    async def initialize(self) -> None:
        """Read configuration and set up constraints."""
        self._llmcore = None
        self._provider_key_names: set[str] = set()
        self.workspace_shell = WorkspaceShell.from_config(self.config)
        if type(self.config.get("native_read_advice", False)) is not bool:
            raise ValueError("[wairu.plugins.shell] native_read_advice must be a boolean")
        self.pair_whole_file_read_receipts = self.config.get("pair_whole_file_read_receipts", True)
        if type(self.pair_whole_file_read_receipts) is not bool:
            raise ValueError("[wairu.plugins.shell] pair_whole_file_read_receipts must be a boolean")
        self.pipefail = self.config.get("pipefail", False)
        if type(self.pipefail) is not bool:
            raise ValueError("[wairu.plugins.shell] pipefail must be a boolean")
        if self.pipefail and (os.name != "posix" or not os.access(BASH_PATH, os.X_OK)):
            raise ValueError(f"[wairu.plugins.shell] pipefail requires executable {BASH_PATH}")
        self.timeout: int = int(self.config.get("timeout", _DEFAULT_TIMEOUT))
        self.max_output: int = int(self.config.get("max_output", _DEFAULT_MAX_OUTPUT))
        self.spill_buffer_bytes = self.config.get("spill_buffer_bytes", DEFAULT_SPILL_BUFFER_BYTES)
        if not valid_spill_buffer_bytes(self.spill_buffer_bytes):
            raise ValueError(f"[wairu.plugins.shell] spill_buffer_bytes must be an integer from 1 through {MAX_SPILL_BUFFER_BYTES}")
        self.max_read_size: int = int(self.config.get("max_read_size", _DEFAULT_MAX_READ))
        self.allowed_dirs: list[str] = self.config.get("allowed_dirs", [])
        self.managed_foreground = self.config.get("managed_foreground") is True and os.name in ("posix", "nt")
        detach_after = self.config.get("detach_after_seconds", 0)
        if type(detach_after) is not int or not 0 <= detach_after <= 86400:
            logger.warning("Ignoring jobs.detach_after_seconds. Use a whole number from 0 to 86400.")
            detach_after = 0
        self.detach_after_seconds = detach_after if self.managed_foreground else 0
        self.blocked_commands: list[str] = self.config.get(
            "blocked_commands",
            ["rm -rf /", ":(){ :|:& };:"],
        )
        self._initialized = True

    def set_llmcore(self, client) -> None:
        self._llmcore = client

    def protect_provider_keys(self, config) -> None:
        from wairu.credentials import provider_command_key_names

        self._provider_key_names.update(provider_command_key_names(config))

    def command_environment(self) -> dict[str, str]:
        if self.workspace_shell is not None:
            return {}
        env = provider_command_environment(self._llmcore, key_names=self._provider_key_names)
        if self.pipefail:
            # Noninteractive Bash can still source BASH_ENV and import functions.
            env = {
                name: value for name, value in env.items()
                if name not in {"BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS"} and not name.startswith("BASH_FUNC_")
            }
        return env

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _discover_tools(self) -> list[ToolDefinition]:
        definitions = super()._discover_tools()
        for definition in definitions:
            if definition.name == "run_command" and "output_tail_lines" in definition.parameters:
                definition.parameters["output_tail_lines"].update(minimum=0, maximum=MAX_OUTPUT_TAIL_LINES)
                if self.workspace_shell is not None:
                    definition.description += " Runs in the Linux workspace sandbox with network access disabled."
        return definitions

    @tool(
        description=("Execute a shell command and return its exit code, stdout and stderr. "
                     f"For build or test output, use output_tail_lines (1–{MAX_OUTPUT_TAIL_LINES}) "
                     "to show only the last lines of each stream and preserve the command's exit code."),
        requires_approval=True,
        risk_level="high",
        owasp=[
            "A01:2021-Broken Access Control",
            "A03:2021-Injection",
            "A05:2021-Security Misconfiguration",
        ],
    )
    async def run_command(
        self,
        command: str,
        timeout: int = 0,  # noqa: ASYNC109 - timeout is part of the tool schema
        output_tail_lines: int = 0,
    ) -> dict[str, Any]:
        """Execute a shell command.

        Args:
            command: The shell command to execute.
            timeout: Override timeout in seconds (0 = use default).
            output_tail_lines: Show at most this many final lines per stream (0 = use default preview).

        Returns:
            Dict with ``returncode``, ``stdout``, ``stderr``, ``timed_out``.
            A blocked command or an unconfirmed exit also has ``status``.
        """
        if not valid_output_tail_lines(output_tail_lines):
            raise ValueError(f"output_tail_lines must be an integer between 0 and {MAX_OUTPUT_TAIL_LINES}.")

        # Safety check: blocked commands
        for blocked in self.blocked_commands:
            if blocked in command:
                return {
                    "status": "blocked",
                    "returncode": -1,
                    "stdout": "",
                    "stderr": f"Blocked command pattern: {blocked!r}",
                    "timed_out": False,
                }

        effective_timeout = timeout if timeout > 0 else self.timeout
        from wairu.sessions.foreground_jobs import foreground_command
        from wairu.sessions.test_output import record_test_pipeline_exit

        if runner := foreground_command.get():
            return await runner.launch(command, effective_timeout)

        receipt = shell_exit_receipt.get()
        receipt_started = False
        arguments = {"command": command, "timeout": timeout, "output_tail_lines": output_tail_lines}

        async def commit_exit(result: dict[str, Any]) -> None:
            nonlocal receipt_started
            if receipt is not None:
                receipt_started = True
                await receipt(record_test_pipeline_exit(result, arguments, pipefail=self.pipefail))

        try:
            cwd = shell_execution_cwd.get()
            if self.workspace_shell is not None:
                invocation = self.workspace_shell.argv(command, cwd or Path.cwd(), pipefail=self.pipefail)
            else:
                invocation = shell_command_argv(command, pipefail=True) if self.pipefail else command
            result = await run_local_command(
                invocation,
                timeout_seconds=effective_timeout, output_limit=self.max_output,
                output_excerpt=shell_output_excerpt.get(), output_tail_lines=output_tail_lines,
                spill_buffer_bytes=self.spill_buffer_bytes,
                cwd=cwd, env=self.command_environment(),
                on_usage=shell_resource_usage.get(), on_process_sample=shell_process_sample.get(),
                on_exit=commit_exit if receipt is not None else None,
            )
            return record_test_pipeline_exit(result, arguments, pipefail=self.pipefail)
        except WorkspaceShellError as exc:
            return {"status": "blocked", "returncode": -1, "stdout": "", "stderr": str(exc), "timed_out": False}
        except Exception as e:
            if receipt_started:
                # Let the recorded dispatcher handle an uncommitted receipt.
                raise
            logger.error("run_command failed: %s", e)
            return {
                "status": "unconfirmed",
                "returncode": -1,
                "stdout": "",
                "stderr": str(e),
                "timed_out": False,
            }

    @tool(
        description="Read the contents of a file",
        requires_approval=False,
        risk_level="low",
        idempotent=True,
        owasp=["A01:2021-Broken Access Control"],
    )
    async def read_file(self, path: str) -> dict[str, Any]:
        """Read a file from the filesystem.

        Args:
            path: Absolute or relative file path.

        Returns:
            Dict with ``content`` (str) and ``size`` (int), or ``error``.
        """
        from wairu.spec_scope import spec_revisioned_reads

        stop = Event()
        revisioned = return_text_read_revision.get() or spec_revisioned_reads()
        try:
            return await asyncio.to_thread(self._read_file_prefix, path, stop, revisioned=revisioned)
        finally:
            stop.set()

    def _read_file_prefix(self, path: str, stop: Event, *, revisioned: bool = False) -> dict[str, Any]:
        try:
            bound = bound_whole_file_read.get()
            if bound is None:
                file_path, limit = resolve_workspace_path(path, self.allowed_dirs), self.max_read_size
            else:
                # Open the admitted canonical target without resolving the request again.
                file_path, limit = bound

            if not file_path.exists():
                resolve = partial(resolve_workspace_path, allowed_dirs=self.allowed_dirs) if bound is None else None
                return missing_workspace_read_path(path, resolve, label="File", kind="file")

            if not file_path.is_file():
                return {"error": f"Not a file: {path}"}

            revision_status = "unavailable" if revisioned else None
            if (revisioned or observe_text_read_revision.get()) and limit >= 0:
                try:
                    payload = snapshot_text(file_path, 4 * limit, stop)
                except SearchSkip as exc:
                    reason = str(exc)
                    if reason == "changed_during_search":
                        return {"error": "File changed during the read. Read it again.", "error_code": "stale_target"}
                    if revisioned:
                        revision_status = {"too_large": "truncated", "binary": "not_editable"}.get(reason, "unavailable")
                else:
                    if not revisioned:
                        text = payload.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
                        if len(text) > limit:
                            text = text[:limit] + f"\n... (truncated at {limit} chars)"
                        return _text_read_result(text, len(payload), file_path, revision=byte_revision(payload))
                    try:
                        text = decode_editable(payload)
                    except ValueError:
                        revision_status = "not_editable"
                    else:
                        if len(text) > limit:
                            return _text_read_result(text[:limit], len(payload), file_path, revision_status="truncated")
                        return _text_read_result(text, len(payload), file_path, revision_status="complete",
                                                 revision=byte_revision(payload))
            # Read one extra character to distinguish an exact fit from truncation.
            # Older negative limits used Python's suffix slice and need the full text.
            remaining = limit + 1
            parts = []
            with open_canonical_file(file_path) as binary:
                if not S_ISREG(os.fstat(binary.fileno()).st_mode):
                    return {"error": f"Not a file: {path}"}
                with TextIOWrapper(binary, encoding="utf-8", errors="replace") as stream:
                    while limit < 0 or remaining:
                        if stop.is_set():
                            raise asyncio.CancelledError
                        size = 65536 if limit < 0 else min(remaining, 65536)
                        part = stream.read(size)
                        if not part:
                            break
                        parts.append(part)
                        remaining -= len(part)
                    file_size = os.fstat(stream.fileno()).st_size
            content = "".join(parts)
            if len(content) > limit:
                content = content[:limit] + f"\n... (truncated at {limit} chars)"
            return _text_read_result(content, file_size, file_path, revision_status=revision_status)

        except Exception as e:
            logger.error("read_file failed for %s: %s", path, e)
            return {"error": str(e)}

    @tool(
        description="Write content to a file (creates parent directories if needed)",
        requires_approval=True,
        risk_level="medium",
        owasp=[
            "A01:2021-Broken Access Control",
            "A04:2021-Insecure Design",
        ],
    )
    async def write_file(self, path: str, content: str, expected_revision: str = "") -> dict[str, Any]:
        """Write content to a file.

        Args:
            path: Absolute or relative file path.
            content: The text content to write.
            expected_revision: Optional expected byte revision or "absent" for a new file.

        Returns:
            Dict with ``written`` (bool) and ``size`` (int), or ``error``.
        """
        try:
            file_path = await asyncio.to_thread(resolve_workspace_path, path, self.allowed_dirs)
            data = content.encode("utf-8")
            revision = await write_revision_when_ready(file_path, data, expected_revision, create_parents=True)

            return {
                "written": True,
                "revision": revision,
                "size": len(data),
                "path": str(file_path),
            }

        except (PatchDirectoryBusy, StalePatchTarget) as exc:
            return exc.tool_result()
        except Exception as e:
            logger.error("write_file failed for %s: %s", path, e)
            return {"error": str(e)}


__all__ = ["ShellPlugin"]
