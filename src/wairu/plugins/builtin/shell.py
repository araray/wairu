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
import codecs
import logging
import os
import signal
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from pathlib import Path
from threading import Event
from typing import Any, ClassVar, Protocol

from wairu.plugins.base import WairuPlugin, tool
from wairu.plugins.text_edits import write_revision
from wairu.plugins.workspace import resolve_workspace_path

logger = logging.getLogger(__name__)

# Safety defaults
_DEFAULT_TIMEOUT: int = 30  # seconds
_DEFAULT_MAX_OUTPUT: int = 50_000  # characters
_DEFAULT_MAX_READ: int = 1_000_000  # characters


class ShellOutputSink(Protocol):
    def append(self, descriptor: int, data: bytes) -> None: ...

    def publish(self, truncated: tuple[bool, bool]) -> dict: ...


shell_output_sink: ContextVar[ShellOutputSink | None] = ContextVar("shell_output_sink", default=None)
shell_exit_receipt: ContextVar[Callable[[dict[str, Any]], Awaitable[None]] | None] = ContextVar(
    "shell_exit_receipt", default=None,
)


class _OutputPrefix:
    """Keep a character-limited UTF-8 prefix while draining the entire pipe."""

    def __init__(self, limit: int) -> None:
        self.limit = max(0, limit)
        self.remaining = self.limit
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.parts: list[str] = []
        self.truncated = False

    def append(self, data: bytes, *, final: bool = False) -> None:
        if self.truncated:
            return
        decoded = self.decoder.decode(data, final=final)
        prefix = decoded[: self.remaining]
        if prefix:
            self.parts.append(prefix)
            self.remaining -= len(prefix)
        self.truncated = len(decoded) > len(prefix)

    def finish(self) -> str:
        self.append(b"", final=True)
        text = "".join(self.parts)
        if self.truncated:
            return text + f"\n... (truncated at {self.limit} chars)"
        return text


class _CommandCapture(asyncio.SubprocessProtocol):
    def __init__(self, limit: int) -> None:
        self.stdout = _OutputPrefix(limit)
        self.stderr = _OutputPrefix(limit)
        self.sink = shell_output_sink.get()
        self.closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        if self.sink is not None:
            self.sink.append(fd, data)
        (self.stdout if fd == 1 else self.stderr).append(data)

    def result(self, returncode: int, *, timeout_diagnostic: str = "") -> dict[str, Any]:
        stdout, stderr = self.stdout.finish(), self.stderr.finish()
        result = {
            "returncode": returncode,
            "stdout": stdout,
            "stderr": "\n".join(filter(None, (stderr, timeout_diagnostic))),
            "timed_out": bool(timeout_diagnostic),
        }
        if self.sink is not None:
            outputs = self.sink.publish((self.stdout.truncated, self.stderr.truncated))
            if outputs:
                result["output_artifacts"] = outputs
        return result

    def connection_lost(self, exc: Exception | None) -> None:
        if exc is None:
            self.closed.set_result(None)
        else:
            self.closed.set_exception(exc)


async def _terminate_command(
    transport: asyncio.SubprocessTransport, capture: _CommandCapture, *, grace: float = 0,
) -> None:
    # POSIX shells and ordinary children share the private group created at spawn.
    # Close our read ends too: a detached descendant can retain a pipe descriptor.
    try:
        if os.name == "posix":
            if grace:
                try:
                    os.killpg(transport.get_pid(), signal.SIGTERM)
                    await asyncio.wait_for(asyncio.shield(capture.closed), grace)
                except (ProcessLookupError, TimeoutError):
                    pass
            try:
                os.killpg(transport.get_pid(), signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        transport.close()
        await asyncio.shield(capture.closed)


async def run_local_command(
    command: str | list[str],
    *,
    timeout_seconds: int,
    output_limit: int,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    termination_grace: float = 0,
) -> dict[str, Any]:
    """Run shell text or exact argv with bounded output and process-group cancellation."""
    capture = _CommandCapture(output_limit)
    loop = asyncio.get_running_loop()
    options = {
        "cwd": cwd, "env": env, "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE,
        "start_new_session": os.name == "posix",
    }
    if isinstance(command, str):
        pending = loop.subprocess_shell(lambda: capture, command, stdin=None, **options)
    else:
        pending = loop.subprocess_exec(lambda: capture, *command, stdin=asyncio.subprocess.DEVNULL, **options)
    spawn = asyncio.create_task(pending)
    try:
        transport, _ = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        transport, _ = await spawn
        await _terminate_command(transport, capture, grace=termination_grace)
        raise

    try:
        await asyncio.wait_for(asyncio.shield(capture.closed), timeout_seconds)
    except TimeoutError:
        await _terminate_command(transport, capture, grace=termination_grace)
        return capture.result(-1, timeout_diagnostic=f"Command timed out after {timeout_seconds}s")
    except asyncio.CancelledError:
        await _terminate_command(transport, capture, grace=termination_grace)
        raise
    else:
        return capture.result(transport.get_returncode())
    finally:
        transport.close()


class ShellPlugin(WairuPlugin):
    """Built-in plugin for shell and filesystem operations.

    Configuration (via ``[wairu.plugins.shell]``)::

        timeout = 30            # command timeout in seconds
        max_output = 50000      # max stdout/stderr chars
        max_read_size = 1000000 # max file read size in chars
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
        self.timeout: int = int(self.config.get("timeout", _DEFAULT_TIMEOUT))
        self.max_output: int = int(self.config.get("max_output", _DEFAULT_MAX_OUTPUT))
        self.max_read_size: int = int(self.config.get("max_read_size", _DEFAULT_MAX_READ))
        self.allowed_dirs: list[str] = self.config.get("allowed_dirs", [])
        self.blocked_commands: list[str] = self.config.get(
            "blocked_commands",
            ["rm -rf /", ":(){ :|:& };:"],
        )
        self._initialized = True

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    @tool(
        description="Execute a shell command and return stdout/stderr",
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
    ) -> dict[str, Any]:
        """Execute a shell command.

        Args:
            command: The shell command to execute.
            timeout: Override timeout in seconds (0 = use default).

        Returns:
            Dict with ``returncode``, ``stdout``, ``stderr``, ``timed_out``.
        """
        # Safety check: blocked commands
        for blocked in self.blocked_commands:
            if blocked in command:
                return {
                    "returncode": -1,
                    "stdout": "",
                    "stderr": f"Blocked command pattern: {blocked!r}",
                    "timed_out": False,
                }

        effective_timeout = timeout if timeout > 0 else self.timeout

        try:
            result = await run_local_command(
                command, timeout_seconds=effective_timeout, output_limit=self.max_output,
            )
        except Exception as e:
            logger.error("run_command failed: %s", e)
            return {
                "returncode": -1,
                "stdout": "",
                "stderr": str(e),
                "timed_out": False,
            }

        if receipt := shell_exit_receipt.get():
            await receipt(result)
        return result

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
        stop = Event()
        try:
            return await asyncio.to_thread(self._read_file_prefix, path, stop)
        finally:
            stop.set()

    def _read_file_prefix(self, path: str, stop: Event) -> dict[str, Any]:
        try:
            file_path = resolve_workspace_path(path, self.allowed_dirs)

            if not file_path.exists():
                return {"error": f"File not found: {path}"}

            if not file_path.is_file():
                return {"error": f"Not a file: {path}"}

            limit = self.max_read_size
            # Read one extra character to distinguish an exact fit from truncation.
            # Older negative limits used Python's suffix slice and need the full text.
            remaining = limit + 1
            parts = []
            with file_path.open("r", encoding="utf-8", errors="replace") as stream:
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
            return {"content": content, "size": file_size}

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
            file_path = resolve_workspace_path(path, self.allowed_dirs)

            # Create parent directories
            file_path.parent.mkdir(parents=True, exist_ok=True)

            data = content.encode("utf-8")
            revision = write_revision(file_path, data, expected_revision)

            return {
                "written": True,
                "revision": revision,
                "size": len(data),
                "path": str(file_path),
            }

        except Exception as e:
            logger.error("write_file failed for %s: %s", path, e)
            return {"error": str(e)}


__all__ = ["ShellPlugin"]
