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
from pathlib import Path
from typing import Any, ClassVar

from wairu.plugins.base import WairuPlugin, tool

logger = logging.getLogger(__name__)

# Safety defaults
_DEFAULT_TIMEOUT: int = 30  # seconds
_DEFAULT_MAX_OUTPUT: int = 50_000  # characters
_DEFAULT_MAX_READ: int = 1_000_000  # characters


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
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=effective_timeout,
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return {
                    "returncode": -1,
                    "stdout": "",
                    "stderr": f"Command timed out after {effective_timeout}s",
                    "timed_out": True,
                }

            stdout = (stdout_bytes or b"").decode("utf-8", errors="replace")
            stderr = (stderr_bytes or b"").decode("utf-8", errors="replace")

            # Truncate large outputs
            if len(stdout) > self.max_output:
                stdout = stdout[: self.max_output] + f"\n... (truncated at {self.max_output} chars)"
            if len(stderr) > self.max_output:
                stderr = stderr[: self.max_output] + f"\n... (truncated at {self.max_output} chars)"

            return {
                "returncode": proc.returncode or 0,
                "stdout": stdout,
                "stderr": stderr,
                "timed_out": False,
            }

        except Exception as e:
            logger.error("run_command failed: %s", e)
            return {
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
        try:
            file_path = Path(path).expanduser().resolve()  # noqa: ASYNC240

            # Directory restriction check
            if self.allowed_dirs:
                allowed = any(
                    str(file_path).startswith(str(Path(d).expanduser().resolve()))  # noqa: ASYNC240
                    for d in self.allowed_dirs
                )
                if not allowed:
                    return {"error": f"Path {path} is outside allowed directories"}

            if not file_path.exists():
                return {"error": f"File not found: {path}"}

            if not file_path.is_file():
                return {"error": f"Not a file: {path}"}

            content = file_path.read_text(encoding="utf-8", errors="replace")

            if len(content) > self.max_read_size:
                content = (
                    content[: self.max_read_size]
                    + f"\n... (truncated at {self.max_read_size} chars)"
                )

            return {
                "content": content,
                "size": file_path.stat().st_size,
            }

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
    async def write_file(self, path: str, content: str) -> dict[str, Any]:
        """Write content to a file.

        Args:
            path: Absolute or relative file path.
            content: The text content to write.

        Returns:
            Dict with ``written`` (bool) and ``size`` (int), or ``error``.
        """
        try:
            file_path = Path(path).expanduser().resolve()  # noqa: ASYNC240

            # Directory restriction check
            if self.allowed_dirs:
                allowed = any(
                    str(file_path).startswith(str(Path(d).expanduser().resolve()))  # noqa: ASYNC240
                    for d in self.allowed_dirs
                )
                if not allowed:
                    return {"error": f"Path {path} is outside allowed directories"}

            # Create parent directories
            file_path.parent.mkdir(parents=True, exist_ok=True)

            file_path.write_text(content, encoding="utf-8")

            return {
                "written": True,
                "size": len(content.encode("utf-8")),
                "path": str(file_path),
            }

        except Exception as e:
            logger.error("write_file failed for %s: %s", path, e)
            return {"error": str(e)}


__all__ = ["ShellPlugin"]
