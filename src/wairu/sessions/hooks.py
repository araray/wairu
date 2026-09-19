# src/wairu/sessions/hooks.py
"""
User-configurable lifecycle hooks (F3) — the Claude Code hooks model.

Configured under ``[wairu.hooks]``; every key is a shell command string
(run through the shell) or an argv list (run directly)::

    [wairu.hooks]
    session_start = "notify-send 'wairu session started'"
    pre_tool = ["/usr/local/bin/wairu-guard"]
    post_tool = "logger -t wairu-tool"
    timeout = 10          # seconds per hook run (default 10)

Semantics:

* ``session_start`` — runs once at session init with ``WAIRU_SESSION_ID``
  in the environment and ``{"session_id": ...}`` on stdin.
* ``pre_tool`` — runs before EVERY tool execution with ``WAIRU_TOOL_NAME``
  and ``WAIRU_TOOL_RISK`` in the environment and the JSON tool arguments on
  stdin.  A non-zero exit BLOCKS the tool: the dispatcher records
  ``{"error": "blocked by pre_tool hook"}`` instead of executing.
* ``post_tool`` — runs after every tool execution with the same environment
  variables and a JSON result summary on stdin; its exit code is ignored.

Hooks are disabled by default (no ``[wairu.hooks]`` section → no runner).
Hook failures — spawn errors, timeouts — are logged and never fatal: only
the deliberate non-zero exit of ``pre_tool`` has an effect (the block).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

#: Default per-hook timeout in seconds.
DEFAULT_HOOK_TIMEOUT = 10.0

#: The error payload recorded when ``pre_tool`` blocks a tool.
PRE_TOOL_BLOCKED_ERROR = "blocked by pre_tool hook"

#: A hook command: shell string or argv list.
HookCommand = Union[str, list[str]]

#: Cap on the ``result`` string in the post_tool summary payload.
_MAX_SUMMARY_RESULT_CHARS = 4000


@dataclass(frozen=True)
class HookSettings:
    """Parsed ``[wairu.hooks]`` configuration.

    Attributes:
        session_start: Command run once at session init (or ``None``).
        pre_tool: Command run before every tool execution (or ``None``).
        post_tool: Command run after every tool execution (or ``None``).
        timeout: Per-run timeout in seconds.
    """

    session_start: Optional[HookCommand] = None
    pre_tool: Optional[HookCommand] = None
    post_tool: Optional[HookCommand] = None
    timeout: float = DEFAULT_HOOK_TIMEOUT

    @property
    def any_configured(self) -> bool:
        """Whether at least one hook command is configured."""
        return any((self.session_start, self.pre_tool, self.post_tool))


def _parse_command(section: dict[str, Any], key: str) -> Optional[HookCommand]:
    """Extract one hook command from the config section (invalid → None)."""
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return [str(item) for item in value]
    logger.warning("[wairu.hooks] %s must be a command string or list of strings — ignored", key)
    return None


def build_hook_runner(section: Any) -> Optional["HookRunner"]:
    """Build a :class:`HookRunner` from a ``[wairu.hooks]`` section.

    Args:
        section: The raw config section (any type is tolerated).

    Returns:
        A runner when at least one hook is configured, else ``None``
        (hooks disabled — the default).  Never raises.
    """
    if not isinstance(section, dict) or not section:
        return None
    settings = HookSettings(
        session_start=_parse_command(section, "session_start"),
        pre_tool=_parse_command(section, "pre_tool"),
        post_tool=_parse_command(section, "post_tool"),
        timeout=_parse_timeout(section),
    )
    if not settings.any_configured:
        return None
    return HookRunner(settings)


def _parse_timeout(section: dict[str, Any]) -> float:
    raw = section.get("timeout", DEFAULT_HOOK_TIMEOUT)
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        logger.warning("[wairu.hooks] timeout must be a number — using default")
        return DEFAULT_HOOK_TIMEOUT
    return timeout if timeout > 0 else DEFAULT_HOOK_TIMEOUT


class HookRunner:
    """Executes the configured lifecycle hooks.

    All methods are synchronous (async callers run them via
    ``asyncio.to_thread``) and never raise — the only observable failure is
    :meth:`run_pre_tool` returning ``False`` on a hook's deliberate
    non-zero exit.
    """

    def __init__(self, settings: HookSettings) -> None:
        self._settings = settings

    @property
    def settings(self) -> HookSettings:
        """The parsed hook configuration."""
        return self._settings

    @property
    def has_pre_tool(self) -> bool:
        """Whether a ``pre_tool`` hook is configured."""
        return self._settings.pre_tool is not None

    @property
    def has_post_tool(self) -> bool:
        """Whether a ``post_tool`` hook is configured."""
        return self._settings.post_tool is not None

    # ------------------------------------------------------------------
    # Hook entry points
    # ------------------------------------------------------------------

    def run_session_start(self, session_id: str) -> None:
        """Fire the ``session_start`` hook (exit code ignored)."""
        command = self._settings.session_start
        if command is None:
            return
        self._run(
            "session_start",
            command,
            env={"WAIRU_SESSION_ID": str(session_id)},
            stdin_payload={"session_id": str(session_id)},
        )

    def run_pre_tool(
        self,
        tool_name: str,
        risk_level: str,
        arguments: dict[str, Any],
    ) -> bool:
        """Fire the ``pre_tool`` hook for one tool execution.

        Args:
            tool_name: Tool about to execute (→ ``WAIRU_TOOL_NAME``).
            risk_level: The tool's risk level (→ ``WAIRU_TOOL_RISK``).
            arguments: Tool arguments, sent as JSON on stdin.

        Returns:
            ``False`` only when the hook ran and exited non-zero (block the
            tool); ``True`` otherwise — including when the hook itself
            failed to run or timed out (logged, non-fatal).
        """
        command = self._settings.pre_tool
        if command is None:
            return True
        completed = self._run(
            "pre_tool",
            command,
            env={"WAIRU_TOOL_NAME": str(tool_name), "WAIRU_TOOL_RISK": str(risk_level)},
            stdin_payload=arguments,
        )
        if completed is None:
            return True  # hook failure is non-fatal — only a real exit blocks
        if completed.returncode != 0:
            logger.info(
                "pre_tool hook blocked %s (exit %d)%s",
                tool_name,
                completed.returncode,
                self._stderr_note(completed),
            )
            return False
        return True

    def run_post_tool(
        self,
        tool_name: str,
        risk_level: str,
        summary: dict[str, Any],
    ) -> None:
        """Fire the ``post_tool`` hook (exit code ignored)."""
        command = self._settings.post_tool
        if command is None:
            return
        self._run(
            "post_tool",
            command,
            env={"WAIRU_TOOL_NAME": str(tool_name), "WAIRU_TOOL_RISK": str(risk_level)},
            stdin_payload=summary,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _run(
        self,
        label: str,
        command: HookCommand,
        *,
        env: dict[str, str],
        stdin_payload: Any,
    ) -> Optional[subprocess.CompletedProcess[bytes]]:
        """Run one hook command; ``None`` on spawn failure/timeout."""
        try:
            payload = json.dumps(stdin_payload, default=str).encode("utf-8")
        except (TypeError, ValueError):
            payload = b"{}"
        try:
            # Deliberate shell execution: commands come from the user's own
            # config file (same trust domain as the shell they run wairu in).
            return subprocess.run(
                command,
                shell=isinstance(command, str),
                input=payload,
                env={**os.environ, **env},
                capture_output=True,
                timeout=self._settings.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            logger.warning("%s hook timed out after %.1fs — ignored", label, self._settings.timeout)
            return None
        except Exception as e:
            logger.warning("%s hook failed to run: %s — ignored", label, e)
            return None

    @staticmethod
    def _stderr_note(completed: subprocess.CompletedProcess[bytes]) -> str:
        stderr = (completed.stderr or b"").decode("utf-8", errors="replace").strip()
        return f": {stderr[:500]}" if stderr else ""


def build_post_tool_summary(tool_name: str, exec_result: dict[str, Any]) -> dict[str, Any]:
    """Build the JSON payload sent to ``post_tool`` on stdin.

    Args:
        tool_name: The executed tool's name.
        exec_result: Dispatcher execution result
            (``success``/``result``/``error``).

    Returns:
        ``{"tool", "success", "error", "result"}`` with ``result``
        stringified and truncated.
    """
    result = exec_result.get("result")
    if isinstance(result, (dict, list)):
        try:
            result_str = json.dumps(result, default=str)
        except (TypeError, ValueError):
            result_str = str(result)
    else:
        result_str = "" if result is None else str(result)
    return {
        "tool": tool_name,
        "success": bool(exec_result.get("success")),
        "error": exec_result.get("error"),
        "result": result_str[:_MAX_SUMMARY_RESULT_CHARS],
    }


__all__ = [
    "DEFAULT_HOOK_TIMEOUT",
    "PRE_TOOL_BLOCKED_ERROR",
    "HookRunner",
    "HookSettings",
    "build_hook_runner",
    "build_post_tool_summary",
]
