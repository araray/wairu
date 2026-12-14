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
    require_pre_tool = true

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
With ``require_pre_tool``, the configured guard must exit zero. Otherwise,
missing or failed hook invocations preserve the existing allow policy.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass
from time import monotonic_ns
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
    require_pre_tool: bool = False

    @property
    def any_configured(self) -> bool:
        """Whether at least one hook command is configured."""
        return any((self.session_start, self.pre_tool, self.post_tool, self.require_pre_tool))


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


def build_hook_runner(section: Any, *, provider_config: Any = None) -> Optional["HookRunner"]:
    """Build a :class:`HookRunner` from a ``[wairu.hooks]`` section.

    Args:
        section: The raw config section (any type is tolerated).
        provider_config: Effective provider config used to identify custom key variables.

    Returns:
        A runner when at least one hook is configured, else ``None``
        (hooks disabled — the default).  Never raises.
    """
    if not isinstance(section, dict) or not section:
        return None
    required = section.get("require_pre_tool", False)
    if type(required) is not bool:
        logger.warning("[wairu.hooks] require_pre_tool must be a boolean. Pre-tool guard is unavailable.")
        section = {**section, "pre_tool": None}
        required = True
    settings = HookSettings(
        session_start=_parse_command(section, "session_start"),
        pre_tool=_parse_command(section, "pre_tool"),
        post_tool=_parse_command(section, "post_tool"),
        timeout=_parse_timeout(section),
        require_pre_tool=required,
    )
    if not settings.any_configured:
        return None
    runner = HookRunner(settings)
    runner.protect_provider_keys(provider_config)
    return runner


def _parse_timeout(section: dict[str, Any]) -> float:
    raw = section.get("timeout", DEFAULT_HOOK_TIMEOUT)
    try:
        timeout = float(raw)
    except (TypeError, ValueError):
        logger.warning("[wairu.hooks] timeout must be a number — using default")
        return DEFAULT_HOOK_TIMEOUT
    return timeout if math.isfinite(timeout) and timeout > 0 else DEFAULT_HOOK_TIMEOUT


@dataclass(frozen=True)
class HookOutcome:
    state: str
    allowed: bool
    elapsed_ns: int
    exit_code: int | None = None

    @property
    def denial(self):
        reason = {"timeout": "required pre_tool hook timed out", "unavailable": "required pre_tool hook unavailable"}
        return reason.get(self.state, PRE_TOOL_BLOCKED_ERROR)

    def trace_fields(self, phase):
        return {"phase": phase, **self.receipt_fields()}

    def receipt_fields(self) -> dict[str, Any]:
        return {"state": self.state, "allowed": self.allowed, "elapsed_ns": self.elapsed_ns, "exit_code": self.exit_code}


def valid_hook_outcome(phase: str, outcome: Any) -> bool:
    if not isinstance(outcome, dict) or outcome.keys() != {"state", "allowed", "elapsed_ns", "exit_code"}:
        return False
    state, allowed, elapsed, code = (outcome[field] for field in ("state", "allowed", "elapsed_ns", "exit_code"))
    if type(allowed) is not bool or type(elapsed) is not int or elapsed < 0:
        return False
    if phase == "post_tool" and not allowed:
        return False
    if state == "passed":
        return type(code) is int and code == 0 and allowed
    if state == "nonzero":
        return type(code) is int and code != 0 and allowed == (phase == "post_tool")
    return state in ("timeout", "unavailable") and code is None


class HookRunner:
    """Executes the configured lifecycle hooks.

    Async dispatch owns the hook process for cancellation. The synchronous
    entry points are retained for callers outside the event loop.
    """

    def __init__(self, settings: HookSettings) -> None:
        self._settings = settings
        self._provider_key_names: set[str] = set()

    def protect_provider_keys(self, config: Any) -> None:
        from wairu.credentials import provider_command_key_names

        self._provider_key_names.update(provider_command_key_names(config))

    @property
    def settings(self) -> HookSettings:
        """The parsed hook configuration."""
        return self._settings

    @property
    def has_pre_tool(self) -> bool:
        """Whether a ``pre_tool`` hook is configured."""
        return self._settings.require_pre_tool or self._settings.pre_tool is not None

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
        asyncio.run(self._run(
            "session_start",
            command,
            env={"WAIRU_SESSION_ID": str(session_id)},
            stdin_payload={"session_id": str(session_id)},
        ))

    def run_pre_tool(
        self,
        tool_name: str,
        risk_level: str,
        arguments: dict[str, Any],
    ) -> bool:
        """Return the pre-tool decision for synchronous callers."""
        return not self.has_pre_tool or asyncio.run(self.check_pre_tool(tool_name, risk_level, arguments)).allowed

    async def check_pre_tool(self, tool_name, risk_level, arguments):
        return await self._run(
            "pre_tool",
            self._settings.pre_tool,
            env={"WAIRU_TOOL_NAME": str(tool_name), "WAIRU_TOOL_RISK": str(risk_level)},
            stdin_payload=arguments,
        )

    def pre_tool_scope(self) -> str:
        from wairu.sessions.journal import contract_digest

        return contract_digest({
            "command": self._settings.pre_tool, "timeout": self._settings.timeout,
            "required": self._settings.require_pre_tool,
        })

    def run_post_tool(
        self,
        tool_name: str,
        risk_level: str,
        summary: dict[str, Any],
    ) -> None:
        """Fire the ``post_tool`` hook (exit code ignored)."""
        if self.has_post_tool:
            asyncio.run(self.observe_post_tool(tool_name, risk_level, summary))

    async def observe_post_tool(self, tool_name, risk_level, summary):
        return await self._run(
            "post_tool",
            self._settings.post_tool,
            env={"WAIRU_TOOL_NAME": str(tool_name), "WAIRU_TOOL_RISK": str(risk_level)},
            stdin_payload=summary,
        )

    def post_tool_scope(self) -> str:
        from wairu.sessions.journal import contract_digest

        return contract_digest({"command": self._settings.post_tool, "timeout": self._settings.timeout})

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _run(
        self,
        label: str,
        command: HookCommand | None,
        *,
        env: dict[str, str],
        stdin_payload: Any,
    ) -> HookOutcome:
        from wairu.credentials import provider_command_environment
        from wairu.sessions.local_process import run_local_command, shell_output_sink

        started = monotonic_ns()
        outcome, exit_code = "unavailable", None
        scope = shell_output_sink.set(None)
        try:
            if command is not None:
                payload = json.dumps(stdin_payload, default=str).encode("utf-8")
                result = await run_local_command(
                    command, timeout_seconds=self._settings.timeout, output_limit=0,
                    env={**provider_command_environment(key_names=self._provider_key_names), **env}, stdin_data=payload,
                )
                if result["timed_out"]:
                    outcome = "timeout"
                else:
                    exit_code = result["returncode"]
                    outcome = "passed" if exit_code == 0 else "nonzero"
        except Exception:
            pass
        finally:
            shell_output_sink.reset(scope)
        allowed = label != "pre_tool" or (outcome == "passed" or (
            outcome in {"timeout", "unavailable"} and not self._settings.require_pre_tool
        ))
        if outcome != "passed":
            logger.warning("%s hook %s%s", label, outcome, " · tool denied" if not allowed else "")
        return HookOutcome(outcome, allowed, monotonic_ns() - started, exit_code)


async def check_pre_tool_hook(runner, name, risk, arguments):
    if runner is None or not getattr(runner, "has_pre_tool", False):
        return None
    if isinstance(runner, HookRunner):
        return await runner.check_pre_tool(name, risk, arguments)
    started = monotonic_ns()
    try:
        allowed = bool(await asyncio.to_thread(runner.run_pre_tool, name, risk, arguments))
    except Exception:
        logger.warning("pre_tool hook invocation unavailable")
        return HookOutcome("unavailable", True, monotonic_ns() - started)
    return HookOutcome("passed" if allowed else "nonzero", allowed, monotonic_ns() - started)


async def observe_post_tool_hook(runner, name, risk, result, *, prepared_summary=None):
    if runner is None or not getattr(runner, "has_post_tool", False):
        return None
    started = monotonic_ns()
    try:
        summary = prepared_summary if prepared_summary is not None else build_post_tool_summary(name, result)
        if isinstance(runner, HookRunner):
            return await runner.observe_post_tool(name, risk, summary)
        await asyncio.to_thread(runner.run_post_tool, name, risk, summary)
    except Exception:
        logger.warning("post_tool hook invocation unavailable")
        return HookOutcome("unavailable", True, monotonic_ns() - started)
    return None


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


def valid_post_tool_summary(tool_name: str, summary: Any) -> bool:
    return (
        isinstance(summary, dict) and summary.keys() == {"tool", "success", "error", "result"}
        and summary["tool"] == tool_name and type(summary["success"]) is bool
        and isinstance(summary["result"], str) and len(summary["result"]) <= _MAX_SUMMARY_RESULT_CHARS
        and (summary["error"] is None or isinstance(summary["error"], str)
             and len(summary["error"]) <= _MAX_SUMMARY_RESULT_CHARS)
    )


__all__ = [
    "DEFAULT_HOOK_TIMEOUT",
    "PRE_TOOL_BLOCKED_ERROR",
    "HookRunner",
    "HookSettings",
    "build_hook_runner",
    "build_post_tool_summary",
]
