# tests/unit/test_hooks.py
"""
Unit tests for F3 [wairu.hooks] lifecycle hooks.

Covers:
- build_hook_runner: disabled by default (empty/missing/invalid config)
- pre_tool: env (WAIRU_TOOL_NAME / WAIRU_TOOL_RISK) + JSON args on stdin;
  non-zero exit blocks; spawn failures and timeouts are non-fatal (allow)
- post_tool: result summary on stdin; non-zero exit ignored (non-fatal)
- session_start: fired exactly once per session init
- ToolDispatcher wiring: a blocking pre_tool prevents handler execution and
  records the documented error payload; post_tool failures don't break the
  turn
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import AsyncMock

import pytest

from wairu.sessions.hooks import (
    DEFAULT_HOOK_TIMEOUT,
    PRE_TOOL_BLOCKED_ERROR,
    HookRunner,
    HookSettings,
    build_hook_runner,
    build_post_tool_summary,
)
from wairu.sessions.tool_dispatch import ToolDispatcher


@pytest.mark.asyncio
async def test_verifier_hook_cycle_timeout_preserves_the_started_receipt(tmp_path, monkeypatch):
    from wairu.sessions import darwin_verifier_job
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.required_check import ShellTestPolicy

    async def stalled_hook(*args):
        await asyncio.Event().wait()

    hooks = HookRunner(HookSettings(post_tool="observe-check"))
    monkeypatch.setattr(hooks, "observe_post_tool", stalled_hook)
    monkeypatch.setattr(darwin_verifier_job, "time", SimpleNamespace(time=lambda: 9.99))
    recording = SimpleNamespace(
        writer=SimpleNamespace(id="turn", parent=None, workspace=tmp_path, journal=SessionJournal(tmp_path / "journal")),
        opening={"verifier_arguments": {"command": "verify"}},
        verifier_test_policy=ShellTestPolicy.STANDARD,
        session_id="session", extra={}, checkpoint=AsyncMock(), check_resume_boundary=lambda: None,
    )
    job = darwin_verifier_job.DarwinVerifierJob(recording, {
        "id": "job", "output_limit": 100, "pipefail": False, "absolute_deadline": 10,
        "post_hook": {"scope": hooks.post_tool_scope(), "risk": "high"},
    })

    with pytest.raises(ValueError, match="cycle deadline elapsed during the post-tool hook"):
        await job.observe_post_hook(hooks, {"status": "exited", "returncode": 0, "timed_out": False})
    [due, started] = [entry.kwargs["extra"] for entry in recording.checkpoint.await_args_list]
    assert due == {"verifier_post_hook": "job"}
    assert started == {"pending_tool_hook": {"phase": "post_tool", "tool": "run_command", "verifier_job": "job"}}


# =========================================================================
# build_hook_runner
# =========================================================================


class TestBuildHookRunner:
    """Hooks are disabled unless explicitly configured."""

    def test_empty_or_missing_section_disables(self):
        assert build_hook_runner({}) is None
        assert build_hook_runner(None) is None
        assert build_hook_runner("not a dict") is None

    def test_blank_commands_disable(self):
        assert build_hook_runner({"pre_tool": "   "}) is None
        assert build_hook_runner({"pre_tool": 42}) is None
        assert build_hook_runner({"pre_tool": ["ok", 42]}) is None

    def test_string_and_list_commands_accepted(self):
        runner = build_hook_runner({"pre_tool": "true", "post_tool": ["echo", "hi"]})
        assert runner is not None
        assert runner.has_pre_tool
        assert runner.has_post_tool
        assert runner.settings.session_start is None

    def test_default_config_leaves_hooks_disabled(self):
        """The shipped default config documents hooks but enables none."""
        from wairu.config import load_default_config

        section = load_default_config().get("wairu", {}).get("hooks", {})
        assert build_hook_runner(section) is None

    def test_timeout_parsing(self):
        runner = build_hook_runner({"pre_tool": "true", "timeout": 3})
        assert runner is not None
        assert runner.settings.timeout == 3.0
        bad = build_hook_runner({"pre_tool": "true", "timeout": "soon"})
        assert bad is not None
        assert bad.settings.timeout == DEFAULT_HOOK_TIMEOUT
        negative = build_hook_runner({"pre_tool": "true", "timeout": -1})
        assert negative is not None
        assert negative.settings.timeout == DEFAULT_HOOK_TIMEOUT


# =========================================================================
# HookRunner behaviour (real subprocesses)
# =========================================================================


class TestPreToolHook:
    """pre_tool env/stdin payload and blocking semantics."""

    def test_zero_exit_allows(self):
        runner = HookRunner(HookSettings(pre_tool="exit 0"))
        assert runner.run_pre_tool("write_file", "medium", {"path": "x"}) is True

    def test_non_zero_exit_blocks(self):
        runner = HookRunner(HookSettings(pre_tool="exit 3"))
        assert runner.run_pre_tool("write_file", "medium", {"path": "x"}) is False

    def test_env_and_stdin_payload(self, tmp_path):
        capture = tmp_path / "capture.txt"
        runner = HookRunner(
            HookSettings(
                pre_tool=(
                    f'cat > "{capture}"; echo >> "{capture}"; '
                    f'echo "$WAIRU_TOOL_NAME $WAIRU_TOOL_RISK" >> "{capture}"'
                )
            )
        )
        arguments = {"path": "/tmp/f.txt", "content": "hello"}
        assert runner.run_pre_tool("write_file", "medium", arguments) is True
        lines = capture.read_text().splitlines()
        assert json.loads(lines[0]) == arguments
        assert lines[1] == "write_file medium"

    def test_list_command_receives_stdin(self, tmp_path):
        capture = tmp_path / "capture.json"
        runner = HookRunner(
            HookSettings(pre_tool=["/bin/sh", "-c", f'cat > "{capture}"'])
        )
        assert runner.run_pre_tool("grep", "low", {"pattern": "x"}) is True
        assert json.loads(capture.read_text()) == {"pattern": "x"}

    def test_spawn_failure_is_non_fatal_and_allows(self):
        runner = HookRunner(
            HookSettings(pre_tool=["/nonexistent/hook-binary-xyz"])
        )
        assert runner.run_pre_tool("write_file", "medium", {}) is True

    def test_timeout_is_non_fatal_and_allows(self):
        runner = HookRunner(HookSettings(pre_tool="sleep 5", timeout=0.2))
        assert runner.run_pre_tool("write_file", "medium", {}) is True

    def test_unserializable_arguments_degrade_to_empty_payload(self, tmp_path):
        capture = tmp_path / "capture.json"
        runner = HookRunner(HookSettings(pre_tool=f'cat > "{capture}"'))
        assert runner.run_pre_tool("t", "low", {"obj": object()}) is True
        # default=str stringifies the object, so it still serializes.
        assert "obj" in json.loads(capture.read_text())


class TestPostAndSessionStartHooks:
    """post_tool exit is ignored; session_start fires with session id."""

    def test_post_tool_failure_is_non_fatal(self):
        runner = HookRunner(HookSettings(post_tool="exit 9"))
        # Must simply not raise.
        runner.run_post_tool("write_file", "medium", {"tool": "write_file", "success": True})

    def test_post_tool_receives_summary(self, tmp_path):
        capture = tmp_path / "capture.json"
        runner = HookRunner(HookSettings(post_tool=f'cat > "{capture}"'))
        summary = build_post_tool_summary(
            "write_file", {"success": True, "result": {"written": True}, "error": None}
        )
        runner.run_post_tool("write_file", "medium", summary)
        payload = json.loads(capture.read_text())
        assert payload["tool"] == "write_file"
        assert payload["success"] is True
        assert payload["error"] is None
        assert json.loads(payload["result"]) == {"written": True}

    def test_session_start_fired_with_session_id(self, tmp_path):
        capture = tmp_path / "sessions.log"
        runner = HookRunner(
            HookSettings(session_start=f'echo "$WAIRU_SESSION_ID" >> "{capture}"')
        )
        runner.run_session_start("abc123")
        assert capture.read_text().splitlines() == ["abc123"]

    def test_build_post_tool_summary_truncates(self):
        summary = build_post_tool_summary("t", {"success": True, "result": "y" * 10_000})
        assert len(summary["result"]) == 4000


# =========================================================================
# Dispatcher wiring
# =========================================================================


@dataclass
class _ToolDef:
    name: str
    handler: Callable[..., Any]
    description: str = "d"
    parameters: dict[str, Any] = field(default_factory=dict)
    requires_approval: bool = False
    risk_level: str = "low"
    idempotent: bool = False


def _tool_call_raw(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"message": {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}


class _FakeLLMCore:
    def __init__(self, chat_texts: list[str], raw_seq: list[Any]):
        self._chat_texts = list(chat_texts)
        self._raw_seq = list(raw_seq)
        self.chat_messages: list[str] = []

    async def chat(self, message, session_id, system_message=None, provider_name=None,
                   model_name=None, enable_rag=False, save_session=True, tools=None):
        self.chat_messages.append(message)
        return self._chat_texts.pop(0) if self._chat_texts else "done"

    def get_last_raw_response(self, session_id):
        return self._raw_seq.pop(0) if self._raw_seq else None


class TestDispatcherHookWiring:
    """pre_tool gates every execution; post_tool runs after; both opt-in."""

    async def test_pre_tool_block_prevents_execution(self):
        handler = AsyncMock(return_value="never")
        tool = _ToolDef(name="run_command", handler=handler)
        llm = _FakeLLMCore(
            chat_texts=["", "acknowledged"],
            raw_seq=[_tool_call_raw("run_command", {"command": "ls"}), None],
        )
        hooks = HookRunner(HookSettings(pre_tool="exit 1"))
        d = ToolDispatcher(llm, "sid", tools=[tool], hooks=hooks)
        result = await d.run_turn("run", "SYS")
        handler.assert_not_awaited()
        assert result.tools_executed == []
        # The documented error payload is fed back to the model.
        assert PRE_TOOL_BLOCKED_ERROR in llm.chat_messages[1]

    @pytest.mark.parametrize(("command", "expected"), [
        ("sleep 5", "timeout"), (["/missing/wairu-fixture"], "unavailable"), (None, "unavailable"),
    ])
    async def test_required_guard_blocks_lite_and_darwin_and_records_the_reason(self, tmp_path, command, expected):
        from wairu.sessions.trace import TraceRecorder, inspect_trace

        hooks = build_hook_runner({"pre_tool": command, "timeout": .1, "require_pre_tool": True})
        handler = AsyncMock(return_value={"changed": True})
        tool = _ToolDef(name="write_file", handler=handler)
        llm = _FakeLLMCore(["", "done"], [_tool_call_raw("write_file", {"path": "fixture-private"}), None])
        capture = tmp_path / "trace.jsonl"
        recorder = TraceRecorder(capture)
        try:
            dispatcher = ToolDispatcher(llm, "sid", tools=[tool], hooks=hooks, recorder=recorder)
            result = await dispatcher.run_turn("change the file", "SYS")
        finally:
            await recorder.aclose(0)
        assert not result.tools_executed
        reason = "timed out" if expected == "timeout" else "unavailable"
        assert f"required pre_tool hook {reason}" in llm.chat_messages[-1]
        [observation] = inspect_trace(capture)["tool_calls"]
        [guard] = observation["hooks"]
        assert guard["state"] == expected and guard["allowed"] is False
        assert observation["last_observation"] == "call.blocked"
        assert "fixture-private" not in capture.read_text()

        darwin = _darwin_session(hooks)._make_darwin_tool_handler(tool)
        with pytest.raises(RuntimeError, match=f"required pre_tool hook {reason}"):
            await darwin(path="fixture-private")
        handler.assert_not_awaited()

    async def test_pre_tool_env_and_stdin_from_dispatcher(self, tmp_path):
        capture = tmp_path / "capture.txt"
        handler = AsyncMock(return_value="ok")
        tool = _ToolDef(name="grep", handler=handler, risk_level="low")
        llm = _FakeLLMCore(
            chat_texts=["", "done"],
            raw_seq=[_tool_call_raw("grep", {"pattern": "x", "path": "."}), None],
        )
        hooks = HookRunner(
            HookSettings(
                pre_tool=(
                    f'cat > "{capture}"; echo >> "{capture}"; '
                    f'echo "$WAIRU_TOOL_NAME $WAIRU_TOOL_RISK" >> "{capture}"'
                )
            )
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], hooks=hooks)
        await d.run_turn("search", "SYS")
        handler.assert_awaited_once()
        lines = capture.read_text().splitlines()
        assert json.loads(lines[0]) == {"pattern": "x", "path": "."}
        assert lines[1] == "grep low"

    async def test_post_tool_failure_does_not_break_turn(self, tmp_path):
        from wairu.sessions.trace import TraceRecorder, inspect_trace

        handler = AsyncMock(return_value="ok")
        tool = _ToolDef(name="grep", handler=handler)
        llm = _FakeLLMCore(
            chat_texts=["", "final"],
            raw_seq=[_tool_call_raw("grep", {"pattern": "x"}), None],
        )
        hooks = HookRunner(HookSettings(post_tool="echo fixture-private >&2; exit 7"))
        path = tmp_path / "trace.jsonl"
        recorder = TraceRecorder(path)
        try:
            d = ToolDispatcher(llm, "sid", tools=[tool], hooks=hooks, recorder=recorder)
            result = await d.run_turn("search", "SYS")
        finally:
            await recorder.aclose(0)
        assert result.response_text == "final"
        assert result.tools_executed[0]["success"] is True
        [observation] = inspect_trace(path)["tool_calls"]
        [hook] = observation["hooks"]
        assert (hook["phase"], hook["state"], hook["exit_code"]) == ("post_tool", "nonzero", 7)
        assert observation["last_observation"] == "effect.succeeded"
        assert "fixture-private" not in path.read_text()

    async def test_recorded_effect_is_durable_when_cancelled_during_post_hook(self, tmp_path, monkeypatch):
        from wairu.sessions.coding_receipts import CodingReceipts
        from wairu.sessions.journal import SessionJournal
        from wairu.sessions.trace_timeline import format_timeline_entry, project_coding_timeline

        journal = SessionJournal(tmp_path / "journal")
        turn = CodingReceipts(journal, str(tmp_path), parent="owner")
        await turn.open_interactive(llmcore_session_id="owner")
        call = {"id": "write", "name": "write_file", "arguments": {}}
        await turn.add("attempt.started", "0", step=0)
        await turn.add("attempt.settled", "0", step=0, text="", calls=[call])
        before_post = asyncio.Event()

        async def observe(*_):
            before_post.set()
            await asyncio.Event().wait()

        hooks = HookRunner(HookSettings(post_tool="true"))
        monkeypatch.setattr(hooks, "observe_post_tool", observe)
        handler = AsyncMock(return_value={"written": True})
        tool = _ToolDef(name=call["name"], handler=handler)
        dispatcher = ToolDispatcher(_FakeLLMCore([], []), "owner", tools=[tool], hooks=hooks)
        entries = [(tool, None)]

        def run(receipts):
            return dispatcher._recorded_call(
                receipts, 0, call, entries, None, advertised_names={tool.name},
                tools_executed=[], pending_approvals=[],
            )

        task = asyncio.create_task(run(turn))
        try:
            await asyncio.wait_for(before_post.wait(), timeout=3)
            resumed = CodingReceipts(journal, str(tmp_path), turn.id, parent="owner")
            resumed.load()
            saved = resumed.results[resumed.call_key(0, call["id"])]
            assert saved["executed"] and saved["result"]["result"] == {"written": True}
            [reported] = resumed.status()["calls"]
            [hook] = reported["hooks"]
            assert hook["phase"] == "post_tool" and hook["state"] == "unconfirmed"
            assert hook["source_sequence"] < hook["started_sequence"]
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert await asyncio.wait_for(run(resumed), timeout=3) == saved["result"]
        resumed.load()
        assert resumed.status()["calls"][0]["hooks"] == [hook]
        entries, _, _ = project_coding_timeline(journal.replay(str(tmp_path), "coding", turn.id))
        start = entries[hook["started_sequence"]]
        assert start["hook"]["state"] == "unconfirmed"
        assert entries[hook["source_sequence"]]["outcome"] == "succeeded"
        assert "Post-tool observer · unconfirmed" in format_timeline_entry(start)
        handler.assert_awaited_once()

    async def test_post_tool_receives_execution_summary(self, tmp_path):
        capture = tmp_path / "capture.json"
        handler = AsyncMock(return_value={"count": 2})
        tool = _ToolDef(name="grep", handler=handler)
        llm = _FakeLLMCore(
            chat_texts=["", "final"],
            raw_seq=[_tool_call_raw("grep", {"pattern": "x"}), None],
        )
        hooks = HookRunner(HookSettings(post_tool=f'cat > "{capture}"'))
        d = ToolDispatcher(llm, "sid", tools=[tool], hooks=hooks)
        await d.run_turn("search", "SYS")
        payload = json.loads(capture.read_text())
        assert payload["tool"] == "grep"
        assert payload["success"] is True

    async def test_no_hooks_configured_no_behavior_change(self):
        handler = AsyncMock(return_value="ok")
        tool = _ToolDef(name="grep", handler=handler)
        llm = _FakeLLMCore(
            chat_texts=["", "final"],
            raw_seq=[_tool_call_raw("grep", {"pattern": "x"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool])
        result = await d.run_turn("search", "SYS")
        handler.assert_awaited_once()
        assert result.tools_executed[0]["success"] is True


# =========================================================================
# session_start wiring (REPL)
# =========================================================================


class TestSessionStartWiring:
    """The REPL fires session_start exactly once per session init."""

    async def test_repl_init_hooks_fires_once(self, tmp_path):
        from wairu.repl.session import REPLSession

        capture = tmp_path / "starts.log"
        session = REPLSession.__new__(REPLSession)
        session.session_id = "sess42"
        session._config = {
            "wairu": {"hooks": {"session_start": f'echo "$WAIRU_SESSION_ID" >> "{capture}"'}}
        }
        session._hook_runner = None
        session._session_start_hook_fired = False

        await session._init_hooks()
        await session._init_hooks()  # re-init must not fire again
        assert capture.read_text().splitlines() == ["sess42"]
        assert session._hook_runner is not None

    async def test_repl_init_hooks_disabled_by_default(self):
        from wairu.repl.session import REPLSession

        session = REPLSession.__new__(REPLSession)
        session.session_id = "sess42"
        session._config = {"wairu": {}}
        session._hook_runner = "sentinel"
        session._session_start_hook_fired = False

        await session._init_hooks()
        assert session._hook_runner is None


# =========================================================================
# Darwin engine wiring
# =========================================================================


def _darwin_session(hooks: Any) -> Any:
    from tests.conftest import build_fly_session

    session = build_fly_session(execution_engine="darwin")
    session._hook_runner = hooks
    return session


class TestDarwinHookWiring:
    """The Darwin ToolManager handlers honor pre/post tool hooks too (F3)."""

    async def test_pre_tool_block_prevents_execution(self):
        handler = AsyncMock(return_value="never")
        tool = _ToolDef(name="write_file", handler=handler)
        session = _darwin_session(HookRunner(HookSettings(pre_tool="exit 1")))
        darwin_handler = session._make_darwin_tool_handler(tool)
        with pytest.raises(RuntimeError, match=PRE_TOOL_BLOCKED_ERROR):
            await darwin_handler(path="/tmp/x", content="x")
        handler.assert_not_awaited()

    async def test_pre_tool_allow_executes_and_post_tool_gets_summary(self, tmp_path):
        capture = tmp_path / "capture.json"
        handler = AsyncMock(return_value={"count": 2})
        tool = _ToolDef(name="grep", handler=handler)
        session = _darwin_session(
            HookRunner(HookSettings(pre_tool="true", post_tool=f'cat > "{capture}"'))
        )
        darwin_handler = session._make_darwin_tool_handler(tool)
        result = await darwin_handler(pattern="x")
        handler.assert_awaited_once()
        assert result == {"count": 2}
        payload = json.loads(capture.read_text())
        assert payload["tool"] == "grep"
        assert payload["success"] is True

    async def test_post_tool_failure_is_non_fatal(self):
        handler = AsyncMock(return_value="ok")
        tool = _ToolDef(name="grep", handler=handler)
        session = _darwin_session(HookRunner(HookSettings(post_tool="exit 7")))
        darwin_handler = session._make_darwin_tool_handler(tool)
        assert await darwin_handler(pattern="x") == "ok"

    async def test_no_hooks_no_behavior_change(self):
        handler = AsyncMock(return_value="ok")
        tool = _ToolDef(name="grep", handler=handler)
        session = _darwin_session(None)
        darwin_handler = session._make_darwin_tool_handler(tool)
        assert await darwin_handler(pattern="x") == "ok"
        handler.assert_awaited_once()
