# tests/unit/test_darwin_handler_builder.py
"""W4 gates: ONE darwin tool-handler pipeline (plan §3.4).

``build_darwin_tool_handler`` replaces the three divergent per-surface
closures with a FIXED enforcement order::

    authority → argument schema → pre_tool → moderation → approval → authority → execute →
    record-result → post_tool

Covered here:

* the order assertion (instrumented stages record their invocation
  sequence) for the builder and through each surface's thin wrapper;
* approval regressions per path — fly queue+raise (and the documented
  behavior change: a pre_tool-vetoed / moderation-blocked call no longer
  queues a pending approval), REPL interactive with the diff-preview
  context, headless policy denial;
* headless GAINS the persona allowlist check;
* the F9 recorder fires on success before post_tool;
* per-call outcome telemetry (the headless ``tool_calls`` diagnostics).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from wairu.plugins.base import ToolDefinition
from wairu.sessions.darwin_stream import build_darwin_tool_handler

pytestmark = pytest.mark.asyncio


class _Recorder:
    """Shared event log every instrumented stage appends to."""

    def __init__(self) -> None:
        self.events: list[str] = []


def _make_tool(
    recorder: _Recorder,
    *,
    name: str = "probe",
    requires_approval: bool = False,
    succeed: bool = True,
) -> ToolDefinition:
    async def handler(**kwargs: Any) -> Any:
        recorder.events.append("execute")
        if not succeed:
            return {"error": "boom"}
        return {"out": "fine"}

    return ToolDefinition(
        name=name,
        description="",
        parameters={},
        handler=handler,
        requires_approval=requires_approval,
        risk_level="low",
    )


def _instrumented_stages(recorder: _Recorder, *, approve: bool = True):
    """persona/hooks/moderation/approval/recorder doubles that log calls."""

    def persona_allow():
        recorder.events.append("persona")
        return None  # unrestricted

    hooks = SimpleNamespace(
        has_pre_tool=True,
        has_post_tool=True,
        run_pre_tool=lambda name, risk, args: (recorder.events.append("pre_tool"), True)[1],
        run_post_tool=lambda name, risk, summary: recorder.events.append("post_tool"),
    )

    class Guard:
        async def check(self, text: str, *, context: str):
            recorder.events.append("moderation")
            return SimpleNamespace(allowed=True, reason=None)

    async def approval(tool_def, arguments):
        recorder.events.append("approval")
        if not approve:
            raise PermissionError(f"Tool '{tool_def.name}' denied by test")

    def record_result(name, structured):
        recorder.events.append("record")

    return persona_allow, hooks, Guard(), approval, record_result


class TestFixedOrder:
    @pytest.mark.parametrize(("name", "arguments"), [
        ("patch_file", {"old_string": "before", "new_string": "after"}),
        ("edit_file", {"edits": [{"old": "before", "new": "after"}]}),
    ])
    async def test_repeated_edit_path_requires_a_new_review(self, tmp_path, monkeypatch, name, arguments):
        from wairu.plugins.builtin.files import FilesPlugin
        from wairu.sessions.mutation_preview import compute_mutation_preview

        workspace = tmp_path / "engine"
        workspace.mkdir()
        target = workspace / "sample.cpp"
        target.write_text("before\n")
        monkeypatch.chdir(workspace)
        plugin = FilesPlugin({"allowed_dirs": [str(workspace)]})
        await plugin.initialize()
        definition = next(tool for tool in plugin.get_tools() if tool.name == name)
        pre_tool = Mock(return_value=True)
        hooks = SimpleNamespace(has_pre_tool=True, run_pre_tool=pre_tool)

        async def approve(definition, arguments):
            assert arguments["path"] == target.name and target.read_text() == "before\n"
            return compute_mutation_preview(definition.name, arguments, definition=definition)

        approval = AsyncMock(side_effect=approve)
        outcomes = []
        handler = build_darwin_tool_handler(definition, hooks=lambda: hooks, approval=approval, on_outcome=outcomes.append)
        with pytest.raises(ValueError, match=f'Retry {name} with path "sample.cpp"'):
            await handler(path=f"engine/{target.name}", **arguments)

        assert outcomes == [{"name": name, "approved": False, "ok": False, "error_code": "workspace_path_prefix"}]
        pre_tool.assert_not_called()
        approval.assert_not_called()
        assert target.read_text() == "before\n"

        await handler(path=target.name, **arguments)
        assert pre_tool.call_count == approval.await_count == 1
        assert target.read_text() == "after\n"

    @pytest.mark.parametrize(
        "arguments",
        [{}, {"path": ["private-data"]}, {"path": "target", "extra": True}, {"path": "target", "limit": float("nan")}],
    )
    @pytest.mark.parametrize("feedback", [True, False])
    async def test_invalid_arguments_do_not_reach_hooks_or_approval(self, arguments, feedback):
        recorder = _Recorder()
        persona, hooks, guard, approval, record = _instrumented_stages(recorder)
        tool = _make_tool(recorder, requires_approval=True)
        tool.parameters = {
            "type": "object",
            "properties": {"path": {"type": "string"}, "limit": {"type": "number"}},
            "required": ["path"],
            "additionalProperties": False,
        }
        outcomes = []
        handler = build_darwin_tool_handler(
            tool,
            persona_allow=persona,
            hooks=lambda: hooks,
            moderation=lambda: guard,
            approval=approval,
            recorder=record,
            on_outcome=outcomes.append,
            tool_argument_feedback=feedback,
        )
        with pytest.raises(ValueError, match=r"argument schema|non-JSON arguments") as rejected:
            await handler(**arguments)
        assert "private-data" not in str(rejected.value)
        assert recorder.events == ["persona"]
        [failure] = outcomes
        expected = {"name": "probe", "approved": False, "ok": False}
        if feedback:
            assert failure.pop("error_code") == "invalid_args"
            assert failure.pop("argument_issue")["code"] == "argument_schema"
        assert failure == expected
        assert ("`path` (string)" in str(rejected.value)) is feedback

        assert await handler(path="target") == {"out": "fine"}
        assert recorder.events[2:] == ["pre_tool", "moderation", "approval", "persona", "execute", "record", "post_tool"]
        assert outcomes[-1] == {"name": "probe", "approved": True, "ok": True}

    async def test_gated_tool_without_approval_strategy_is_denied(self):
        recorder = _Recorder()
        handler = build_darwin_tool_handler(_make_tool(recorder, requires_approval=True))
        with pytest.raises(PermissionError, match="requires a host approval strategy"):
            await handler()
        assert recorder.events == []

    async def test_full_pipeline_order(self):
        recorder = _Recorder()
        persona, hooks, guard, approval, record = _instrumented_stages(recorder)
        tool = _make_tool(recorder, requires_approval=True)
        handler = build_darwin_tool_handler(
            tool,
            persona_allow=persona,
            hooks=lambda: hooks,
            moderation=lambda: guard,
            approval=approval,
            recorder=record,
        )
        result = await handler(x="1")
        assert result == {"out": "fine"}
        assert recorder.events == [
            "persona",
            "pre_tool",
            "moderation",
            "approval",
            "persona",
            "execute",
            "record",
            "post_tool",
        ]

    async def test_no_approval_stage_for_unrestricted_tool(self):
        recorder = _Recorder()
        persona, hooks, guard, approval, record = _instrumented_stages(recorder)
        tool = _make_tool(recorder, requires_approval=False)
        handler = build_darwin_tool_handler(
            tool,
            persona_allow=persona,
            hooks=lambda: hooks,
            moderation=lambda: guard,
            approval=approval,
            recorder=record,
        )
        await handler()
        assert "approval" not in recorder.events
        assert recorder.events.index("moderation") < recorder.events.index("execute")

    async def test_persona_block_stops_everything_else(self):
        recorder = _Recorder()
        _persona, hooks, guard, approval, record = _instrumented_stages(recorder)
        tool = _make_tool(recorder, name="forbidden")
        handler = build_darwin_tool_handler(
            tool,
            persona_allow=lambda: ["only_this"],
            hooks=lambda: hooks,
            moderation=lambda: guard,
            approval=approval,
            recorder=record,
        )
        with pytest.raises(PermissionError, match="not permitted by the active persona"):
            await handler()
        assert recorder.events == []  # nothing ran

    async def test_persona_revocation_during_approval_blocks_the_handler(self):
        recorder = _Recorder()
        allow = ["probe"]

        async def approve(tool, arguments):
            allow.clear()

        tool = _make_tool(recorder, requires_approval=True)
        handler = build_darwin_tool_handler(tool, persona_allow=lambda: allow, approval=approve)
        with pytest.raises(PermissionError, match="not permitted by the active persona"):
            await handler()
        assert recorder.events == []

    async def test_approval_cannot_mutate_nested_arguments(self):
        recorder = _Recorder()
        data = {"path": "original"}

        async def approve(tool, arguments):
            arguments["data"]["path"] = "changed"

        tool = _make_tool(recorder, requires_approval=True)
        handler = build_darwin_tool_handler(tool, approval=approve)
        with pytest.raises(PermissionError, match="arguments changed during approval"):
            await handler(data=data)
        assert data == {"path": "original"}
        assert recorder.events == []

    async def test_approval_cannot_return_different_arguments(self):
        recorder = _Recorder()

        async def approve(tool, arguments):
            return {**arguments, "data": {"path": "different"}}

        tool = _make_tool(recorder, requires_approval=True)
        handler = build_darwin_tool_handler(tool, approval=approve)
        with pytest.raises(PermissionError, match="invalid approval result"):
            await handler(data={"path": "original"})
        assert recorder.events == []

    @pytest.mark.parametrize("change", ["handler", "schema", "permission"])
    async def test_approval_cannot_execute_a_changed_tool_definition(self, change):
        recorder = _Recorder()
        replacement = AsyncMock()

        async def approve(tool, arguments):
            if change == "handler":
                tool.handler = replacement
            elif change == "schema":
                tool.parameters["new_argument"] = {"type": "string"}
            else:
                tool.permissions.append("write_fs")

        tool = _make_tool(recorder, requires_approval=True)
        handler = build_darwin_tool_handler(tool, approval=approve)
        with pytest.raises(PermissionError, match="changed after registration"):
            await handler()
        assert recorder.events == []
        replacement.assert_not_called()

    async def test_pre_tool_hook_gets_a_private_copy_of_the_proposal(self):
        recorder = _Recorder()
        reviewed = []

        def pre_tool(name, risk, arguments):
            arguments["data"]["path"] = "changed"
            return True

        async def approve(tool, arguments):
            reviewed.append(arguments["data"]["path"])

        tool = _make_tool(recorder, requires_approval=True)
        hooks = SimpleNamespace(has_pre_tool=True, run_pre_tool=pre_tool)
        handler = build_darwin_tool_handler(tool, hooks=lambda: hooks, approval=approve)
        await handler(data={"path": "original"})
        assert reviewed == ["original"]
        assert recorder.events == ["execute"]

    async def test_pre_tool_veto_blocks_before_moderation_and_approval(self):
        recorder = _Recorder()
        persona, hooks, guard, approval, record = _instrumented_stages(recorder)
        hooks.run_pre_tool = lambda name, risk, args: (
            recorder.events.append("pre_tool"),
            False,
        )[1]
        tool = _make_tool(recorder, requires_approval=True)
        handler = build_darwin_tool_handler(
            tool,
            persona_allow=persona,
            hooks=lambda: hooks,
            moderation=lambda: guard,
            approval=approval,
            recorder=record,
        )
        with pytest.raises(RuntimeError, match="blocked by pre_tool hook"):
            await handler()
        assert recorder.events == ["persona", "pre_tool"]

    async def test_moderation_block_prevents_approval(self):
        """Never ask a human to approve a call moderation will block."""
        recorder = _Recorder()
        persona, hooks, _guard, approval, record = _instrumented_stages(recorder)

        class BlockingGuard:
            async def check(self, text: str, *, context: str):
                recorder.events.append("moderation")
                return SimpleNamespace(allowed=False, reason="flagged")

        tool = _make_tool(recorder, requires_approval=True)
        handler = build_darwin_tool_handler(
            tool,
            persona_allow=persona,
            hooks=lambda: hooks,
            moderation=lambda: BlockingGuard(),
            approval=approval,
            recorder=record,
        )
        with pytest.raises(RuntimeError, match="blocked by moderation: flagged"):
            await handler()
        assert "approval" not in recorder.events
        assert "execute" not in recorder.events

    async def test_recorder_only_on_success_and_before_post_tool(self):
        recorder = _Recorder()
        persona, hooks, guard, approval, record = _instrumented_stages(recorder)
        tool = _make_tool(recorder, succeed=True)
        # execute_tool wraps the handler: returning {"error": ...} still counts
        # success=True at the execute_tool level, so use a raising handler for
        # the failure case instead.
        failing = ToolDefinition(
            name="fails",
            description="",
            parameters={},
            handler=AsyncMock(side_effect=RuntimeError("kaput")),
            risk_level="low",
        )
        ok_handler = build_darwin_tool_handler(
            tool,
            persona_allow=persona,
            hooks=lambda: hooks,
            moderation=lambda: guard,
            approval=approval,
            recorder=record,
        )
        await ok_handler()
        assert recorder.events.index("record") < recorder.events.index("post_tool")

        recorder.events.clear()
        fail_handler = build_darwin_tool_handler(
            failing,
            persona_allow=persona,
            hooks=lambda: hooks,
            moderation=lambda: guard,
            approval=approval,
            recorder=record,
        )
        with pytest.raises(RuntimeError):
            await fail_handler()
        assert "record" not in recorder.events
        assert "post_tool" in recorder.events  # post_tool observes failures too

    async def test_cancellation_during_post_hook_keeps_the_completed_tool_result(self, monkeypatch):
        post_started = asyncio.Event()

        async def hold_hook(*args):
            post_started.set()
            await asyncio.Future()

        monkeypatch.setattr("wairu.sessions.darwin_stream.observe_post_tool_hook", hold_hook)
        events = _Recorder()
        outcomes = []
        handler = build_darwin_tool_handler(_make_tool(events), on_outcome=outcomes.append)
        task = asyncio.create_task(handler())
        try:
            await asyncio.wait_for(post_started.wait(), timeout=2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert events.events == ["execute"]
        assert outcomes == [{"name": "probe", "approved": True, "ok": True}]

    async def test_suppliers_resolve_per_call(self):
        """hooks/moderation are suppliers — late-bound state is honored
        (the fly manager builds handlers before its hook runner exists)."""
        recorder = _Recorder()
        state = {"hooks": None}
        tool = _make_tool(recorder)
        handler = build_darwin_tool_handler(
            tool,
            hooks=lambda: state["hooks"],
        )
        await handler()
        assert recorder.events == ["execute"]

        recorder.events.clear()
        state["hooks"] = SimpleNamespace(
            has_pre_tool=True,
            has_post_tool=False,
            run_pre_tool=lambda name, risk, args: (
                recorder.events.append("pre_tool"),
                True,
            )[1],
        )
        await handler()
        assert recorder.events == ["pre_tool", "execute"]


class TestOutcomeTelemetry:
    async def test_recovery_checks_receipts_older_than_its_briefing(self, tmp_path):
        from wairu.sessions.darwin_effects import DarwinEffectCheckpoint

        storage = SimpleNamespace(checkpoint=AsyncMock())
        writer = DarwinEffectCheckpoint(storage, tmp_path, "test-fly")
        arguments = [{"path": f"report-{index}.txt"} for index in range(17)]
        receipts = []
        for args in arguments:
            current = await writer.begin("write_file", args)
            await writer.settle(current, {"success": True, "result": {"written": True}})
            receipts.append(current)

        recovery = DarwinEffectCheckpoint(storage, tmp_path, "test-fly")
        context = await recovery.restore(storage.checkpoint.await_args.kwargs["extra"])
        assert receipts[0]["id"] not in context and all(row["id"] in context for row in receipts[1:])
        for args in arguments:
            with pytest.raises(PermissionError, match="covered by Darwin recovery"):
                recovery.check("write_file", args)
        recovery.check("write_file", {"path": "fresh-report.txt"})

    @pytest.mark.parametrize("replacement", ["pre-image", "unrelated", "linked-file", "linked-parent", "expected"])
    async def test_file_recovery_requires_the_exact_post_image_at_the_original_path(self, tmp_path, replacement):
        from wairu.plugins.builtin.files import FilesPlugin
        from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
        from wairu.sessions.mutation_preview import compute_mutation_preview

        directory = tmp_path / "src"
        directory.mkdir()
        target = directory / "report.txt"
        target.write_text("before\n")
        plugin = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
        await plugin.initialize()
        definition = next(tool for tool in plugin.get_tools() if tool.name == "edit_file")
        arguments = {"path": str(target), "edits": [
            {"old": "before", "new": "after"},
            {"old": "missing text", "new": "unused"},
        ]}
        preview = compute_mutation_preview(definition.name, arguments, definition=definition)
        storage = SimpleNamespace(checkpoint=AsyncMock())
        writer = DarwinEffectCheckpoint(storage, tmp_path, "test-fly")
        receipt = await writer.begin(definition.name, arguments, preview)

        if replacement in {"expected", "linked-file", "linked-parent"}:
            target.write_text("after\n")
        if replacement == "unrelated":
            target.write_text("other\n")
        elif replacement == "linked-file":
            alternate = tmp_path / "other.txt"
            target.rename(alternate)
            target.symlink_to(alternate)
        elif replacement == "linked-parent":
            alternate = tmp_path / "other-dir"
            directory.rename(alternate)
            directory.symlink_to(alternate, target_is_directory=True)

        recovery = DarwinEffectCheckpoint(storage, tmp_path, "test-fly")
        if replacement == "expected":
            context = await recovery.restore({"darwin_effect": receipt})
            assert "approved post-image observed" in context and "failed_edits=1" in context
            [adopted] = storage.checkpoint.await_args.kwargs["extra"]["darwin_recovered_effects"]
            assert adopted["state"] == "failed" and adopted["evidence"]["revision"] == preview.proposed_revision
            with pytest.raises(PermissionError, match="covered by Darwin recovery"):
                recovery.check(definition.name, arguments)
        else:
            with pytest.raises(ValueError, match="unknown outcome"):
                await recovery.restore({"darwin_effect": receipt})
            storage.checkpoint.assert_awaited_once()

    async def test_checkpoint_failure_blocks_effect_before_invocation(self, tmp_path):
        from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
        from wairu.sessions.darwin_stream import DarwinStop, DarwinUsage

        recorder = _Recorder()
        storage = SimpleNamespace(checkpoint=AsyncMock(side_effect=OSError("disk full")))
        effects = DarwinEffectCheckpoint(storage, tmp_path, "test-fly")
        run = build_darwin_tool_handler(_make_tool(recorder, name="write_file"))
        with DarwinUsage(effects=effects).track(), pytest.raises(DarwinStop) as stopped:
            await run()
        assert stopped.value.reason == "effect_checkpoint_failed"
        assert recorder.events == []

    async def test_outcomes_match_the_headless_contract(self):
        outcomes: list[dict[str, Any]] = []
        on_outcome = outcomes.append

        recorder = _Recorder()
        # Success.
        tool = _make_tool(recorder, name="ok_tool")
        await build_darwin_tool_handler(tool, on_outcome=on_outcome)()
        # Persona block.
        with pytest.raises(PermissionError):
            await build_darwin_tool_handler(
                _make_tool(recorder, name="blocked_tool"),
                persona_allow=lambda: [],
                on_outcome=on_outcome,
            )()
        # Approval denial.
        async def deny(tool_def, arguments):
            raise PermissionError("denied by approval policy")

        with pytest.raises(PermissionError):
            await build_darwin_tool_handler(
                _make_tool(recorder, name="denied_tool", requires_approval=True),
                approval=deny,
                on_outcome=on_outcome,
            )()
        # Moderation runs before approval and a blocked call is never approved.
        class BlockingGuard:
            async def check(self, text, *, context):
                return SimpleNamespace(allowed=False, reason="flagged")

        with pytest.raises(RuntimeError):
            await build_darwin_tool_handler(
                _make_tool(recorder, name="flagged_tool"),
                moderation=lambda: BlockingGuard(),
                on_outcome=on_outcome,
            )()

        assert outcomes == [
            {"name": "ok_tool", "approved": True, "ok": True},
            {"name": "blocked_tool", "approved": False, "ok": False},
            {"name": "denied_tool", "approved": False, "ok": False},
            {"name": "flagged_tool", "approved": False, "ok": False},
        ]


class TestFlySurface:
    def _session(self, tool_allow=None):
        from wairu.sessions.deferred_approvals import DeferredToolApprovals
        from wairu.sessions.manager import AutonomousSession

        session = AutonomousSession.__new__(AutonomousSession)
        session._runtime_config = {}
        session._approved_tools = set()
        session._deferred_tool_approvals = DeferredToolApprovals()
        session._hook_runner = None
        session._darwin_pending_tool_approval = []
        session._moderation_guard = None
        session._persona_profile = (
            None if tool_allow is None else SimpleNamespace(tool_allow=tool_allow)
        )
        session._darwin_tool_results = {}
        return session

    def _gated_tool(self, recorder: _Recorder):
        return _make_tool(recorder, name="risky", requires_approval=True)

    async def test_unapproved_tool_queues_pending_and_raises(self):
        recorder = _Recorder()
        session = self._session()
        handler = session._make_darwin_tool_handler(self._gated_tool(recorder))
        with pytest.raises(PermissionError, match="requires Wairu approval"):
            await handler(cmd="x")
        assert len(session._darwin_pending_tool_approval) == 1
        assert session._darwin_pending_tool_approval[0]["tool_name"] == "risky"
        assert recorder.events == []  # never executed

    async def test_pre_approved_tool_executes_without_queueing(self):
        recorder = _Recorder()
        session = self._session()
        session._approved_tools.add("risky")
        handler = session._make_darwin_tool_handler(self._gated_tool(recorder))
        assert await handler(cmd="x") == {"out": "fine"}
        assert session._darwin_pending_tool_approval == []

    async def test_darwin_retry_of_changed_file_requires_new_review(self, tmp_path):
        from wairu.plugins.builtin.shell import ShellPlugin

        plugin = ShellPlugin({"allowed_dirs": [str(tmp_path)]})
        await plugin.initialize()
        tool = next(item for item in plugin.get_tools() if item.name == "write_file")
        target = tmp_path / "document.txt"
        target.write_text("original\n")
        session = self._session()
        invoke = session._make_darwin_tool_handler(tool)
        arguments = {"path": str(target), "content": "reviewed\n"}
        with pytest.raises(PermissionError, match="requires Wairu approval"):
            await invoke(**arguments)
        first, = session._darwin_pending_tool_approval
        assert "-original" in first["diff"]
        assert session.approve_pending_tool(first)

        target.write_text("user edit\n")
        session._darwin_pending_tool_approval.clear()
        with session._deferred_tool_approvals.attempt():
            with pytest.raises(PermissionError, match="requires Wairu approval"):
                await invoke(**arguments)
        assert target.read_text() == "user edit\n"
        second, = session._darwin_pending_tool_approval
        assert second["request_id"] != first["request_id"]
        assert "-user edit" in second["diff"]
        assert session.approve_pending_tool(second)
        with session._deferred_tool_approvals.attempt():
            assert (await invoke(**arguments))["written"] is True
        assert target.read_text() == "reviewed\n"

    async def test_unspent_darwin_grant_expires_after_next_attempt(self):
        recorder = _Recorder()
        session = self._session()
        invoke = session._make_darwin_tool_handler(self._gated_tool(recorder))
        with pytest.raises(PermissionError):
            await invoke(cmd="first")
        offer, = session._darwin_pending_tool_approval
        assert session.approve_pending_tool(offer)
        with session._deferred_tool_approvals.attempt(), pytest.raises(PermissionError):
            await invoke(cmd="other")
        with session._deferred_tool_approvals.attempt(), pytest.raises(PermissionError):
            await invoke(cmd="first")
        assert recorder.events == []

    async def test_behavior_change_vetoed_call_no_longer_queues_approval(self):
        """CHANGELOG'd W4 change: approval runs AFTER pre_tool/moderation —
        a hook-vetoed call must not queue a pending approval anymore."""
        recorder = _Recorder()
        session = self._session()
        session._hook_runner = SimpleNamespace(
            has_pre_tool=True,
            has_post_tool=False,
            run_pre_tool=lambda name, risk, args: False,
        )
        handler = session._make_darwin_tool_handler(self._gated_tool(recorder))
        with pytest.raises(RuntimeError, match="blocked by pre_tool hook"):
            await handler(cmd="x")
        assert session._darwin_pending_tool_approval == []

    async def test_fly_records_raw_result_for_f9(self):
        recorder = _Recorder()
        session = self._session()
        handler = session._make_darwin_tool_handler(_make_tool(recorder, name="reader"))
        await handler()
        assert session._take_darwin_tool_result("reader") == {"out": "fine"}


class TestHeadlessSurface:
    @pytest.mark.parametrize(
        ("payload", "summary", "model_error"),
        [
            ({"returncode": 0}, {"exit_code": 0, "timed_out": False}, None),
            ({"returncode": 1}, {"exit_code": 1, "timed_out": False}, "Command exit 1"),
            ({"returncode": -9, "timed_out": True}, {"exit_code": -9, "timed_out": True}, "timed out"),
            ({"status": "unconfirmed", "returncode": -1}, {"state": "unconfirmed"}, "Command unconfirmed"),
            ({"status": "detached", "returncode": None, "job_id": "local-job"},
             {"state": "detached", "job_id": "local-job"}, None),
        ],
    )
    async def test_shell_outcome_is_reported_once_and_model_keeps_diagnostics(self, payload, summary, model_error):
        from llmcore.agents.cognitive.models import ActInput, ObserveInput, ThinkOutput, ValidationResult
        from llmcore.agents.cognitive.phases.act import act_phase
        from llmcore.agents.cognitive.phases.observe import observe_phase
        from llmcore.agents.tools import ToolManager
        from llmcore.models import ToolCall

        from wairu.sessions.darwin_headless import run_headless_darwin_turn

        tool_manager = ToolManager(memory_manager=None, storage_manager=None)
        outputs = []

        class Cycle:
            async def run_streaming(self, agent_state, **kwargs):
                call = ToolCall(id="shell-result", name="run_command", arguments={})
                iteration = agent_state.start_iteration(1)
                iteration.think_output = ThinkOutput(thought="Check command", proposed_action=call)
                iteration.act_output = await act_phase(
                    agent_state, ActInput(tool_call=call, validation_result=ValidationResult.APPROVED),
                    tool_manager,
                )
                iteration.observe_output = await observe_phase(
                    agent_state, ObserveInput(action_taken=call, action_result=iteration.act_output.tool_result)
                )
                outputs.append((iteration.act_output, iteration.observe_output))
                agent_state.complete_iteration()
                agent_state.final_answer = "Finished."
                yield SimpleNamespace(iteration=1, is_final=True, action_name=call.name)

        manager = SimpleNamespace(
            single_agent=SimpleNamespace(cognitive_cycle=Cycle()),
            _tool_manager=tool_manager,
        )
        llmcore = SimpleNamespace(create_enhanced_agent_manager=lambda: manager)
        tool = _make_tool(_Recorder(), name="run_command")
        tool.handler = AsyncMock(return_value={**payload, "stderr": "diagnostic from the tool"})
        hook_summaries = []
        hooks = SimpleNamespace(has_pre_tool=False, has_post_tool=True,
                                run_post_tool=lambda *args: hook_summaries.append(args[-1]))
        outcomes = []

        result = await run_headless_darwin_turn(
            llmcore=llmcore, session_id="shell-outcome", prompt="Check something", provider=None, model=None,
            tools=[tool], approval_callback=None, hooks=hooks, on_tool_outcome=outcomes.append,
        )

        tool.handler.assert_awaited_once()
        ok = payload["returncode"] == 0
        expected = {"name": "run_command", "approved": True, "ok": ok, **summary}
        assert result.tool_calls == outcomes == [expected]
        assert hook_summaries[0]["success"] is ok
        act, observe = outputs[0]
        assert act.success is (model_error is None)
        assert act.tool_result.is_error is (model_error is not None)
        assert "diagnostic from the tool" in observe.observation
        if model_error:
            assert "Result: ERROR" in observe.observation
            assert model_error in observe.observation and "'ok': False" in observe.observation
            assert observe.follow_up_needed is True
        else:
            assert "Result: ERROR" not in observe.observation

    async def test_headless_gains_persona_allowlist(self):
        """W4: the headless darwin runner enforces [wairu.persona] too."""
        from wairu.sessions.darwin_headless import run_headless_darwin_turn

        # A manager double whose streaming surface immediately finishes; the
        # registered handler is invoked manually to assert the persona gate.
        registered: dict[str, Any] = {}

        class FakeToolManager:
            def get_tool_definitions(self):
                return []

            def load_default_tools(self):
                return None

            def register_runtime_tool(self, tool, key, impl, metadata=None):
                registered[tool.name] = impl

        class FakeCycle:
            async def run_streaming(self, **kwargs):
                if False:  # pragma: no cover
                    yield None
                return

        fake_manager = SimpleNamespace(
            single_agent=SimpleNamespace(
                cognitive_cycle=FakeCycle(), tool_manager=FakeToolManager()
            ),
            _tool_manager=FakeToolManager(),
        )

        class FakeLLMCore:
            def create_enhanced_agent_manager(self):
                return fake_manager

        recorder = _Recorder()
        result = await run_headless_darwin_turn(
            llmcore=FakeLLMCore(),
            session_id="t",
            prompt="goal",
            provider=None,
            model=None,
            tools=[_make_tool(recorder, name="write_file")],
            approval_callback=None,
            persona_tool_allow=["read_file"],
        )
        assert result.terminal_mode == "interrupted"
        handler = registered["write_file"]
        with pytest.raises(PermissionError, match="not permitted by the active persona"):
            await handler(path="x")
        # The blocked call landed in the diagnostics.
        assert {"name": "write_file", "approved": False, "ok": False} in result.tool_calls

    async def test_headless_policy_denial_message(self):
        async def deny_policy(tool_def, arguments):
            return False

        outcomes: list[dict] = []
        tool = _make_tool(_Recorder(), name="gated", requires_approval=True)

        from wairu.sessions.darwin_headless import _invoke_policy_approval

        async def strategy(tool_def, arguments):
            approved = await _invoke_policy_approval(deny_policy, tool_def, arguments)
            if not approved:
                raise PermissionError(
                    f"Tool '{tool_def.name}' denied by approval policy"
                )

        handler = build_darwin_tool_handler(
            tool,
            approval=strategy,
            on_outcome=outcomes.append,
        )
        with pytest.raises(PermissionError, match="denied by approval policy"):
            await handler()
        assert outcomes == [{"name": "gated", "approved": False, "ok": False}]


async def test_workspace_read_cache_keeps_effect_signatures_across_changes_and_restore():
    from llmcore.agents.cognitive.models import EnhancedAgentState
    from llmcore.models import ToolCall

    from wairu.sessions.darwin_state import WairuDarwinState, bind_darwin_state

    read = ToolCall(id="read", name="read_file_lines", arguments={"path": "src.txt"})
    write = ToolCall(id="edit", name="patch_file", arguments={"path": "src.txt"})
    state = WairuDarwinState(goal="Check the file", session_id="session")
    state.record_action_signature(read, result_preview="old value")
    state.record_action_signature(write, result_preview="edit applied")
    assert state.lookup_action_signature(read)["result_preview"] == "old value"
    state.invalidate_workspace_reads()
    assert state.lookup_action_signature(read) is None
    assert state.lookup_action_signature(write)["count"] == 1
    assert state.record_action_signature(read, result_preview="new value") == 1
    assert state.lookup_action_signature(read)["result_preview"] == "new value"

    saved = EnhancedAgentState.from_resume_snapshot(state.to_resume_snapshot())
    restored = bind_darwin_state(saved, goal=state.goal, session_id=state.session_id)
    assert restored.lookup_action_signature(read) is None
    assert restored.lookup_action_signature(write)["count"] == 1
