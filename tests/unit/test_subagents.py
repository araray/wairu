# tests/unit/test_subagents.py
"""
Unit tests for F10 subagents & fan-out (wairu.subagents + SubagentsPlugin).

Hermetic: a hand-rolled ``MockLLMCore`` state machine drives the real
:class:`~wairu.sessions.tool_dispatch.ToolDispatcher` through the
chat → tool-call → execute → feed-back loop with NO real LLM. Covers:

- a single ``task`` spawns a scoped worker that runs an allowed tool and
  reports a summary (ok=True);
- the worker CANNOT call a non-allowlisted tool (blocked as unknown);
- the worker cannot call the ``task`` tool itself (recursion blocked);
- the circuit breaker trips a looping worker;
- the plugin is disabled by default (advertises no tools);
- parent-tool intersection is enforced by ``scope_tool_entries``;
- the worker runs under an S-3 correlation child id (parent id + suffix);
- child usage is folded into the parent :class:`UsageTally`.
"""

from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace
from typing import Any

import pytest

from wairu.plugins.base import ToolDefinition
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.sessions.correlation import correlation_scope, current_correlation_id
from wairu.sessions.tool_dispatch import ToolDispatcher
from wairu.sessions.usage import UsageTally
from wairu.subagents import (
    RESTRICTED_TOOL_NAMES,
    ScopedToolSource,
    SubagentRunner,
    _MemberCutoff,
    run_subagents_parallel,
    scope_tool_entries,
)


async def test_explicit_review_readers_respect_persona_and_workspace(tmp_path, monkeypatch):
    from wairu.plugins.builtin.files import FilesPlugin

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    (workspace / "evidence.txt").write_text("workspace evidence\n")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside the grant\n")
    files = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await files.initialize()
    tools = files.get_tools()
    parent = ToolDispatcher(MockLLMCore(), "review", tools=tools, tool_scope=["agent_swarm"],
                            tool_allow=["agent_swarm", "read_file_lines"])
    plugin = SubagentsPlugin({"allow_tools": ["read_file_lines", "grep"]})
    await plugin.initialize()
    plugin.configure_parent(dispatcher=parent)

    [(reader, _)], policy = plugin.review_scope(granted_readers=("read_file_lines",))
    assert policy["readers"] == {"read_file_lines": [str(workspace)]}
    assert parent.tool_allowlist == {"agent_swarm"}
    assert (await reader.handler(path="evidence.txt", limit=1))["lines"] == ["1|workspace evidence"]
    assert "error" in await reader.handler(path=str(outside), limit=1)

    parent.set_tool_allowlist(["agent_swarm"])
    with pytest.raises(ValueError, match="unavailable.*read_file_lines"):
        plugin.review_scope(granted_readers=("read_file_lines",))


async def test_member_deadline_allows_bounded_settlement_of_a_received_reply():
    scheduled = []
    cutoff = _MemberCutoff(SimpleNamespace(when=lambda: 10.0, reschedule=scheduled.append), 4.0)
    now = 8.0
    cutoff._loop = SimpleNamespace(time=lambda: now)

    cutoff.received()
    assert scheduled == [14.0]
    cutoff.admit()
    assert scheduled == [14.0, 10.0]
    now = 10.0
    cutoff.received()
    assert scheduled == [14.0, 10.0]
    with pytest.raises(asyncio.CancelledError, match="wairu-member-deadline"):
        cutoff.admit()


async def test_member_cutoff_allows_admitted_local_close_and_fences_the_next_turn():
    scheduled = [10.0]
    cutoff = _MemberCutoff(SimpleNamespace(when=lambda: scheduled[-1], reschedule=scheduled.append), 4.0)
    now = 8.0
    cutoff._loop = SimpleNamespace(time=lambda: now)

    cutoff.received()
    now = 12.0
    cutoff.begin_local_close()
    assert scheduled == [10.0, 14.0, None]
    now = 16.0
    with pytest.raises(asyncio.CancelledError, match="wairu-member-deadline"):
        cutoff.admit()
    assert scheduled[-1] is None

    scheduled.append(14.0)
    with pytest.raises(asyncio.CancelledError, match="wairu-member-deadline"):
        cutoff.begin_local_close()
    assert scheduled[-1] == 14.0


async def test_member_local_close_does_not_disarm_the_batch_deadline():
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            async with asyncio.timeout(1.0) as member_limit:
                _MemberCutoff(member_limit, 0.25).begin_local_close()
                assert member_limit.when() is None
                await asyncio.Event().wait()


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _Usage:
    """Minimal duck-typed usage details for the introspection cache path."""

    def __init__(self, prompt: int, completion: int) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.provider = "mock"
        self.model = "mock"


class MockLLMCore:
    """A hermetic LLMCore double that drives the dispatcher's tool loop.

    State is keyed by ``session_id`` so concurrent children stay independent.
    A "tool-carrying" chat (``tools`` truthy) emits ONE tool call for
    ``tool_to_call`` the first time per session; every other chat returns
    ``final_text`` with no tool calls. ``loop_forever`` makes a worker that
    never calls a tool and never completes (to trip the circuit breaker).
    """

    def __init__(
        self,
        *,
        tool_to_call: str | None = None,
        final_text: str = "All done. GOAL_COMPLETE",
        loop_forever: bool = False,
        usage: _Usage | None = None,
    ) -> None:
        self.tool_to_call = tool_to_call
        self.final_text = final_text
        self.loop_forever = loop_forever
        self.usage = usage
        self._raw: dict[str, dict[str, Any]] = {}
        self._called_tool: set[str] = set()
        self.chat_count = 0

    async def chat(self, **kwargs: Any) -> str:
        sid = str(kwargs.get("session_id"))
        tools = kwargs.get("tools")
        self.chat_count += 1

        if self.loop_forever:
            self._raw[sid] = {"message": {"role": "assistant", "content": "working"}}
            return "still working, not finished"

        if tools and self.tool_to_call and sid not in self._called_tool:
            self._called_tool.add(sid)
            self._raw[sid] = {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {"name": self.tool_to_call, "arguments": "{}"},
                        }
                    ],
                }
            }
            return ""

        self._raw[sid] = {"message": {"role": "assistant", "content": self.final_text}}
        return self.final_text

    def get_last_raw_response(self, session_id: str) -> dict[str, Any] | None:
        return self._raw.get(str(session_id))

    def get_last_interaction_context_info(self, session_id: str) -> Any:
        return self.usage


def _mk_tool(
    name: str,
    *,
    risk_level: str = "low",
    requires_approval: bool = False,
    handler: Any = None,
) -> ToolDefinition:
    async def _default_handler(**_kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "tool": name}

    return ToolDefinition(
        name=name,
        description=f"{name} tool",
        parameters={},
        handler=handler or _default_handler,
        requires_approval=requires_approval,
        risk_level=risk_level,
    )


def _entries(*tools: ToolDefinition) -> list[tuple[ToolDefinition, None]]:
    return [(t, None) for t in tools]


# ---------------------------------------------------------------------------
# scope_tool_entries — the security boundary
# ---------------------------------------------------------------------------


class TestScopeToolEntries:
    def test_default_keeps_only_low_risk_non_approval(self):
        read = _mk_tool("read_file", risk_level="low")
        grep = _mk_tool("grep_files", risk_level="low")
        run_cmd = _mk_tool("run_command", risk_level="high")
        write = _mk_tool("write_file", risk_level="low", requires_approval=True)
        scoped = scope_tool_entries(_entries(read, grep, run_cmd, write))
        names = {td.name for td, _ in scoped}
        assert names == {"read_file", "grep_files"}

    def test_restricted_delegation_tools_always_dropped(self):
        read = _mk_tool("read_file")
        delegation = ["task", "batch_task", "agent_swarm", "agent_council", "delegate_review"]
        tools = [_mk_tool(name, risk_level="low", requires_approval=False) for name in delegation]
        scoped = scope_tool_entries(
            _entries(read, *tools),
            requested=["read_file", *delegation],
        )
        names = {td.name for td, _ in scoped}
        assert names == {"read_file"}
        assert RESTRICTED_TOOL_NAMES == set(delegation)

    def test_requested_intersected_with_parent_tools(self):
        read = _mk_tool("read_file")
        grep = _mk_tool("grep_files")
        # Requesting a tool the parent lacks yields nothing extra.
        scoped = scope_tool_entries(
            _entries(read, grep),
            requested=["read_file", "tool_parent_lacks"],
        )
        names = {td.name for td, _ in scoped}
        assert names == {"read_file"}

    def test_persona_allowlist_further_restricts(self):
        read = _mk_tool("read_file")
        grep = _mk_tool("grep_files")
        scoped = scope_tool_entries(
            _entries(read, grep),
            persona_allow={"read_file"},
        )
        names = {td.name for td, _ in scoped}
        assert names == {"read_file"}

    def test_configured_default_allowlist(self):
        read = _mk_tool("read_file")
        grep = _mk_tool("grep_files")
        scoped = scope_tool_entries(
            _entries(read, grep),
            allow_default=["grep_files"],
        )
        names = {td.name for td, _ in scoped}
        assert names == {"grep_files"}


# ---------------------------------------------------------------------------
# SubagentRunner — driving a worker
# ---------------------------------------------------------------------------


class TestSubagentRunner:
    @pytest.mark.asyncio
    async def test_worker_runs_allowed_tool_and_summarizes(self):
        calls: list[dict[str, Any]] = []

        async def handler(**kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {"content": "file contents"}

        read = _mk_tool("read_file", handler=handler)
        mock = MockLLMCore(tool_to_call="read_file", final_text="Read it. GOAL_COMPLETE")
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=_entries(read),
            max_iterations=5,
        )
        result = await runner.run("read the file")
        assert result.ok is True
        assert result.iterations == 1
        assert result.tools_used == ["read_file"]
        assert "GOAL_COMPLETE" not in result.summary
        assert "Read it." in result.summary
        assert len(calls) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("partial", [
        "GOAL_COMPLETE is withheld. Two source facts are still missing.",
        "Two source facts are still missing. I withheld `GOAL_COMPLETE`",
        "<think>I consider GOAL_COMPLETE</think>Two source facts are still missing.",
    ])
    async def test_worker_continues_after_a_mention_of_the_completion_token(self, partial):
        class Reviewer(MockLLMCore):
            async def chat(self, **kwargs):
                self.final_text = partial if self.chat_count == 0 else "Verified the two remaining facts. GOAL_COMPLETE"
                return await super().chat(**kwargs)

        runner = SubagentRunner(
            Reviewer(), parent_session_id="parent", tool_entries=_entries(_mk_tool("read_file")), max_iterations=2,
        )
        result = await runner.run("Complete the source review")
        assert result.ok and result.iterations == 2
        assert result.summary == "Verified the two remaining facts."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("first_reply", "continues"), [
        ("NEEDS_ESCALATION is unnecessary. I can finish the remaining repair.", True),
        ("I withheld the wording NEEDS_ESCALATION", True),
        ("The repair is blocked. NEEDS_ESCALATION", False),
        ("The repair is blocked. NEEDS_ESCALATION: A fixture is missing.", False),
        ("The repair is blocked.\n\nNEEDS_ESCALATION: A fixture is missing.", False),
        ("The repair is blocked.\n\nNEEDS_ESCALATION", False),
        ("The draft still fails.\n\nNEEDS_ESCALATION: none — resolvable in a next iteration.", False),
        ("The draft still fails.\n\nNEEDS_ESCALATION: not applicable — the next iteration can finish the edit.", False),
    ])
    async def test_worker_only_escalates_on_a_final_directive(self, first_reply, continues):
        class RepairModel(MockLLMCore):
            async def chat(self, **kwargs):
                self.final_text = first_reply if self.chat_count == 0 else "Repaired. GOAL_COMPLETE"
                return await super().chat(**kwargs)

        runner = SubagentRunner(
            RepairModel(), parent_session_id="parent", tool_entries=_entries(_mk_tool("read_file")), max_iterations=2,
        )
        result = await runner.run("Repair the failing test")
        assert result.ok is continues
        assert result.iterations == (2 if continues else 1)
        assert result.error == (None if continues else "subagent requested escalation")

    @pytest.mark.asyncio
    async def test_worker_cannot_call_non_allowlisted_tool(self):
        write_called = {"n": 0}

        async def write_handler(**_kwargs: Any) -> dict[str, Any]:
            write_called["n"] += 1
            return {"ok": True}

        read = _mk_tool("read_file")
        write = _mk_tool("write_file", handler=write_handler)
        # Scope grants ONLY read_file; the worker (mock) tries to call write_file.
        scoped = scope_tool_entries(_entries(read, write), requested=["read_file"])
        assert {td.name for td, _ in scoped} == {"read_file"}

        mock = MockLLMCore(tool_to_call="write_file", final_text="Nope. GOAL_COMPLETE")
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=scoped,
            max_iterations=3,
        )
        result = await runner.run("try to write")
        # The non-allowlisted tool was never executed.
        assert write_called["n"] == 0
        assert "write_file" not in result.tools_used

    @pytest.mark.asyncio
    async def test_recursion_blocked_task_tool_not_in_scope(self):
        read = _mk_tool("read_file")
        task = _mk_tool("task", risk_level="high", requires_approval=True)
        scoped = scope_tool_entries(_entries(read, task))
        source = ScopedToolSource(scoped)
        advertised = {td.name for td in source.get_tool_definitions()}
        assert "task" not in advertised

        # Even if a worker hallucinates a task call, it resolves to unknown.
        mock = MockLLMCore(tool_to_call="task", final_text="cannot. GOAL_COMPLETE")
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=scoped,
            max_iterations=3,
        )
        result = await runner.run("spawn another agent")
        assert "task" not in result.tools_used

    @pytest.mark.asyncio
    async def test_circuit_breaker_trips_looping_worker(self):
        read = _mk_tool("read_file")
        mock = MockLLMCore(loop_forever=True)
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=_entries(read),
            max_iterations=3,
        )
        result = await runner.run("loop forever")
        assert result.ok is False
        assert result.iterations == 3
        assert result.error is not None
        assert "circuit breaker" in result.error.lower()

    @pytest.mark.asyncio
    async def test_no_tools_after_scoping_returns_error(self):
        mock = MockLLMCore(final_text="GOAL_COMPLETE")
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=[],
            max_iterations=3,
        )
        result = await runner.run("do something")
        assert result.ok is False
        assert result.error is not None
        assert "no tools" in result.error.lower()

    @pytest.mark.asyncio
    async def test_correlation_child_id_attributed(self):
        captured: list[str | None] = []

        async def handler(**_kwargs: Any) -> dict[str, Any]:
            captured.append(current_correlation_id())
            return {"ok": True}

        read = _mk_tool("read_file", handler=handler)
        mock = MockLLMCore(tool_to_call="read_file", final_text="done GOAL_COMPLETE")
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=_entries(read),
            max_iterations=3,
            child_index=2,
        )
        with correlation_scope("parent-cid") as parent_cid:
            result = await runner.run("attributed run")
            # Inside the parent scope, but the worker ran under its own child id.
            assert current_correlation_id() == parent_cid

        assert result.correlation_id == "parent-cid-sub2"
        # The tool executed under the child correlation id, not the parent's.
        assert captured and captured[0] == "parent-cid-sub2"
        assert captured[0] != "parent-cid"

    @pytest.mark.asyncio
    async def test_child_usage_folded_into_parent_tally(self):
        read = _mk_tool("read_file")
        parent_tally = UsageTally()
        mock = MockLLMCore(
            tool_to_call="read_file",
            final_text="done GOAL_COMPLETE",
            usage=_Usage(prompt=10, completion=4),
        )
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=_entries(read),
            max_iterations=3,
            parent_usage_tally=parent_tally,
        )
        result = await runner.run("use tokens")
        assert result.ok is True
        # Two chats (tool-carry + feedback), 10 prompt / 4 completion each.
        assert result.input_tokens == 20
        assert result.output_tokens == 8
        assert parent_tally.input_tokens == 20
        assert parent_tally.output_tokens == 8
        # The parent's current-turn slice is untouched by the merge.
        assert parent_tally.turn_input_tokens == 0


# ---------------------------------------------------------------------------
# run_subagents_parallel — fan-out
# ---------------------------------------------------------------------------


class _StubEscalationManager:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def escalate(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        return None


class TestRunnerAuxiliaryPaths:
    @pytest.mark.asyncio
    async def test_unrecoverable_failure_escalates(self):
        from llmcore.autonomous.escalation import EscalationLevel

        read = _mk_tool("read_file")
        esc = _StubEscalationManager()
        mock = MockLLMCore(loop_forever=True)
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=_entries(read),
            max_iterations=2,
            escalation_manager=esc,
        )
        result = await runner.run("loop")
        assert result.ok is False
        assert len(esc.calls) == 1
        assert esc.calls[0]["level"] == EscalationLevel.ADVISORY
        assert esc.calls[0]["wait_for_response"] is False

    @pytest.mark.asyncio
    async def test_completion_does_not_escalate(self):
        read = _mk_tool("read_file")
        esc = _StubEscalationManager()
        mock = MockLLMCore(tool_to_call="read_file", final_text="ok GOAL_COMPLETE")
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=_entries(read),
            max_iterations=3,
            escalation_manager=esc,
        )
        result = await runner.run("done fast")
        assert result.ok is True
        assert esc.calls == []

    @pytest.mark.asyncio
    async def test_on_activity_surfaces_child_progress(self):
        seen: list[tuple[int, str, str]] = []

        def sink(child_index: int, tool_name: str, args: dict, status: str) -> None:
            seen.append((child_index, tool_name, status))

        read = _mk_tool("read_file")
        mock = MockLLMCore(tool_to_call="read_file", final_text="ok GOAL_COMPLETE")
        runner = SubagentRunner(
            mock,
            parent_session_id="parent",
            tool_entries=_entries(read),
            max_iterations=3,
            child_index=7,
            on_activity=sink,
        )
        await runner.run("watch me")
        statuses = {s for _, _, s in seen}
        assert seen and all(idx == 7 for idx, _, _ in seen)
        assert "start" in statuses and "success" in statuses

    @pytest.mark.asyncio
    async def test_best_effort_create_session_is_called(self):
        created: list[str] = []

        class _SessionMock(MockLLMCore):
            async def create_session(self, session_id: str | None = None) -> Any:
                created.append(str(session_id))
                return object()

        read = _mk_tool("read_file")
        mock = _SessionMock(tool_to_call="read_file", final_text="ok GOAL_COMPLETE")
        runner = SubagentRunner(
            mock,
            parent_session_id="parent-abc",
            tool_entries=_entries(read),
            max_iterations=3,
        )
        await runner.run("isolate me")
        assert created and created[0].startswith("parent-abc-sub")


class TestFanOut:
    @pytest.mark.asyncio
    async def test_parallel_runs_all_children(self):
        read = _mk_tool("read_file")

        def _runner() -> SubagentRunner:
            mock = MockLLMCore(tool_to_call="read_file", final_text="ok GOAL_COMPLETE")
            return SubagentRunner(
                mock,
                parent_session_id="parent",
                tool_entries=_entries(read),
                max_iterations=3,
            )

        runners = [_runner(), _runner(), _runner()]
        results = await run_subagents_parallel(
            runners, ["a", "b", "c"], max_parallel=2
        )
        assert len(results) == 3
        assert all(r.ok for r in results)

    @pytest.mark.asyncio
    async def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            await run_subagents_parallel([], ["a"], max_parallel=1)

    @pytest.mark.asyncio
    async def test_stop_monitor_retries_journal_contention_without_cancelling_the_batch(self):
        started = asyncio.Event()
        polls = 0

        class Runner:
            async def run(self, description):
                started.set()
                await asyncio.Event().wait()

        async def requested_stops():
            nonlocal polls
            if not started.is_set():
                return set()
            polls += 1
            if polls == 1:
                error = sqlite3.OperationalError("database is locked")
                error.sqlite_errorcode = sqlite3.SQLITE_BUSY
                raise error
            return {1}

        results = await asyncio.wait_for(
            run_subagents_parallel([Runner()], ["work"], requested_stops=requested_stops), timeout=2,
        )
        assert polls == 2
        assert results[0].cancelled and results[0].error == "Stopped by operator"


# ---------------------------------------------------------------------------
# SubagentsPlugin — the task tool surface
# ---------------------------------------------------------------------------


class TestSubagentsPlugin:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("config", "expected"), [
        ({}, 8),
        ({"route_admission_batch_size": 4}, 4),
        ({"route_admission_batch_size": 1}, 1),
        ({"route_admission_batch_size": 4, "route_wait_batch_size": 1}, 1),
    ])
    async def test_route_wait_batch_size_defaults_to_admissions_and_accepts_an_override(self, config, expected):
        plugin = SubagentsPlugin(config)
        await plugin.initialize()
        assert plugin.route_wait_batch_size == expected

    @pytest.mark.asyncio
    async def test_configured_native_tool_round_limit_reaches_worker(self):
        plugin = SubagentsPlugin({"max_tool_rounds_per_iteration": 12})
        await plugin.initialize()
        assert plugin._runner_from_scope([], 2)._max_tool_rounds == 12

    @pytest.mark.asyncio
    async def test_disabled_by_default_advertises_nothing(self):
        plugin = SubagentsPlugin({})
        await plugin.initialize()
        assert plugin.get_tools() == []

    @pytest.mark.asyncio
    async def test_enabled_advertises_task_tools(self):
        plugin = SubagentsPlugin({"enabled": True})
        await plugin.initialize()
        names = {t.name for t in plugin.get_tools()}
        assert names == {"task", "batch_task"}
        task = next(t for t in plugin.get_tools() if t.name == "task")
        assert task.requires_approval is True
        assert task.risk_level == "high"

    @pytest.mark.asyncio
    async def test_task_unavailable_when_not_wired(self):
        plugin = SubagentsPlugin({"enabled": True})
        await plugin.initialize()
        task = next(t for t in plugin.get_tools() if t.name == "task")
        result = await task.handler(description="hi")
        assert result["ok"] is False
        assert "not wired" in result["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guarded", [True, False], ids=["guarded", "unconfirmed-route"])
    async def test_task_requires_parent_route_and_unguarded_authority(self, guarded):
        from wairu.sessions.tool_routes import ToolRoute, provider_tool_scope

        mock = MockLLMCore()
        parent = ToolDispatcher(mock, "parent-sess", tools=[_mk_tool("read_file")])
        plugin = SubagentsPlugin({"enabled": True})
        await plugin.initialize()
        plugin.set_llmcore(mock)
        plugin.configure_parent(dispatcher=parent, provider="startup", model="old")
        route = ToolRoute("selected", "new") if guarded else None

        with provider_tool_scope(route, guarded=guarded):
            result = await plugin.task(description="Inspect the workspace")

        assert result["ok"] is False and result["iterations"] == 0
        assert ("own admission" if guarded else "could not be confirmed") in result["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("configured", "expected"), [(185, 185.0), (0, None)])
    async def test_child_dispatcher_uses_the_profile_stream_deadline(self, monkeypatch, configured, expected):
        mock = MockLLMCore()
        mock.config = {"wairu": {"protocol": {"stream_idle_seconds": configured}}}
        deadlines = []

        def dispatcher(client, session, **options):
            deadlines.append(options["stream_idle_seconds"])
            return ToolDispatcher(client, session, **options)

        monkeypatch.setattr("wairu.subagents.ToolDispatcher", dispatcher)
        read = _mk_tool("read_file")
        parent = ToolDispatcher(mock, "parent-sess", tools=[read])
        plugin = SubagentsPlugin({"enabled": True})
        await plugin.initialize()
        plugin.set_llmcore(mock)
        plugin.configure_parent(dispatcher=parent)

        result = await plugin.task(description="Inspect the workspace")

        assert result["ok"] is True
        assert deadlines == [expected]

    @pytest.mark.asyncio
    async def test_task_spawns_scoped_worker_end_to_end(self):
        read = _mk_tool("read_file")
        task_td = _mk_tool("task", risk_level="high", requires_approval=True)
        mock = MockLLMCore(tool_to_call="read_file", final_text="Summary. GOAL_COMPLETE")
        parent = ToolDispatcher(mock, "parent-sess", tools=[read, task_td])

        plugin = SubagentsPlugin({"enabled": True, "max_iterations_per_child": 4})
        await plugin.initialize()
        plugin.set_llmcore(mock)
        plugin.configure_parent(dispatcher=parent)

        task_tool = next(t for t in plugin.get_tools() if t.name == "task")
        result = await task_tool.handler(description="read the file")
        assert result["ok"] is True
        assert result["tools_used"] == ["read_file"]
        assert "Summary." in result["summary"]

    @pytest.mark.asyncio
    async def test_task_recursion_blocked_via_plugin(self):
        read = _mk_tool("read_file")
        task_td = _mk_tool("task", risk_level="high", requires_approval=True)
        # The worker hallucinates a nested task call; scope drops it.
        mock = MockLLMCore(tool_to_call="task", final_text="cannot GOAL_COMPLETE")
        parent = ToolDispatcher(mock, "parent-sess", tools=[read, task_td])

        plugin = SubagentsPlugin({"enabled": True})
        await plugin.initialize()
        plugin.set_llmcore(mock)
        plugin.configure_parent(dispatcher=parent)

        task_tool = next(t for t in plugin.get_tools() if t.name == "task")
        result = await task_tool.handler(
            description="spawn a child", tools=["task", "read_file"]
        )
        assert "task" not in result["tools_used"]

    @pytest.mark.asyncio
    async def test_batch_task_fans_out(self):
        read = _mk_tool("read_file")
        mock = MockLLMCore(tool_to_call="read_file", final_text="ok GOAL_COMPLETE")
        parent = ToolDispatcher(mock, "parent-sess", tools=[read])

        plugin = SubagentsPlugin({"enabled": True, "max_parallel": 2})
        await plugin.initialize()
        plugin.set_llmcore(mock)
        plugin.configure_parent(dispatcher=parent)

        batch = next(t for t in plugin.get_tools() if t.name == "batch_task")
        result = await batch.handler(
            tasks=[
                {"description": "task one"},
                "task two",
            ]
        )
        assert result["count"] == 2
        assert all(r["ok"] for r in result["results"])

    @pytest.mark.asyncio
    async def test_batch_task_rejects_empty(self):
        plugin = SubagentsPlugin({"enabled": True})
        await plugin.initialize()
        plugin.set_llmcore(MockLLMCore())
        plugin.configure_parent(dispatcher=ToolDispatcher(MockLLMCore(), "p"))
        batch = next(t for t in plugin.get_tools() if t.name == "batch_task")
        result = await batch.handler(tasks=[])
        assert result["ok"] is False


@pytest.mark.parametrize(
    "response", ["matching", "wrong", "missing", "malformed", "wrong-instance"]
)
async def test_pinned_worker_verifies_each_completion_before_executing_its_tools(response):
    from unittest.mock import AsyncMock
    from types import SimpleNamespace

    from wairu.sessions.swarm_routes import MemberRoute

    class Pinned(MockLLMCore):
        async def chat_with_usage(self, **kwargs):
            assert kwargs["target"] == "private:lab/review:1#private"
            assert kwargs["model_name"] == "lab/review:1"
            text = await super().chat(**kwargs)
            if response == "malformed":
                return text
            provider = {
                "matching": "adapter",
                "wrong": "another",
                "missing": None,
                "wrong-instance": "adapter",
            }[response]
            return text, SimpleNamespace(
                provider=provider,
                model="lab/review:1",
                reported_model="build-17",
                configured_instance="other" if response == "wrong-instance" else "private",
            )

        async def chat(self, **kwargs):
            pytest.fail("Retried using an unpinned chat method")

    client = Pinned(tool_to_call="inspect")
    read = AsyncMock(return_value={"ok": True})
    runner = SubagentRunner(
        client,
        parent_session_id="parent",
        tool_entries=_entries(_mk_tool("inspect", handler=read)),
        member_route=MemberRoute("private/lab/review:1", "adapter", "private"),
    )
    result = await runner.run("Inspect workspace")
    if response == "matching":
        assert result.ok and client.chat_count == 2
        read.assert_awaited_once()
        assert result.last_service == {
            "provider": "adapter",
            "model": "lab/review:1",
            "reported_model": "build-17",
            "configured_instance": "private",
        }
    else:
        assert not result.ok and client.chat_count == 1 and not result.tools_used
        read.assert_not_awaited()
        assert result.error and ("pinned route" in result.error.lower() or "usage envelope" in result.error)
