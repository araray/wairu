# tests/unit/test_darwin_streaming.py
"""
Tests for the F4 streaming Darwin path.

Covers:
- ``wairu.sessions.darwin_stream`` helpers: update normalization (both
  llmcore attribute spellings), surface discovery, state preparation,
  the streaming drive, and plugin-tool bridging.
- ``AutonomousSession.run_darwin_streaming``: per-update accounting,
  goal-complete / pending-approval / error / HITL-stop mapping, config
  gates, and the bounded fallback when the surface is unavailable.
- fly's ``_use_darwin_streaming`` gate and ``_run_darwin_streaming_loop``:
  rendering + accounting + limit stops + escalation-then-continue.
- REPL COMPLEX-turn routing behind ``[wairu.darwin] repl_routing``.
"""

from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from wairu.sessions.darwin_stream import (
    cognitive_cycle_of,
    normalize_streaming_update,
    prepare_streaming_state,
    register_plugin_tools,
    stream_cognitive_updates,
    streaming_available,
)
from wairu.sessions.manager import AutonomousSession, SessionManager


@pytest.mark.parametrize("supported, anchor", [(True, {}), (False, {"parallel_tool_calls": False})])
def test_guarded_pool_uses_the_selected_models_native_width(supported, anchor):
    from wairu.sessions.darwin_parent_spending import DarwinParentSpending

    selected = MagicMock()
    selected.get_supported_parameters.return_value = {"parallel_tool_calls": {}} if supported else {}
    spending = DarwinParentSpending.__new__(DarwinParentSpending)
    spending._recording = SimpleNamespace(opening={"darwin_config": {"single_native_proposal": True}})
    spending._client = SimpleNamespace(get_provider=lambda instance: {"selected": selected}[instance])
    spending.route = lambda binding: ("adapter", "selected", "actual-model")
    selected.stream_receipt_options.return_value = {"stream_options": {"include_usage": True}}

    wire = {"tools": ["patch_file"], "stream": True, **anchor}
    resolved = spending.offer_wire(1, wire, {"temperature": 0.3}, phase="think")
    selected.get_supported_parameters.assert_called_once_with("actual-model")
    assert resolved == {
        "tools": ["patch_file"], "stream": True, "temperature": 0.3, "stream_options": {"include_usage": True},
        **({"parallel_tool_calls": False} if supported else {}),
    }
    assert wire == {"tools": ["patch_file"], "stream": True, **anchor}


@pytest.mark.asyncio
@pytest.mark.parametrize("conflicting_trailer", [False, True])
async def test_native_decision_verifies_fragments_and_drains_the_usage_trailer(conflicting_trailer):
    from wairu.sessions.darwin_native_timing import NativeDecisionTiming
    from wairu.sessions.darwin_stream import DarwinStop, _collect_native_decision

    def frame(delta, finish_reason=None):
        return {"id": "reply", "model": "fixture", "choices": [{"delta": delta, "finish_reason": finish_reason}]}

    usage = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25, "cost": 0.02}
    trailer = {"id": "other" if conflicting_trailer else "reply", "model": "fixture", "choices": [], "usage": usage}
    consumed = []

    async def stream():
        yield frame({"content": "  ", "reasoning_content": "private reasoning"})
        yield frame({"tool_calls": [{
            "index": 0, "id": "edit", "function": {"name": "patch_file", "arguments": '{"path":'},
        }]})
        yield frame({"tool_calls": [{"index": 0, "function": {"arguments": '"file.txt"}'}}]})
        yield frame({"content": "Private provider text"})
        yield frame({}, "tool_calls")
        consumed.append(trailer)
        yield trailer

    provider = SimpleNamespace(extract_delta_content=lambda chunk: (
        chunk["choices"][0]["delta"].get("content", "") if chunk["choices"] else ""
    ))
    timing = NativeDecisionTiming(100)
    with patch("wairu.sessions.darwin_native_timing.monotonic_ns", side_effect=[110, 130]) as clock:
        if conflicting_trailer:
            with pytest.raises(DarwinStop, match="native_stream_unconfirmed"):
                await _collect_native_decision(provider, stream(), None, 1024, timing=timing)
            assert timing.receipt(confirmed=False) == {"version": 1, "confirmed": False}
        else:
            reply = await _collect_native_decision(provider, stream(), None, 1024, timing=timing)
            assert reply["usage"] == usage
            [call] = reply["choices"][0]["message"]["tool_calls"]
            assert call["id"] == "edit"
            assert call["function"] == {"name": "patch_file", "arguments": '{"path":"file.txt"}'}
            assert timing.receipt(confirmed=True) == {
                "version": 1, "confirmed": True, "first_text_ns": 30, "first_tool_fragment_ns": 10,
            }
        assert clock.call_count == 2
    assert consumed == [trailer]


@pytest.mark.asyncio
@pytest.mark.parametrize("pending_read", [False, True])
async def test_recovered_shell_identity_survives_output_changes_until_a_confirmed_edit(tmp_path, pending_read):
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
    from wairu.sessions.mutation_preview import MutationPreview

    class Store:
        extra = None

        async def checkpoint(self, *, session_id, extra):
            self.extra = extra

    store = Store()
    first = DarwinEffectCheckpoint(store, tmp_path, "shell-session")
    arguments = {"command": "make check", "output_tail_lines": 8}
    call = await first.begin("run_command", arguments, reviewed_shell=True)
    await first.settle(call, {"success": True, "result": {"returncode": 1}})

    if pending_read:
        from llmcore.agents.cognitive.models import ActResumeCheckpoint
        from llmcore.models import ToolCall, ToolResult

        from wairu.sessions.darwin_read_observation import READ_OBSERVATION
        from wairu.sessions.journal import contract_digest

        action = ActResumeCheckpoint(
            session_id="shell-session", iteration=2,
            action=ToolCall(id="read", name="read_editor_lines", arguments={"path": "source.txt"}),
        )
        result = ToolResult(tool_call_id="read", content="unsaved")
        observation = {"act": action.model_dump(mode="json"), "result": result.model_dump(mode="json"), "bytes": 7}
        store.extra[READ_OBSERVATION] = {**observation, "digest": contract_digest(observation)}
    resumed = DarwinEffectCheckpoint(store, tmp_path, "shell-session")
    assert "run_command" in await resumed.restore(store.extra)
    with pytest.raises(PermissionError, match="already ran"):
        resumed.check("run_command", {**arguments, "output_tail_lines": 20})

    revision = byte_revision(b"after")
    preview = MutationPreview(path=str(tmp_path / "source.txt"), revision=byte_revision(b"before"),
                              proposed_revision=revision, proposed_text="after")
    changed = await resumed.begin("patch_file", {"path": "source.txt"}, preview)
    await resumed.settle(changed, {"success": True, "result": {"revision": revision}})
    resumed.check("run_command", arguments)
    resumed.check("run_command", {**arguments, "output_tail_lines": 20})


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_settled", [False, True])
async def test_a_sealed_failed_swarm_keeps_its_original_observation(tmp_path, parent_settled):
    from llmcore.agents.cognitive.models import ActResumeCheckpoint
    from llmcore.models import ToolCall

    from wairu.sessions.darwin_effects import DarwinEffectCheckpoint

    class Store:
        extra = {}
        opening = {"swarm_scope": {"allow_fork": False}}
        writer = SimpleNamespace(id="1" * 32)

        async def checkpoint(self, *, session_id, extra):
            self.extra.update(extra)

    store = Store()
    owner = "swarm-parent"
    checkpoint = DarwinEffectCheckpoint(store, tmp_path, owner, observe_coordination_results=True)
    arguments = {"description": "Inspect both items", "items": ["alpha", "beta"]}
    action = ActResumeCheckpoint(
        session_id=owner, iteration=1, action=ToolCall(id="native-delegation", name="agent_swarm", arguments=arguments),
    )
    receipt = await checkpoint.begin(
        "agent_swarm", arguments, swarm_scope=store.opening["swarm_scope"], coordination_action=action,
    )
    result = {"ok": False, "batch_id": receipt["swarm"]["batch"], "summary": "Both workers failed their checks."}
    if parent_settled:
        await checkpoint.settle(receipt, {"success": True, "result": result})
        assert store.extra["darwin_effect"]["state"] == "failed"

    for _ in range(2):
        reopened = DarwinEffectCheckpoint(store, tmp_path, owner, observe_coordination_results=True)
        reopened.swarm_result = AsyncMock(return_value=(True, result))
        assert await reopened.restore(store.extra) == ""
        observation = await reopened.saved_coordination_observation(store.extra)
        assert observation.action == action.action and observation.iteration == action.iteration
        assert observation.result.tool_call_id == action.action.id
        assert result["summary"] in observation.result.content
        assert "reported failure" in observation.result.content
        assert store.extra["darwin_recovered_effects"][0]["state"] == "failed"


@pytest.mark.parametrize(("currency", "value", "expected"), [
    ("USD", 0.0, 0.0), ("USD", 0.03, 0.03), ("EUR", 0.03, None), (None, 0.03, None), ("USD", "0.03", None),
])
def test_reported_darwin_fee_takes_precedence_over_model_estimate(monkeypatch, currency, value, expected):
    from wairu.sessions.darwin_stream import DarwinUsage
    from wairu.sessions.usage import UsageTally

    monkeypatch.setattr("llmcore.agents.cognitive.phases.usage._pricing_for",
                        lambda *args: SimpleNamespace(get_cost=lambda **kwargs: 0.1))
    tally = UsageTally()
    usage = DarwinUsage(tally)
    usage.observe("fixture", "review-model", {"usage": {
        "prompt_tokens": 20, "completion_tokens": 5, "cost": value,
    }}, usage_currency=currency)
    usage.observe("fixture", "review-model", {"usage": {"prompt_tokens": 10, "completion_tokens": 2}})
    report = usage.summary()
    assert report["estimated_cost_usd"] == 0.2 and report.get("reported_fees_usd") == expected
    assert report["budget_cost_usd"] == pytest.approx(0.1 + (expected if expected is not None else 0.1))
    assert tally.fee_calls == (expected is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["before_dispatch", "before_return"])
async def test_model_checkpoint_failure_fences_the_provider_boundary(tmp_path, failure):
    from wairu.sessions.darwin_attempts import ATTEMPT_CHECKPOINT_FAILED, FlyDarwinAttempts
    from wairu.sessions.darwin_stream import DarwinStop, DarwinUsage, _MeteredDarwinProvider

    error = OSError("unavailable checkpoint")
    writes = [error] if failure == "before_dispatch" else [None, error]
    storage = SimpleNamespace(checkpoint=AsyncMock(side_effect=writes))
    ledger = FlyDarwinAttempts(storage, tmp_path, "fly")
    usage = DarwinUsage(fly_attempts=ledger)
    provider = SimpleNamespace(get_name=lambda: "fixture", chat_completion=AsyncMock(return_value={
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }))
    bridge = _MeteredDarwinProvider(provider, usage, "fixture", None, "plan")
    with pytest.raises(DarwinStop) as stopped:
        await bridge.chat_completion(model="fixture-model")
    assert stopped.value.reason == ATTEMPT_CHECKPOINT_FAILED
    assert provider.chat_completion.await_count == (failure == "before_return")
    assert ledger.unmetered == (failure == "before_return")


@pytest.mark.asyncio
async def test_recorded_darwin_retains_the_adapters_certified_before_send_failure(tmp_path):
    from llmcore.exceptions import ProviderRequestNotSent

    from wairu.sessions.darwin_attempts import FLY_ATTEMPTS, FlyDarwinAttempts, read_fly_attempts
    from wairu.sessions.darwin_stream import DarwinUsage, _MeteredDarwinProvider

    storage = SimpleNamespace(checkpoint=AsyncMock())
    ledger = FlyDarwinAttempts(storage, tmp_path, "darwin", recorded_turn=True)
    failure = ProviderRequestNotSent("fixture", "transport not available", original_exception=ConnectionError())
    provider = SimpleNamespace(get_name=lambda: "fixture", chat_completion=AsyncMock(side_effect=failure))
    bridge = _MeteredDarwinProvider(provider, DarwinUsage(fly_attempts=ledger), "fixture", None, "plan")
    with pytest.raises(ProviderRequestNotSent):
        await bridge.chat_completion(model="fixture-model")
    extra = storage.checkpoint.await_args.kwargs["extra"]
    [attempt] = read_fly_attempts(extra, str(tmp_path), "darwin")["recent"]
    assert attempt["outcome"] == "failed" and attempt["request_not_sent"] is True
    assert attempt["failure"] == {"kind": "transport_connection"}
    assert extra[FLY_ATTEMPTS]["started"] == provider.chat_completion.await_count == 1


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def make_update(**overrides: Any) -> SimpleNamespace:
    """A scripted llmcore ``IterationUpdate``-shaped object."""
    base: dict[str, Any] = {
        "iteration": 1,
        "max_iterations": 5,
        "progress": 0.2,
        "status": "in_progress",
        "is_final": False,
        "message": "Executed: read_file",
        "phase": "update",
        "action": "read_file",
        "action_args": "{'path': 'x'}",
        "observation": "file contents",
        "step_completed": False,
        "plan_step": "Step 1",
        "error": None,
        "tokens_used": 100,
        "duration_ms": 12.0,
        "stop_reason": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class FakeCycle:
    """CognitiveCycle stand-in yielding scripted updates.

    ``final_answer`` mirrors real llmcore: on a converged run the cycle sets
    ``EnhancedAgentState.final_answer`` (the authoritative synthesized answer),
    which is what the REPL reads — NOT the streaming update ``message``.
    """

    def __init__(
        self, updates: Optional[list[Any]] = None, final_answer: Optional[str] = None
    ):
        self.updates = list(updates or [])
        self.final_answer = final_answer
        self.calls: list[dict[str, Any]] = []
        self.consumed = 0
        self.closed = False

    async def run_streaming(self, **kwargs: Any):
        self.calls.append(kwargs)
        state = kwargs.get("agent_state")
        try:
            for update in self.updates:
                self.consumed += 1
                yield update
            if self.final_answer is not None and state is not None:
                try:
                    state.final_answer = self.final_answer
                    state.is_finished = True
                except Exception:
                    pass
        finally:
            self.closed = True


def make_darwin_manager(cycle: Any, tool_manager: Any = None) -> SimpleNamespace:
    """A FakeDarwinManager exposing the streaming surface."""
    single_agent = SimpleNamespace(
        cognitive_cycle=cycle,
        tool_manager=None,
        _agents_config=None,
    )
    return SimpleNamespace(single_agent=single_agent, _tool_manager=tool_manager)


def make_agent_state(**overrides: Any) -> SimpleNamespace:
    state = SimpleNamespace(
        goal="",
        session_id="",
        context="",
        awaiting_human_approval=False,
        pending_approval_prompt=None,
    )
    for key, value in overrides.items():
        setattr(state, key, value)
    return state


@pytest.fixture
def mock_manager():
    manager = MagicMock(spec=SessionManager)
    manager.config_path = None
    manager.close = AsyncMock()
    return manager


@pytest.fixture
def darwin_session(mock_manager):
    session = AutonomousSession(
        session_id="stream-001",
        goal="Complete the streaming goal",
        provider="ollama",
        model="qwen3:1.7b",
        max_iterations=5,
        max_cost_usd=1.0,
        deadline=None,
        manager=mock_manager,
        execution_engine="darwin",
    )
    session._agent_state = make_agent_state()
    return session


def wire_streaming(session: AutonomousSession, cycle: FakeCycle) -> None:
    session._darwin_manager = make_darwin_manager(cycle)


async def collect(agen) -> list[dict]:
    return [item async for item in agen]


# ---------------------------------------------------------------------------
# normalize_streaming_update
# ---------------------------------------------------------------------------


class TestNormalizeStreamingUpdate:
    def test_iteration_update_spelling(self):
        update = make_update()
        normalized = normalize_streaming_update(update)
        assert normalized["darwin_iteration"] == 1
        assert normalized["phase"] == "update"
        assert normalized["action"] == "read_file"
        assert normalized["action_args"] == "{'path': 'x'}"
        assert normalized["observation"] == "file contents"
        assert normalized["tokens_used"] == 100
        assert normalized["is_final"] is False
        assert normalized["stop_reason"] is None

    def test_streaming_result_spelling(self):
        update = SimpleNamespace(
            iteration=3,
            max_iterations=10,
            progress=0.9,
            status="complete",
            is_final=True,
            message="done",
            current_phase="think",
            action_name="run_command",
            action_summary="{'cmd': 'ls'}",
            observation_summary="12 files",
            step_completed=True,
            plan_step=None,
            error=None,
            tokens_used=42,
            duration_ms=1.0,
            stop_reason="max_iterations",
        )
        normalized = normalize_streaming_update(update)
        assert normalized["phase"] == "think"
        assert normalized["action"] == "run_command"
        assert normalized["action_args"] == "{'cmd': 'ls'}"
        assert normalized["observation"] == "12 files"
        assert normalized["stop_reason"] == "max_iterations"
        assert normalized["is_final"] is True

    def test_degenerate_object_defaults(self):
        normalized = normalize_streaming_update(SimpleNamespace())
        assert normalized["phase"] == "darwin"
        assert normalized["darwin_iteration"] == 0
        assert normalized["action"] is None
        assert normalized["error"] is None
        assert normalized["is_final"] is False


# ---------------------------------------------------------------------------
# Surface discovery + state preparation + streaming drive
# ---------------------------------------------------------------------------


class TestStreamingSurface:
    def test_streaming_available(self):
        assert streaming_available(make_darwin_manager(FakeCycle())) is True
        assert streaming_available(SimpleNamespace(single_agent=None)) is False
        assert streaming_available(SimpleNamespace()) is False
        no_stream = SimpleNamespace(single_agent=SimpleNamespace(cognitive_cycle=object()))
        assert streaming_available(no_stream) is False

    def test_cognitive_cycle_of(self):
        cycle = FakeCycle()
        assert cognitive_cycle_of(make_darwin_manager(cycle)) is cycle
        assert cognitive_cycle_of(SimpleNamespace()) is None

    def test_prepare_stamps_state_and_clears_stale_approval(self):
        state = make_agent_state(
            awaiting_human_approval=True,
            pending_approval_prompt="approve?",
        )
        prepare_streaming_state(
            None, state, goal="the goal", session_id="sess-1", context="extra"
        )
        assert state.goal == "the goal"
        assert state.session_id == "sess-1"
        assert state.context == "extra"
        assert state.awaiting_human_approval is False
        assert state.pending_approval_prompt is None

    def test_prepare_preserves_an_empty_tool_catalog(self):
        tool_manager = MagicMock()
        tool_manager.get_tool_definitions.return_value = []
        single_agent = SimpleNamespace(tool_manager=tool_manager)
        prepare_streaming_state(
            single_agent, make_agent_state(), goal="g", session_id="s"
        )
        tool_manager.load_default_tools.assert_not_called()

    def test_prepare_applies_default_persona(self):
        persona = object()
        single_agent = MagicMock()
        single_agent.tool_manager.get_tool_definitions.return_value = ["t"]
        single_agent._resolve_persona.return_value = persona
        state = make_agent_state()
        prepare_streaming_state(single_agent, state, goal="g", session_id="s")
        single_agent._apply_persona_config.assert_called_once_with(state, persona)

    async def test_stream_yields_normalized_and_forwards_kwargs(self):
        cycle = FakeCycle([make_update(), make_update(iteration=2, is_final=True)])
        manager = make_darwin_manager(cycle)
        state = make_agent_state()
        updates = await collect(
            stream_cognitive_updates(
                manager,
                agent_state=state,
                session_id="sess-9",
                goal="g",
                max_iterations=7,
                provider="ollama",
                model="m",
            )
        )

        assert [u["darwin_iteration"] for u in updates] == [1, 2]
        assert all(isinstance(u, dict) for u in updates)
        kwargs = cycle.calls[0]
        assert kwargs["agent_state"] is state
        assert kwargs["session_id"] == "sess-9"
        assert kwargs["max_iterations"] == 7
        assert kwargs["provider_name"] == "ollama"
        assert kwargs["model_name"] == "m"
        assert cycle.closed is True

    async def test_stream_raises_when_surface_missing(self):
        with pytest.raises(RuntimeError, match="streaming surface unavailable"):
            await collect(
                stream_cognitive_updates(
                    SimpleNamespace(single_agent=None),
                    agent_state=make_agent_state(),
                    session_id="s",
                    goal="g",
                )
            )

    async def test_pinned_stream_blocks_other_routes_without_changing_default_effort(self):
        selected, alternate = object(), object()
        send = AsyncMock()
        providers = SimpleNamespace(
            get_provider={"selected": selected, "alternate": alternate}.__getitem__,
            chat_completion_with_retry=send,
        )

        class RouteCycle(FakeCycle):
            async def run_streaming(self, **kwargs):
                route = self.provider_manager
                assert route.get_provider() is selected
                with pytest.raises(ValueError, match="change the selected provider"):
                    route.get_provider("alternate")
                with pytest.raises(ValueError, match="change the selected model"):
                    await route.chat_completion_with_retry(selected, model="wrong")
                await route.chat_completion_with_retry(selected, model="m", temperature=0.1)
                yield make_update(is_final=True)

        cycle = RouteCycle([])
        cycle.provider_manager = providers
        await collect(stream_cognitive_updates(
            make_darwin_manager(cycle), agent_state=make_agent_state(), session_id="pinned", goal="g",
            provider="selected", model="m", pin_route=True,
        ))

        send.assert_awaited_once_with(selected, model="m", temperature=0.1)
        assert cycle.provider_manager is providers


# ---------------------------------------------------------------------------
# register_plugin_tools (REPL-side bridging)
# ---------------------------------------------------------------------------


class TestRegisterPluginTools:
    class FakeToolManager:
        def __init__(self):
            self._tool_definitions: list[Any] = []
            self._implementation_map: dict[str, str] = {}
            self._tool_metadata: dict[str, dict] = {}

    def test_registers_tools_with_metadata(self):
        from wairu.plugins.base import ToolDefinition

        async def handler(**kwargs):
            return "ok"

        tool = ToolDefinition(
            name="demo_tool",
            description="demo",
            parameters={},
            handler=handler,
            requires_approval=True,
            risk_level="high",
        )
        tool_manager = self.FakeToolManager()
        manager = SimpleNamespace(_tool_manager=tool_manager)

        count = register_plugin_tools(
            manager,
            [tool],
            impl_key_prefix="wairu.test",
            make_handler=lambda tool_def: handler,
        )

        assert count == 1
        assert len(tool_manager._tool_definitions) == 1
        impl_key = tool_manager._implementation_map["demo_tool"]
        assert impl_key.startswith("wairu.test.demo_tool.")
        assert tool_manager._tool_metadata["demo_tool"]["requires_approval"] is True
        assert tool_manager._tool_metadata["demo_tool"]["risk_level"] == "high"

    def test_no_tool_manager_returns_zero(self):
        assert (
            register_plugin_tools(
                SimpleNamespace(_tool_manager=None),
                [object()],
                impl_key_prefix="p",
                make_handler=lambda t: t,
            )
            == 0
        )


# ---------------------------------------------------------------------------
# AutonomousSession.run_darwin_streaming
# ---------------------------------------------------------------------------


class TestRunDarwinStreaming:
    async def test_streams_and_accounts_iterations(self, darwin_session):
        cycle = FakeCycle(
            [
                make_update(iteration=1),
                make_update(
                    iteration=2,
                    status="complete",
                    is_final=True,
                    message="FINAL ANSWER",
                    progress=1.0,
                    action=None,
                    observation=None,
                    tokens_used=50,
                ),
            ]
        )
        wire_streaming(darwin_session, cycle)
        recorded: list[dict] = []
        darwin_session._resource_monitor = SimpleNamespace(
            can_proceed=lambda: True,
            should_throttle=lambda: False,
            record_usage=lambda **kw: recorded.append(kw),
        )

        results = await collect(darwin_session.run_darwin_streaming())

        assert len(results) == 2
        first, final = results
        assert first["engine"] == "darwin"
        assert first["streaming"] is True
        assert first["is_final"] is False
        assert first["phase"] == "update"
        assert first["action"] == "read_file"
        assert first["tokens"] == 100
        assert first["tools_executed"][0]["tool_name"] == "read_file"
        assert first["correlation_id"] == "fly-stream-001-i1"
        assert final["is_final"] is True
        assert final["goal_complete"] is True
        assert final["response"] == "FINAL ANSWER"
        assert final["correlation_id"] == "fly-stream-001-i2"
        assert darwin_session._iteration == 2
        # ResourceMonitor accounting at update boundaries.
        assert [entry["tokens"] for entry in recorded] == [100, 50]
        # Darwin session id + budget forwarded to llmcore.
        kwargs = cycle.calls[0]
        assert kwargs["session_id"] == "fly-stream-001"
        assert kwargs["max_iterations"] == 5

    async def test_prompt_augmentation_reaches_state_context(self, darwin_session):
        cycle = FakeCycle([make_update(is_final=True, status="complete")])
        wire_streaming(darwin_session, cycle)
        await collect(darwin_session.run_darwin_streaming(prompt_augmentation="retry"))
        assert darwin_session._agent_state.context == "retry"

    async def test_resuming_stream_clears_legacy_activities(self, darwin_session):
        from llmcore.agents.cognitive.models import EnhancedAgentState
        from llmcore.models import ToolCall

        state = EnhancedAgentState(goal="saved work")
        state.set_working_memory("use_activity_execution", True)
        state.set_working_memory("using_activity_fallback", True)
        state.set_working_memory("pending_activities_text", "saved proposal")
        state.set_working_memory("parsed_activity_requests", ["saved proposal"])
        state.set_working_memory("unrelated", "retained")
        state.pending_tool_call = ToolCall(id="old", name="activity:example", arguments={})
        darwin_session._agent_state = state
        cycle = FakeCycle([make_update(is_final=True, status="complete")])
        wire_streaming(darwin_session, cycle)
        await collect(darwin_session.run_darwin_streaming())
        state = darwin_session._agent_state
        assert cycle.calls[0]["agent_state"] is state
        assert state.get_working_memory("use_activity_execution") is True
        assert state.get_working_memory("using_activity_fallback") is False
        assert state.get_working_memory("pending_activities_text") is None
        assert state.get_working_memory("parsed_activity_requests") is None
        assert state.get_working_memory("unrelated") == "retained"
        assert state.pending_tool_call is None

    async def test_skip_validation_passed_by_default(self, darwin_session):
        """wairu drives the cycle with skip_validation=True — its bridged
        handler already gates every tool (approval/moderation/hooks), so
        llmcore's redundant VALIDATE phase (which non-deterministically rejects
        legitimate tools and starves the cycle) is bypassed."""
        cycle = FakeCycle([make_update(is_final=True, status="complete")])
        wire_streaming(darwin_session, cycle)
        await collect(darwin_session.run_darwin_streaming())
        assert cycle.calls[0]["skip_validation"] is True

    async def test_skip_validation_knob_false(self, darwin_session):
        """[wairu.darwin] skip_validation=false re-enables llmcore's VALIDATE."""
        darwin_session._runtime_config = {"wairu": {"darwin": {"skip_validation": False}}}
        cycle = FakeCycle([make_update(is_final=True, status="complete")])
        wire_streaming(darwin_session, cycle)
        await collect(darwin_session.run_darwin_streaming())
        assert cycle.calls[0]["skip_validation"] is False

    async def test_pending_approval_stops_segment(self, darwin_session):
        cycle = FakeCycle([make_update(iteration=1), make_update(iteration=2)])
        wire_streaming(darwin_session, cycle)

        original_run_streaming = cycle.run_streaming

        async def run_streaming_with_pending(**kwargs):
            darwin_session._darwin_pending_tool_approval.append(
                {
                    "tool_name": "run_command",
                    "arguments": {"cmd": "rm -rf"},
                    "risk_level": "high",
                }
            )
            async for update in original_run_streaming(**kwargs):
                yield update

        cycle.run_streaming = run_streaming_with_pending

        results = await collect(darwin_session.run_darwin_streaming())

        assert len(results) == 1  # second scripted update never consumed
        result = results[0]
        assert result["needs_escalation"] is True
        assert result["is_final"] is True
        assert result["pending_tool_approval"][0]["tool_name"] == "run_command"
        assert "run_command" in result["escalation_message"]
        assert darwin_session._darwin_pending_tool_approval == []

    async def test_final_error_maps_to_escalation(self, darwin_session):
        cycle = FakeCycle(
            [
                make_update(
                    status="error",
                    is_final=True,
                    error="boom",
                    message="Iteration failed: boom",
                )
            ]
        )
        wire_streaming(darwin_session, cycle)
        results = await collect(darwin_session.run_darwin_streaming())
        assert results[0]["phase"] == "error"
        assert results[0]["needs_escalation"] is True
        assert results[0]["escalation_message"] == "boom"
        assert results[0]["goal_complete"] is False

    async def test_llmcore_hitl_stop_maps_to_escalation(self, darwin_session):
        darwin_session._agent_state = make_agent_state(
            pending_approval_prompt="Dangerous pattern: rm -rf"
        )
        cycle = FakeCycle(
            [
                make_update(
                    status="stopped",
                    is_final=True,
                    stop_reason="human_approval_required",
                )
            ]
        )
        wire_streaming(darwin_session, cycle)
        results = await collect(darwin_session.run_darwin_streaming())
        assert results[0]["needs_escalation"] is True
        assert results[0]["escalation_message"] == "Dangerous pattern: rm -rf"
        assert results[0]["stop_reason"] == "human_approval_required"

    async def test_fallback_to_bounded_run_iteration(self, darwin_session):
        # Manager present but WITHOUT the streaming surface.
        darwin_session._darwin_manager = SimpleNamespace(single_agent=None)
        darwin_session._darwin_manager.run = AsyncMock(
            return_value=SimpleNamespace(
                final_answer="bounded",
                success=True,
                iteration_count=1,
                total_tokens=5,
                error=None,
            )
        )
        results = await collect(darwin_session.run_darwin_streaming())
        assert len(results) == 1
        assert results[0]["streaming"] is False
        assert results[0]["is_final"] is True
        assert results[0]["response"] == "bounded"
        darwin_session._darwin_manager.run.assert_awaited_once()

    async def test_zero_budget_yields_nothing(self, darwin_session):
        cycle = FakeCycle([make_update()])
        wire_streaming(darwin_session, cycle)
        results = await collect(darwin_session.run_darwin_streaming(max_iterations=0))
        assert results == []
        assert cycle.calls == []

    async def test_mid_stream_exception_yields_error_result(self, darwin_session):
        async def exploding_stream(**kwargs):
            yield make_update(iteration=1)
            raise RuntimeError("stream broke")

        cycle = FakeCycle()
        cycle.run_streaming = exploding_stream
        wire_streaming(darwin_session, cycle)

        results = await collect(darwin_session.run_darwin_streaming())
        assert len(results) == 2
        assert results[1]["phase"] == "error"
        assert results[1]["is_final"] is True
        assert "stream broke" in results[1]["escalation_message"]

    def test_streaming_enabled_default_true(self, darwin_session):
        darwin_session._runtime_config = {}
        assert darwin_session.darwin_streaming_enabled() is True

    def test_streaming_enabled_config_off(self, darwin_session):
        darwin_session._runtime_config = {"wairu": {"darwin": {"streaming": False}}}
        assert darwin_session.darwin_streaming_enabled() is False

    def test_streaming_available_property(self, darwin_session):
        assert darwin_session.darwin_streaming_available is False
        wire_streaming(darwin_session, FakeCycle())
        assert darwin_session.darwin_streaming_available is True


# ---------------------------------------------------------------------------
# fly: gate + streaming loop
# ---------------------------------------------------------------------------


def make_result(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "iteration": 1,
        "phase": "update",
        "response": "Executed: read_file",
        "goal_complete": False,
        "needs_escalation": False,
        "escalation_message": "",
        "cost": 0.0,
        "tokens": 10,
        "tokens_used": 10,
        "pricing_available": False,
        "tools_executed": [],
        "engine": "darwin",
        "provider": "ollama",
        "model": "m",
        "darwin_iterations": 1,
        "streaming": True,
        "is_final": False,
        "progress": 0.2,
        "action": "read_file",
        "action_args": None,
        "observation": "data",
        "plan_step": None,
        "status": "in_progress",
    }
    base.update(overrides)
    return base


class FakeStreamingSession:
    """AutonomousSession stand-in for fly's streaming loop."""

    def __init__(self, segments: list[list[dict]], streaming_enabled: bool = True):
        self.execution_engine = "darwin"
        self.session_id = "fly-fake"
        self._segments = list(segments)
        self._streaming_enabled = streaming_enabled
        self.stream_calls: list[dict[str, Any]] = []
        self.approve_calls: list[str] = []

    def darwin_streaming_enabled(self) -> bool:
        return self._streaming_enabled

    @property
    def darwin_streaming_available(self) -> bool:
        return True

    def approve_pending_tool(self, offer: dict[str, Any]) -> bool:
        self.approve_calls.append(offer["request_id"])
        return True

    async def run_darwin_streaming(self, **kwargs: Any):
        self.stream_calls.append(kwargs)
        if not self._segments:
            return
        for result in self._segments.pop(0):
            yield result


class TestUseDarwinStreaming:
    def test_lite_engine_never_streams(self):
        from wairu.cli.commands.fly import _use_darwin_streaming

        session = FakeStreamingSession([])
        session.execution_engine = "lite"
        assert _use_darwin_streaming(session) is False

    def test_darwin_with_real_gate_streams(self):
        from wairu.cli.commands.fly import _use_darwin_streaming

        assert _use_darwin_streaming(FakeStreamingSession([])) is True

    def test_config_gate_off_keeps_bounded_loop(self):
        from wairu.cli.commands.fly import _use_darwin_streaming

        assert (
            _use_darwin_streaming(FakeStreamingSession([], streaming_enabled=False))
            is False
        )

    def test_mock_without_real_gate_keeps_bounded_loop(self):
        from wairu.cli.commands.fly import _use_darwin_streaming

        mock_session = MagicMock()
        mock_session.execution_engine = "darwin"
        assert _use_darwin_streaming(mock_session) is False


class TestFlyStreamingLoop:
    async def _run(self, session, **overrides):
        from datetime import datetime, timedelta, timezone

        from wairu.cli.commands.fly import _run_darwin_streaming_loop

        params: dict[str, Any] = {
            "session": session,
            "goal": "stream the goal",
            "max_iterations": 5,
            "max_cost": 10.0,
            "deadline": datetime.now(timezone.utc) + timedelta(hours=1),
            "state_mgr": None,
            "solver": None,
            "is_shutdown_requested": lambda: False,
            "original_sigint": None,
            "original_sigterm": None,
            "handle_signal": None,
        }
        params.update(overrides)
        return await _run_darwin_streaming_loop(**params)

    async def test_goal_complete_stops_and_renders(self):
        session = FakeStreamingSession(
            [
                [
                    make_result(),
                    make_result(
                        iteration=2,
                        darwin_iterations=2,
                        is_final=True,
                        goal_complete=True,
                        status="complete",
                        phase="complete",
                        response="ALL DONE",
                        progress=1.0,
                        stop_reason="final_answer_text",
                    ),
                ]
            ]
        )
        state_mgr = MagicMock()
        state_mgr.checkpoint = AsyncMock()
        state_mgr.reset = AsyncMock()

        outcome = await self._run(session, state_mgr=state_mgr, recover_completion=True)

        assert outcome["stop_reason"] == "goal_complete"
        assert outcome["iteration"] == 2
        assert outcome["last_response"] == "ALL DONE"
        assert outcome["pricing_available"] is False
        assert len(outcome["iteration_results"]) == 2
        state_mgr.reset.assert_not_awaited()
        # Budget for the single segment = full remaining window.
        assert session.stream_calls[0]["max_iterations"] == 5
        # Per-update checkpoints + iteration_start.
        phases = [call.kwargs["phase"] for call in state_mgr.checkpoint.await_args_list]
        assert phases == ["iteration_start", "update", "completion_ready"]
        assert state_mgr.checkpoint.await_args.kwargs["extra"]["darwin_completion"]["answer"] == "ALL DONE"

    async def test_cost_limit_stops_mid_stream(self):
        session = FakeStreamingSession(
            [
                [
                    make_result(cost=6.0),
                    make_result(iteration=2, cost=6.0),
                    make_result(iteration=3, cost=6.0),
                ]
            ]
        )
        outcome = await self._run(session, max_cost=10.0)
        assert outcome["stop_reason"] == "cost_limit"
        # Stopped at the update boundary after crossing the limit.
        assert outcome["iteration"] == 2
        assert outcome["total_cost"] == 12.0

    @pytest.mark.parametrize("reason", ["deadline", "cost_limit"])
    async def test_host_limit_is_terminal_at_the_cli_boundary(self, reason):
        session = FakeStreamingSession([
            [make_result(is_final=True, stop_reason=reason, needs_escalation=True)],
            [make_result(goal_complete=True)],
        ])
        outcome = await self._run(session)
        assert outcome["stop_reason"] == reason
        assert outcome["iteration"] == 1 and len(session.stream_calls) == 1

    async def test_deadline_stops_before_streaming(self):
        from datetime import datetime, timedelta, timezone

        session = FakeStreamingSession([[make_result()]])
        outcome = await self._run(
            session,
            deadline=datetime.now(timezone.utc) - timedelta(seconds=1),
        )
        assert outcome["stop_reason"] == "deadline"
        assert session.stream_calls == []

    async def test_max_iterations_across_segments(self):
        # Two segments of non-final updates; the while-guard must stop at 5.
        session = FakeStreamingSession(
            [
                [make_result(), make_result(iteration=2), make_result(iteration=3)],
                [make_result(iteration=4), make_result(iteration=5)],
            ]
        )
        outcome = await self._run(session, max_iterations=5)
        assert outcome["stop_reason"] == "max_iterations"
        assert outcome["iteration"] == 5
        # Second segment received only the REMAINING budget.
        assert session.stream_calls[1]["max_iterations"] == 2

    async def test_escalation_approve_then_continue(self):
        from wairu.cli.commands import fly as fly_module

        session = FakeStreamingSession(
            [
                [
                    make_result(
                        is_final=True,
                        needs_escalation=True,
                        escalation_message="Tool 'run_command' requests approval",
                        pending_tool_approval=[
                            {
                                "tool_name": "run_command",
                                "arguments": {"cmd": "ls"},
                                "risk_level": "high",
                                "request_id": "one-call",
                            }
                        ],
                    )
                ],
                [
                    make_result(
                        iteration=2,
                        is_final=True,
                        goal_complete=True,
                        status="complete",
                        response="done after approval",
                    )
                ],
            ]
        )
        with patch.object(fly_module.console, "input", return_value="y"):
            outcome = await self._run(session)

        assert session.approve_calls == ["one-call"]
        assert outcome["stop_reason"] == "goal_complete"
        # The retry augmentation reached the SECOND stream segment.
        assert "run_command" in session.stream_calls[1]["prompt_augmentation"]
        assert '"cmd": "ls"' in session.stream_calls[1]["prompt_augmentation"]
        assert session.stream_calls[0]["prompt_augmentation"] == ""

    async def test_empty_segment_never_spins(self):
        session = FakeStreamingSession([[]])
        outcome = await self._run(session)
        assert outcome["stop_reason"] == "darwin_stream_empty"
        assert len(session.stream_calls) == 1

    async def test_llmcore_stop_reason_recorded(self):
        session = FakeStreamingSession(
            [
                [
                    make_result(
                        is_final=True,
                        status="stopped",
                        stop_reason="progress_stalled",
                    )
                ]
            ]
        )
        outcome = await self._run(session)
        assert outcome["stop_reason"] == "progress_stalled"


class TestRunAutonomousStreamingBranch:
    async def test_streaming_session_uses_streaming_loop(self):
        from wairu.cli.commands.fly import _run_autonomous

        session = FakeStreamingSession(
            [
                [
                    make_result(
                        is_final=True,
                        goal_complete=True,
                        status="complete",
                        response="streamed",
                    )
                ]
            ]
        )
        session._darwin_model_checkpoint_available = True
        session.close = AsyncMock()
        session.run_iteration = AsyncMock()
        session.get_goal_status = MagicMock(return_value=None)
        session.get_usage_tally = MagicMock(return_value=None)
        session.export_transcript = AsyncMock(return_value=None)

        manager = MagicMock()
        manager.create_autonomous_session = AsyncMock(return_value=session)
        manager.close = AsyncMock()

        with (
            patch("wairu.sessions.manager.SessionManager", return_value=manager),
            # Keep the test from writing a real transcript into the
            # user's ~/.local/share/wairu directory.
            patch(
                "wairu.cli.commands.fly._export_transcript",
                new=AsyncMock(return_value=None),
            ),
        ):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=3,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
                engine="darwin",
            )

        assert len(session.stream_calls) == 1
        session.run_iteration.assert_not_awaited()
        session.close.assert_awaited_once()


# ---------------------------------------------------------------------------
# REPL COMPLEX-turn routing
# ---------------------------------------------------------------------------


def make_repl_session(**config: Any):
    from wairu.repl.session import REPLSession

    session = REPLSession(enable_tui=False)
    session._config = {"wairu": {"darwin": dict(config)}}
    session._llmcore = MagicMock()
    session._router = SimpleNamespace(
        classify=lambda text: SimpleNamespace(complexity=SimpleNamespace(value="complex"))
    )
    return session


class TestReplDarwinRouting:
    async def test_gate_off_by_default(self):
        session = make_repl_session()
        session._config = {"wairu": {}}
        assert await session._maybe_run_darwin_turn("do something complex") is None
        session._llmcore.create_enhanced_agent_manager.assert_not_called()

    async def test_gate_off_explicit(self):
        session = make_repl_session(repl_routing=False)
        assert await session._maybe_run_darwin_turn("complex ask") is None
        session._llmcore.create_enhanced_agent_manager.assert_not_called()

    async def test_non_complex_turn_not_routed(self):
        session = make_repl_session(repl_routing=True)
        session._router = SimpleNamespace(
            classify=lambda text: SimpleNamespace(
                complexity=SimpleNamespace(value="simple")
            )
        )
        assert await session._maybe_run_darwin_turn("hi") is None
        session._llmcore.create_enhanced_agent_manager.assert_not_called()

    async def test_complex_turn_routed_through_darwin(self):
        session = make_repl_session(repl_routing=True, repl_max_iterations=4)
        # The final update's `message` is a tool-activity ECHO; the real answer
        # is on state.final_answer.  The REPL must return the answer, not echo.
        cycle = FakeCycle(
            [
                make_update(iteration=1),
                make_update(
                    iteration=2,
                    is_final=True,
                    status="complete",
                    message="Executed web_search with arguments: {...}",
                ),
            ],
            final_answer="darwin answer",
        )
        manager = make_darwin_manager(cycle)
        session._llmcore.create_enhanced_agent_manager = MagicMock(return_value=manager)

        response = await session._maybe_run_darwin_turn("refactor the whole system")

        assert response == "darwin answer"
        assert "Executed web_search" not in response
        kwargs = cycle.calls[0]
        assert kwargs["max_iterations"] == 4
        assert kwargs["session_id"] == f"repl-darwin-{session.session_id}"
        # Manager cached for later turns.
        assert session._darwin_manager is manager

    async def test_workspace_guidance_admission_refuses_a_symlink(self, tmp_path, monkeypatch):
        from wairu.repl.session import _UnavailableReply

        monkeypatch.chdir(tmp_path)
        (tmp_path / "other.txt").write_text("A rule outside the admitted instruction file.")
        (tmp_path / "WAIRU.md").symlink_to("other.txt")
        session = make_repl_session(repl_routing=True)
        session._config["wairu"]["project"] = {"scoped_instructions": True}

        response = await session._run_cognitive_cycle("Inspect the file.", listed_effort=False)

        assert isinstance(response, _UnavailableReply) and "instruction source must be a regular file" in response
        session._llmcore.create_enhanced_agent_manager.assert_not_called()
        session._llmcore.chat.assert_not_called()

    async def test_workspace_guidance_needs_the_darwin_context_contract(self):
        from wairu.repl.session import _UnavailableReply

        session = make_repl_session(repl_routing=True)
        cycle = FakeCycle([], final_answer="")
        session._llmcore.create_enhanced_agent_manager = MagicMock(return_value=make_darwin_manager(cycle))

        response = await session._maybe_run_darwin_turn("Inspect the file.", request_guidance="Workspace rule.")

        assert isinstance(response, _UnavailableReply) and "compatible llmcore" in response
        assert cycle.calls == []

    async def test_no_final_answer_reports_interruption_without_replay(self):
        from wairu.repl.session import _UnavailableReply

        session = make_repl_session(repl_routing=True, repl_max_iterations=3)
        cycle = FakeCycle(
            [
                make_update(iteration=1, message="Executed web_search"),
                make_update(
                    iteration=2,
                    is_final=True,
                    status="incomplete",
                    message="Executed run_command with arguments: {...}",
                ),
            ],
            final_answer=None,  # never converged
        )
        manager = make_darwin_manager(cycle)
        session._llmcore.create_enhanced_agent_manager = MagicMock(return_value=manager)
        # No fabricated synthesis: llmcore.chat must NOT be called from the
        # darwin path when the cycle did not converge.
        session._llmcore.chat = AsyncMock(return_value="should not be used")

        response = await session._run_cognitive_cycle("research something hard")

        assert isinstance(response, _UnavailableReply)
        assert "Check for effects from this turn before retrying" in response
        session._llmcore.chat.assert_not_awaited()

    async def test_forced_finalize_answer_is_returned_without_grace(self):
        """W5 invariant: the cycle GUARANTEES an answer on forced paths
        (in-loop forced finalize / synthesis fallback), so wairu returns
        ``state.final_answer`` directly — the grace-synthesis crutch is
        retired and NO extra chat call is ever made from the darwin path."""
        session = make_repl_session(repl_routing=True, repl_max_iterations=3)
        cycle = FakeCycle(
            [
                make_update(
                    is_final=True,
                    status="incomplete",
                    message="Executed du",
                    termination_reason="forced_finalize",
                )
            ],
            final_answer="av-brain is the largest at 51G.",
        )
        manager = make_darwin_manager(cycle)
        session._llmcore.create_enhanced_agent_manager = MagicMock(return_value=manager)
        session._llmcore.chat = AsyncMock(return_value="should never be used")

        response = await session._maybe_run_darwin_turn("disk usage of the repos")

        assert response == "av-brain is the largest at 51G."
        # Grace is retired: no wairu-side synthesis chat, ever.
        session._llmcore.chat.assert_not_awaited()

    async def test_grace_synthesis_is_retired(self):
        """The byte-identical grace helpers are deleted from both surfaces."""
        from wairu.repl.session import REPLSession
        from wairu.sessions import darwin_headless

        assert not hasattr(REPLSession, "_grace_synthesize_darwin")
        assert not hasattr(darwin_headless, "_grace_synthesize")

    async def test_factory_failure_marks_unavailable(self):
        session = make_repl_session(repl_routing=True)
        session._llmcore.create_enhanced_agent_manager = MagicMock(
            side_effect=RuntimeError("no darwin")
        )
        assert await session._maybe_run_darwin_turn("complex ask") is None
        assert session._darwin_unavailable is True
        # Subsequent turns short-circuit without retrying the factory.
        assert await session._maybe_run_darwin_turn("another complex ask") is None
        assert session._llmcore.create_enhanced_agent_manager.call_count == 1

    @pytest.mark.parametrize("raises_before_update", [False, True])
    async def test_stream_failure_does_not_run_lite(self, raises_before_update):
        from wairu.repl.session import _UnavailableReply

        effects = []

        async def stream(**kwargs):
            effects.append("action started")
            if raises_before_update:
                raise RuntimeError("interrupted after action")
            yield make_update(is_final=True, status="error", error="exploded", message="")

        session = make_repl_session(repl_routing=True)
        manager = make_darwin_manager(SimpleNamespace(run_streaming=stream))
        session._llmcore.create_enhanced_agent_manager = MagicMock(return_value=manager)
        session._tool_dispatcher = SimpleNamespace(run_turn=AsyncMock())
        response = await session._run_cognitive_cycle("complex ask")
        assert isinstance(response, _UnavailableReply)
        assert effects == ["action started"]
        session._tool_dispatcher.run_turn.assert_not_awaited()

    async def test_repl_tool_handler_enforces_approval(self):
        from wairu.plugins.base import ToolDefinition

        executed: list[dict] = []

        async def tool_handler(**kwargs):
            executed.append(kwargs)
            return "tool output"

        tool = ToolDefinition(
            name="risky_tool",
            description="",
            parameters={},
            handler=tool_handler,
            requires_approval=True,
            risk_level="high",
        )
        session = make_repl_session(repl_routing=True)

        session._repl_approve_tool = AsyncMock(return_value=False)
        handler = session._make_repl_darwin_tool_handler(tool)
        with pytest.raises(PermissionError, match="denied by user"):
            await handler(path="x")
        assert executed == []

        session._repl_approve_tool = AsyncMock(return_value=True)
        handler = session._make_repl_darwin_tool_handler(tool)
        result = await handler(path="x")
        assert result == "tool output"
        assert executed == [{"path": "x"}]

    @pytest.mark.parametrize(
        ("name", "change"),
        [
            ("write_file", {"content": "reviewed\n"}),
            ("patch_file", {"old_string": "original", "new_string": "reviewed"}),
            ("edit_file", {"edits": [{"old": "original", "new": "reviewed"}]}),
        ],
    )
    @pytest.mark.parametrize("file_changed", [False, True])
    async def test_repl_darwin_binds_native_edit_to_reviewed_revision(
        self, tmp_path, monkeypatch, name, change, file_changed
    ):
        from wairu.plugins.builtin.files import FilesPlugin
        from wairu.plugins.builtin.shell import ShellPlugin
        from wairu.plugins.text_edits import byte_revision

        config = {"allowed_dirs": [str(tmp_path)]}
        plugin = ShellPlugin(config) if name == "write_file" else FilesPlugin(config)
        await plugin.initialize()
        tool = next(item for item in plugin.get_tools() if item.name == name)
        target = tmp_path / "document.txt"
        target.write_text("original\n")
        session = make_repl_session(repl_routing=True)

        async def approve(definition, arguments, context):
            assert "-original" in context.preview.diff
            assert "+reviewed" in context.preview.diff
            assert context.preview.revision == byte_revision(b"original\n")
            if file_changed:
                target.write_text("original\nuser addition\n")
            return True

        monkeypatch.setattr(session, "_repl_approve_tool", approve)
        invoke = session._make_repl_darwin_tool_handler(tool)
        if file_changed:
            with pytest.raises(PermissionError, match="Stale file revision"):
                await invoke(path=str(target), **change)
            assert target.read_text() == "original\nuser addition\n"
        else:
            result = await invoke(path=str(target), **change)
            assert result["revision"] == byte_revision(b"reviewed\n")
            assert target.read_text() == "reviewed\n"

    async def test_repl_darwin_rejects_approval_after_target_is_repointed(self, tmp_path):
        from wairu.plugins.builtin.shell import ShellPlugin

        plugin = ShellPlugin({"allowed_dirs": [str(tmp_path)]})
        await plugin.initialize()
        tool = next(item for item in plugin.get_tools() if item.name == "write_file")
        original, alternate, alias = (tmp_path / name for name in ("first", "second", "alias"))
        for path in (original, alternate):
            path.write_text("same bytes\n")
        alias.symlink_to(original)
        session = make_repl_session(repl_routing=True)

        async def approve(definition, arguments, context):
            assert context.preview.path == str(original)
            alias.unlink()
            alias.symlink_to(alternate)
            return True

        session._repl_approve_tool = approve
        with pytest.raises(PermissionError, match="Stale file revision"):
            await session._make_repl_darwin_tool_handler(tool)(path=str(alias), content="replacement\n")
        assert original.read_text() == alternate.read_text() == "same bytes\n"

    @pytest.mark.parametrize("initially_exists", [False, True])
    async def test_repl_darwin_checks_file_revision_again_at_write(
        self, monkeypatch, tmp_path, initially_exists
    ):
        from wairu.plugins.builtin.shell import ShellPlugin
        from wairu.sessions import mutation_preview

        plugin = ShellPlugin({"allowed_dirs": [str(tmp_path)]})
        await plugin.initialize()
        tool = next(item for item in plugin.get_tools() if item.name == "write_file")
        target = tmp_path / "document.txt"
        if initially_exists:
            target.write_text("original\n")
        verify = mutation_preview.mutation_preview_is_current

        def change_after_verification(*args):
            assert verify(*args)
            target.write_text("newest content\n")
            return True

        monkeypatch.setattr(mutation_preview, "mutation_preview_is_current", change_after_verification)
        session = make_repl_session(repl_routing=True)
        session._repl_approve_tool = AsyncMock(return_value=True)
        result = await session._make_repl_darwin_tool_handler(tool)(path=str(target), content="approved\n")
        assert "Stale file revision" in result["error"]
        assert target.read_text() == "newest content\n"

    async def test_repl_darwin_rejects_changes_to_nested_approval_arguments(self, tmp_path):
        from wairu.plugins.builtin.files import FilesPlugin

        plugin = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
        await plugin.initialize()
        tool = next(item for item in plugin.get_tools() if item.name == "edit_file")
        target = tmp_path / "document.txt"
        target.write_text("original\n")
        session = make_repl_session(repl_routing=True)

        async def approve(definition, arguments, context):
            arguments["edits"][0]["new"] = "different"
            return True

        session._repl_approve_tool = approve
        with pytest.raises(PermissionError, match="arguments changed during review"):
            await session._make_repl_darwin_tool_handler(tool)(
                path=str(target), edits=[{"old": "original", "new": "reviewed"}],
            )
        assert target.read_text() == "original\n"

    async def test_repl_tool_handler_pre_tool_hook_veto(self):
        from wairu.plugins.base import ToolDefinition

        async def tool_handler(**kwargs):
            return "never"

        tool = ToolDefinition(
            name="hooked_tool",
            description="",
            parameters={},
            handler=tool_handler,
            requires_approval=False,
            risk_level="low",
        )
        session = make_repl_session(repl_routing=True)
        session._hook_runner = SimpleNamespace(
            has_pre_tool=True,
            has_post_tool=False,
            run_pre_tool=lambda name, risk, args: False,
        )
        handler = session._make_repl_darwin_tool_handler(tool)
        with pytest.raises(RuntimeError, match="blocked by pre_tool hook"):
            await handler()


class _StubGuard:
    """Stub ModerationGuard: BLOCKs any text containing ``FLAG`` (SF-1)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def check(self, text: str, *, context: str) -> Any:
        self.calls.append((text, context))
        flagged = "FLAG" in text
        return SimpleNamespace(allowed=not flagged, reason="flagged" if flagged else None)


def _repl_tool(name: str):
    from wairu.plugins.base import ToolDefinition

    async def tool_handler(**kwargs: Any) -> str:
        return "output"

    return ToolDefinition(
        name=name,
        description="",
        parameters={},
        handler=tool_handler,
        requires_approval=False,
        risk_level="low",
    )


class TestReplDarwinModeration:
    """SF-1 moderation + F7 persona allowlist on the REPL Darwin routing path,
    which bypasses the ToolDispatcher's seam."""

    async def test_flagged_input_blocked_and_not_routed(self):
        session = make_repl_session(repl_routing=True)
        session._moderation_guard = _StubGuard()
        session._llmcore.create_enhanced_agent_manager = MagicMock()

        response = await session._maybe_run_darwin_turn("please FLAG this")

        assert response is not None
        assert response.startswith("Blocked by moderation")
        session._llmcore.create_enhanced_agent_manager.assert_not_called()

    async def test_clean_input_still_routes(self):
        session = make_repl_session(repl_routing=True, repl_max_iterations=2)
        session._moderation_guard = _StubGuard()
        cycle = FakeCycle(
            [make_update(is_final=True, status="complete", message="tool echo")],
            final_answer="darwin answer",
        )
        manager = make_darwin_manager(cycle)
        session._llmcore.create_enhanced_agent_manager = MagicMock(return_value=manager)

        assert await session._maybe_run_darwin_turn("clean complex ask") == "darwin answer"

    async def test_disabled_guard_input_is_no_op(self):
        session = make_repl_session(repl_routing=True)
        cycle = FakeCycle(
            [make_update(is_final=True, status="complete", message="echo")],
            final_answer="answer",
        )
        manager = make_darwin_manager(cycle)
        session._llmcore.create_enhanced_agent_manager = MagicMock(return_value=manager)

        # No guard set (None default) -> "FLAG" text is not moderated at all.
        assert await session._maybe_run_darwin_turn("FLAG but no guard") == "answer"

    async def test_tool_handler_moderates_flagged_call(self):
        session = make_repl_session(repl_routing=True)
        session._moderation_guard = _StubGuard()
        handler = session._make_repl_darwin_tool_handler(_repl_tool("run"))

        with pytest.raises(RuntimeError, match="blocked by moderation"):
            await handler(cmd="FLAG")

    async def test_tool_handler_clean_call_executes(self):
        session = make_repl_session(repl_routing=True)
        session._moderation_guard = _StubGuard()
        handler = session._make_repl_darwin_tool_handler(_repl_tool("run"))

        assert await handler(cmd="ok") == "output"

    async def test_tool_handler_enforces_persona_allowlist(self):
        session = make_repl_session(repl_routing=True)
        session._active_persona = SimpleNamespace(tool_allow=["read_file"])
        handler = session._make_repl_darwin_tool_handler(_repl_tool("write_file"))

        with pytest.raises(PermissionError, match="not permitted by the active persona"):
            await handler(path="x")

    async def test_tool_handler_persona_allows_listed_tool(self):
        session = make_repl_session(repl_routing=True)
        session._active_persona = SimpleNamespace(tool_allow=["read_file"])
        handler = session._make_repl_darwin_tool_handler(_repl_tool("read_file"))

        assert await handler(path="x") == "output"


# ---------------------------------------------------------------------------
# format_darwin_stream_line
# ---------------------------------------------------------------------------


class TestFormatDarwinStreamLine:
    def test_renders_phase_action_observation(self):
        from wairu.tui.components import format_darwin_stream_line

        line = format_darwin_stream_line(
            {
                "darwin_iterations": 3,
                "phase": "act",
                "action": "run_command",
                "action_args": "{'cmd': 'ls'}",
                "observation": "12 files",
            }
        )
        assert "iter 3" in line
        assert "act" in line
        assert "run_command" in line
        assert "12 files" in line
        assert line.startswith("[dim]")

    def test_error_renders_red(self):
        from wairu.tui.components import format_darwin_stream_line

        line = format_darwin_stream_line(
            {"darwin_iteration": 1, "phase": "error", "error": "boom"}
        )
        assert line.startswith("[red]")
        assert "boom" in line

    def test_empty_update_renders_nothing(self):
        from wairu.tui.components import format_darwin_stream_line

        assert format_darwin_stream_line({}) is None


# ---------------------------------------------------------------------------
# W5 — terminal_mode_from_termination_reason
# ---------------------------------------------------------------------------


class TestTerminalModeMapping:
    """W5: llmcore termination_reason → wairu terminal mode (grace retired)."""

    @pytest.mark.parametrize(
        ("reason", "expected"),
        [
            ("finish_tool", "converged"),
            ("final_answer_text", "converged"),
            ("plan_complete", "converged"),
            ("forced_finalize", "forced"),
            ("synthesis_fallback", "forced"),
            ("max_iterations", "forced"),
            ("error", "error"),
            ("human_approval_required", "fallback"),
            ("update_stopped", "fallback"),
            ("circuit_breaker", "fallback"),
            ("something_new", "fallback"),
            (None, "fallback"),
            ("", "fallback"),
        ],
    )
    def test_mapping(self, reason, expected):
        from wairu.sessions.darwin_stream import terminal_mode_from_termination_reason

        assert terminal_mode_from_termination_reason(reason) == expected

    def test_enum_values_accepted(self):
        from llmcore.agents.cognitive.models import TerminationReason

        from wairu.sessions.darwin_stream import terminal_mode_from_termination_reason

        assert terminal_mode_from_termination_reason(TerminationReason.FINISH_TOOL) == (
            "converged"
        )
        assert terminal_mode_from_termination_reason(
            TerminationReason.FORCED_FINALIZE
        ) == "forced"

    def test_grace_mode_is_gone(self):
        """No reason maps to the retired 'grace' terminal mode."""
        from wairu.sessions.darwin_stream import _TERMINAL_MODE_BY_REASON

        assert "grace" not in _TERMINAL_MODE_BY_REASON.values()

    def test_normalize_carries_termination_reason(self):
        update = make_update(is_final=True, termination_reason="forced_finalize")
        normalized = normalize_streaming_update(update)
        assert normalized["termination_reason"] == "forced_finalize"
        # Older update shapes without the field normalize to None.
        assert normalize_streaming_update(make_update())["termination_reason"] is None


# ---------------------------------------------------------------------------
# 2.7 — usage accounting (PhaseUsage → record_agent_usage records)
# ---------------------------------------------------------------------------


def _fake_iteration(**phase_usage: Any) -> Any:
    """One duck-typed CycleIteration with usage on the named phase outputs."""
    from types import SimpleNamespace

    outputs = {}
    for attr in ("plan_output", "think_output", "validate_output", "reflect_output"):
        usage = phase_usage.get(attr)
        outputs[attr] = SimpleNamespace(usage=usage) if usage is not None else None
    return SimpleNamespace(**outputs)


def _usage(prompt: int, completion: int, **kw: Any) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        cost=kw.get("cost"),
        provider=kw.get("provider", "deepseek"),
        model=kw.get("model", "deepseek-v4-pro"),
    )


class TestUsageRecords:
    """2.7: PhaseUsage from cycle iterations → session usage records."""

    @pytest.mark.parametrize(("shape", "counts", "details"), [
        ({"prompt_tokens": 0, "completion_tokens": 0}, (0, 0), {}),
        ({"prompt_tokens": 15}, (15, None), {}),
        ({"completion_tokens": 0, "completion_tokens_details": {"reasoning_tokens": 0}},
         (None, 0), {"reasoning_tokens": 0}),
        ({"prompt_tokens": 15, "completion_tokens": 5}, (15, 5), {}),
        ({"prompt_tokens": 15, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0}},
         (15, 5), {"cached_tokens": 0}),
        ({"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 40}, (None, None), {}),
        ({"total_tokens": 40}, (None, None), {"total_tokens": 40}),
    ])
    def test_attempt_observation_reopens_only_reported_counts(self, shape, counts, details):
        from wairu.sessions.darwin_attempts import _attempt_fields
        from wairu.sessions.darwin_stream import DarwinUsage

        record = DarwinUsage().observe("openai", "unpriced-fixture", {"usage": shape})
        saved = _attempt_fields(record)
        assert (saved.get("prompt_tokens"), saved.get("completion_tokens")) == counts
        for key in ("cached_tokens", "reasoning_tokens"):
            assert saved.get(key) == details.get(key)
        if "total_tokens" in details:
            assert saved["total_tokens"] == details["total_tokens"]

    def test_attempt_summary_distinguishes_observed_zero_from_missing_token_counts(self):
        from wairu.sessions.darwin_stream import DarwinUsage

        usage = DarwinUsage()
        usage.records.extend(({"prompt_tokens": 0, "completion_tokens": 0}, {"outcome": "started"}))
        report = usage.summary()
        assert report["model_attempts"] == 2
        assert report["unmetered_attempts"] == 1 and report["total_tokens"] == 0

    def test_builds_one_record_per_phase_usage(self):
        from wairu.sessions.darwin_stream import usage_records_from_iterations

        iterations = [
            _fake_iteration(
                think_output=_usage(100, 20, cost=0.001),
                reflect_output=_usage(50, 10),
            ),
            _fake_iteration(plan_output=_usage(200, 40, provider="openai", model="gpt-5.4")),
        ]
        records = usage_records_from_iterations(iterations)
        assert len(records) == 3
        assert records[0] == {
            "provider": "deepseek",
            "model": "deepseek-v4-pro",
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "cost": 0.001,
        }
        assert records[2]["provider"] == "openai"
        assert records[2]["model"] == "gpt-5.4"

    def test_zero_usage_and_missing_outputs_are_skipped(self):
        from wairu.sessions.darwin_stream import usage_records_from_iterations

        iterations = [
            _fake_iteration(),  # no outputs at all
            _fake_iteration(think_output=_usage(0, 0)),  # all-zero usage
        ]
        assert usage_records_from_iterations(iterations) == []
        assert usage_records_from_iterations(None) == []

    def test_real_cycle_iteration_shape(self):
        """The helper reads llmcore's REAL CycleIteration/PhaseUsage models."""
        from llmcore.agents.cognitive.models import (
            CycleIteration,
            PhaseUsage,
            ThinkOutput,
        )

        from wairu.sessions.darwin_stream import usage_records_from_iterations

        iteration = CycleIteration(iteration_number=1)
        iteration.think_output = ThinkOutput(
            thought="t",
            reasoning="r",
            usage=PhaseUsage(
                prompt_tokens=11,
                completion_tokens=7,
                total_tokens=18,
                provider="deepseek",
                model="deepseek-v4-pro",
            ),
        )
        records = usage_records_from_iterations([iteration])
        assert records == [
            {
                "provider": "deepseek",
                "model": "deepseek-v4-pro",
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "cost": None,
                "timestamp": iteration.started_at.isoformat(),
            }
        ]


class TestRecordDarwinUsage:
    """Best-effort flush through LLMCore.record_agent_usage."""

    async def test_flushes_records(self):
        from wairu.sessions.darwin_stream import record_darwin_usage

        calls: list[tuple[str, list]] = []

        class FakeLLM:
            async def record_agent_usage(self, session_id, records):
                calls.append((session_id, records))

        n = await record_darwin_usage(
            FakeLLM(), "s1", [_fake_iteration(think_output=_usage(5, 5))]
        )
        assert n == 1
        assert calls and calls[0][0] == "s1"
        assert calls[0][1][0]["total_tokens"] == 10

    async def test_missing_api_is_skipped(self):
        from wairu.sessions.darwin_stream import record_darwin_usage

        n = await record_darwin_usage(
            object(), "s1", [_fake_iteration(think_output=_usage(5, 5))]
        )
        assert n == 0

    async def test_recorder_failure_never_raises(self):
        from wairu.sessions.darwin_stream import record_darwin_usage

        class BrokenLLM:
            async def record_agent_usage(self, session_id, records):
                raise RuntimeError("db down")

        n = await record_darwin_usage(
            BrokenLLM(), "s1", [_fake_iteration(think_output=_usage(5, 5))]
        )
        assert n == 0

    async def test_no_usage_no_call(self):
        from wairu.sessions.darwin_stream import record_darwin_usage

        class FailIfCalled:
            async def record_agent_usage(self, session_id, records):
                raise AssertionError("should not be called")

        assert await record_darwin_usage(FailIfCalled(), "s1", []) == 0
