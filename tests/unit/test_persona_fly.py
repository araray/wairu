# tests/unit/test_persona_fly.py
"""Persona propagation into fly + the Darwin cognitive cycle (F7).

Covers _apply_persona_tier (model-tier override precedence), the
AutonomousSession persona levers (prompt overlay + tool allowlist +
llmcore persona id), and the Darwin streaming persona= plumbing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from wairu.cli.commands.fly import _apply_persona_tier
from wairu.sessions.darwin_stream import stream_cognitive_updates


def _cfg() -> dict:
    return {
        "wairu": {
            "persona": {"default": ""},
            "personas": {
                "reviewer": {
                    "system_prompt": "Review carefully.",
                    "tier": "capable",
                    "tool_allow": ["read_file"],
                    "llmcore_persona": "developer",
                },
                "notier": {"system_prompt": "No tier here."},
            },
            "model_tiers": {
                "capable": {"provider": "anthropic", "model": "claude-sonnet-4"},
            },
        }
    }


# ---------------------------------------------------------------------------
# fly: persona model-tier override
# ---------------------------------------------------------------------------


class TestApplyPersonaTier:
    def test_tier_overrides_model(self):
        provider, model = _apply_persona_tier(
            "reviewer", None, None, _cfg(), explicit_pin=False
        )
        assert (provider, model) == ("anthropic", "claude-sonnet-4")

    def test_explicit_pin_wins(self):
        provider, model = _apply_persona_tier(
            "reviewer", "ollama", "gemma3:4b", _cfg(), explicit_pin=True
        )
        assert (provider, model) == ("ollama", "gemma3:4b")

    def test_no_persona_leaves_model(self):
        provider, model = _apply_persona_tier(None, None, "x", _cfg(), explicit_pin=False)
        assert (provider, model) == (None, "x")

    def test_persona_without_tier_leaves_model(self):
        provider, model = _apply_persona_tier(
            "notier", "p", "m", _cfg(), explicit_pin=False
        )
        assert (provider, model) == ("p", "m")

    def test_unconfigured_tier_target_leaves_model(self):
        cfg = _cfg()
        cfg["wairu"]["model_tiers"] = {}  # capable target removed
        provider, model = _apply_persona_tier(
            "reviewer", None, None, cfg, explicit_pin=False
        )
        assert (provider, model) == (None, None)


# ---------------------------------------------------------------------------
# Darwin streaming persona=
# ---------------------------------------------------------------------------


class FakeToolManager:
    def get_tool_definitions(self):
        return [object()]  # non-empty → prepare skips default-tool preload

    def load_default_tools(self):  # pragma: no cover - not reached
        raise AssertionError("should not preload when tools exist")


class FakeCycle:
    def __init__(self):
        self.kwargs: dict[str, Any] | None = None

    async def run_streaming(self, **kwargs):
        self.kwargs = kwargs
        for _ in ():  # empty async generator
            yield


class FakeSingleAgent:
    def __init__(self):
        self.cognitive_cycle = FakeCycle()
        self.tool_manager = FakeToolManager()
        self._agents_config = None
        self.resolved: list[Any] = []
        self.applied: list[Any] = []

    def _resolve_persona(self, persona):
        self.resolved.append(persona)
        return SimpleNamespace(id=persona or "assistant")

    def _apply_persona_config(self, state, persona):
        self.applied.append(persona.id)


class FakeManager:
    def __init__(self, single_agent):
        self.single_agent = single_agent


class TestDarwinStreamingPersona:
    @pytest.mark.asyncio
    async def test_persona_applied_to_agent_state(self):
        agent = FakeSingleAgent()
        manager = FakeManager(agent)
        state = SimpleNamespace(awaiting_human_approval=False)

        updates = [
            u
            async for u in stream_cognitive_updates(
                manager,
                agent_state=state,
                session_id="s",
                goal="g",
                persona="developer",
            )
        ]

        assert updates == []
        assert agent.resolved == ["developer"]
        assert agent.applied == ["developer"]

    @pytest.mark.asyncio
    async def test_default_persona_when_none(self):
        agent = FakeSingleAgent()
        manager = FakeManager(agent)
        state = SimpleNamespace(awaiting_human_approval=False)

        _ = [
            u
            async for u in stream_cognitive_updates(
                manager, agent_state=state, session_id="s", goal="g"
            )
        ]
        assert agent.resolved == [None]  # default persona


# ---------------------------------------------------------------------------
# AutonomousSession persona levers
# ---------------------------------------------------------------------------


def _session(persona: str | None, cfg: dict):
    from wairu.sessions.manager import AutonomousSession

    mgr = MagicMock()
    mgr.config_path = None
    session = AutonomousSession(
        session_id="test-persona",
        goal="Review the module",
        provider="ollama",
        model="test-model",
        max_iterations=5,
        max_cost_usd=1.0,
        deadline=None,
        manager=mgr,
        persona=persona,
    )
    session._runtime_config = cfg  # short-circuit config load
    return session


class TestAutonomousSessionPersona:
    def test_resolve_sets_levers(self):
        session = _session("reviewer", _cfg())
        session._resolve_persona()
        assert session._persona_profile.name == "reviewer"
        assert session._persona_tool_allow() == ["read_file"]
        assert session._persona_llmcore_id() == "developer"
        assert "Review carefully." in session._persona_prompt_section()

    def test_default_persona_from_config(self):
        cfg = _cfg()
        cfg["wairu"]["persona"]["default"] = "reviewer"
        session = _session(None, cfg)
        session._resolve_persona()
        assert session._persona_profile.name == "reviewer"

    def test_no_persona_leaves_levers_empty(self):
        session = _session(None, _cfg())
        session._resolve_persona()
        assert session._persona_profile is None
        assert session._persona_tool_allow() is None
        assert session._persona_llmcore_id() is None
        assert session._persona_prompt_section() == ""

    def test_bad_persona_name_degrades(self):
        session = _session("ghost", _cfg())
        session._resolve_persona()
        assert session._persona_profile is None

    def test_dispatcher_receives_allowlist(self, make_mock_llmcore):
        session = _session("reviewer", _cfg())
        session._resolve_persona()
        session._llmcore = make_mock_llmcore()
        registry = MagicMock()
        registry.get_all_tools.return_value = []
        session._plugin_registry = registry
        session._init_tool_dispatcher()
        assert session._tool_dispatcher.tool_allowlist == {"read_file"}

    @pytest.mark.asyncio
    async def test_system_prompt_includes_overlay(self):
        session = _session("reviewer", _cfg())
        session._resolve_persona()
        session._plugin_registry = None  # skip the tool-list formatting path
        prompt = await session._build_system_prompt()
        assert "Review carefully." in prompt


# ---------------------------------------------------------------------------
# Darwin engine: persona tool-allowlist enforced at EXECUTION (F7)
# ---------------------------------------------------------------------------


def _darwin_persona_session(tool_allow: list[str] | None):
    """Minimal AutonomousSession carrying only what the bridged handler needs."""
    from wairu.sessions.manager import AutonomousSession

    session = AutonomousSession.__new__(AutonomousSession)
    session._approved_tools = set()
    session._hook_runner = None
    session._darwin_pending_tool_approval = []
    session._moderation_guard = None
    session._persona_profile = (
        None if tool_allow is None else SimpleNamespace(tool_allow=tool_allow)
    )
    return session


def _plain_tool(name: str):
    from wairu.plugins.base import ToolDefinition

    async def handler(**kwargs: Any) -> str:
        return "ran"

    return ToolDefinition(name=name, description="", parameters={}, handler=handler)


class TestDarwinPersonaAllowlist:
    """The Darwin bridged handler must block persona-forbidden tools too — the
    ToolDispatcher enforces the allowlist only for the lite engine (F7)."""

    async def test_forbidden_tool_blocked_before_execution(self):
        session = _darwin_persona_session(["read_file"])
        handler = session._make_darwin_tool_handler(_plain_tool("write_file"))
        with pytest.raises(PermissionError, match="not permitted by the active persona"):
            await handler(path="x")

    async def test_allowed_tool_executes(self):
        session = _darwin_persona_session(["read_file"])
        handler = session._make_darwin_tool_handler(_plain_tool("read_file"))
        assert await handler(path="x") == "ran"

    async def test_no_persona_allows_all(self):
        session = _darwin_persona_session(None)
        handler = session._make_darwin_tool_handler(_plain_tool("write_file"))
        assert await handler(path="x") == "ran"

    async def test_empty_allowlist_denies_every_tool(self):
        session = _darwin_persona_session([])
        handler = session._make_darwin_tool_handler(_plain_tool("read_file"))
        with pytest.raises(PermissionError, match="not permitted by the active persona"):
            await handler(path="x")
