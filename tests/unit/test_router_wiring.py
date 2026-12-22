# tests/unit/test_router_wiring.py
"""F5 smart-router wiring tests: REPL per-turn routing, /model auto toggle,
dispatcher per-call provider/model overrides, and fly goal-intake routing.

Uses the shared MockLLMCore double (tests/conftest.py) for the dispatcher
override tests.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from wairu.cli.commands.fly import _apply_smart_router
from wairu.plugins.base import ToolDefinition
from wairu.repl.commands import REPLCommandHandler
from wairu.repl.session import REPLSession
from wairu.router import RouteDecision, SmartRouter, TierTarget
from wairu.sessions.tool_dispatch import ToolDispatcher, ToolTurnResult

ALL_TIERS = {
    "fast": TierTarget(provider="ollama", model="gemma3:4b"),
    "balanced": TierTarget(provider="ollama", model="qwen2.5:14b"),
    "capable": TierTarget(provider="anthropic", model="claude-sonnet-4"),
}


def router_config(enabled: bool = True) -> dict[str, Any]:
    return {
        "wairu": {
            "router": {"enabled": enabled},
            "model_tiers": {
                "fast": {"provider": "ollama", "model": "gemma3:4b"},
                "balanced": {"provider": "ollama", "model": "qwen2.5:14b"},
                "capable": {"provider": "anthropic", "model": "claude-sonnet-4"},
            },
        }
    }


# ---------------------------------------------------------------------------
# ToolDispatcher: per-turn provider/model overrides
# ---------------------------------------------------------------------------


class TestDispatcherPerTurnOverride:
    @pytest.fixture
    def recording_llmcore(self, make_mock_llmcore):
        """MockLLMCore subclass that records every chat() kwargs dict."""

        class KwargRecordingLLMCore(make_mock_llmcore):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.chat_kwargs: list[dict[str, Any]] = []

            async def chat(self, message: str = "", session_id: str = "", **kwargs: Any) -> str:
                self.chat_kwargs.append(dict(kwargs))
                return await super().chat(message=message, session_id=session_id)

        return KwargRecordingLLMCore()

    @pytest.fixture
    def echo_tool(self) -> ToolDefinition:
        async def handler(**kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        return ToolDefinition(
            name="run_command",
            description="Echo tool",
            parameters={"command": {"type": "string"}},
            handler=handler,
            requires_approval=False,
        )

    @pytest.mark.asyncio
    async def test_run_turn_override_applies_to_all_rounds(self, recording_llmcore, echo_tool):
        """A routed turn runs EVERY chat (tool call + feedback) on the override."""
        dispatcher = ToolDispatcher(
            recording_llmcore,
            "sid",
            provider="default-prov",
            model="default-model",
            tools=[echo_tool],
        )
        result = await dispatcher.run_turn(
            "list files", "system", provider="ollama", model="gemma3:4b"
        )
        assert result.response_text  # turn completed
        assert len(recording_llmcore.chat_kwargs) >= 2  # tool round + feedback
        for kwargs in recording_llmcore.chat_kwargs:
            assert kwargs["provider_name"] == "ollama"
            assert kwargs["model_name"] == "gemma3:4b"

    @pytest.mark.asyncio
    async def test_run_turn_without_override_uses_defaults(self, recording_llmcore, echo_tool):
        dispatcher = ToolDispatcher(
            recording_llmcore,
            "sid",
            provider="default-prov",
            model="default-model",
            tools=[echo_tool],
        )
        await dispatcher.run_turn("list files", "system")
        for kwargs in recording_llmcore.chat_kwargs:
            assert kwargs["provider_name"] == "default-prov"
            assert kwargs["model_name"] == "default-model"


# ---------------------------------------------------------------------------
# REPL session: per-turn routing
# ---------------------------------------------------------------------------


class TestREPLRouting:
    @pytest.fixture
    def session(self) -> REPLSession:
        return REPLSession(
            provider="ollama",
            model="qwen2.5:14b",
            session_id="route-test",
            enable_tui=False,
        )

    def test_maybe_route_returns_decision_when_different(self, session):
        session._router = SmartRouter(ALL_TIERS, enabled=True)
        decision = session._maybe_route("hello")
        assert decision is not None
        assert (decision.provider, decision.model) == ("ollama", "gemma3:4b")

    def test_maybe_route_skips_when_same_as_current(self, session):
        """No note/no override when the tier target IS the current model."""
        session._router = SmartRouter(ALL_TIERS, enabled=True)
        # "read file x" → simple → balanced == current (ollama, qwen2.5:14b)
        assert session._maybe_route("read file config.yaml") is None

    def test_maybe_route_none_when_disabled_or_absent(self, session):
        session._router = SmartRouter(ALL_TIERS, enabled=False)
        assert session._maybe_route("hello") is None
        session._router = None
        assert session._maybe_route("hello") is None

    def test_image_route_skips_an_incompatible_automatic_tier(self, session, monkeypatch):
        from wairu.sessions.handoff_images import VisionRouteUnavailable

        def require_vision_model(client, provider, model):
            assert (provider, model) == ("ollama", "gemma3:4b")
            raise VisionRouteUnavailable("Image attachments require a model with known vision support")

        session._llmcore = object()
        session._router = SmartRouter(ALL_TIERS, enabled=True)
        monkeypatch.setattr("wairu.sessions.handoff_images.require_vision_model", require_vision_model)

        assert session._maybe_route("hello") is not None
        assert session._maybe_route("hello", require_vision=True) is None
        session._router.set_tier_override("fast")
        assert session._maybe_route("hello", require_vision=True).complexity == "persona"

    @pytest.mark.asyncio
    async def test_cognitive_cycle_passes_route_to_dispatcher(self, session):
        session._tool_dispatcher = MagicMock()
        session._tool_dispatcher.run_turn = AsyncMock(
            return_value=ToolTurnResult(response_text="hi!")
        )
        session._plugin_registry = None
        route = RouteDecision(
            complexity="trivial", tier="fast", provider="ollama", model="gemma3:4b"
        )

        out = await session._run_cognitive_cycle("hello", route=route)

        assert out == "hi!"
        _, kwargs = session._tool_dispatcher.run_turn.call_args
        assert kwargs["provider"] == "ollama"
        assert kwargs["model"] == "gemma3:4b"

    @pytest.mark.asyncio
    async def test_cognitive_cycle_no_route_passes_none(self, session):
        session._tool_dispatcher = MagicMock()
        session._tool_dispatcher.run_turn = AsyncMock(
            return_value=ToolTurnResult(response_text="ok")
        )
        session._plugin_registry = None

        await session._run_cognitive_cycle("hello")

        _, kwargs = session._tool_dispatcher.run_turn.call_args
        assert kwargs["provider"] is None
        assert kwargs["model"] is None

    def test_build_router_config_gate(self):
        """Router follows [wairu.router] enabled (default off)."""
        session = REPLSession(enable_tui=False)
        session._config = router_config(enabled=False)
        assert session._build_router().enabled is False
        session._config = router_config(enabled=True)
        assert session._build_router().enabled is True

    def test_explicit_model_wins_over_config(self):
        """--model NAME disables routing even when config enables it."""
        session = REPLSession(model="pinned-model", enable_tui=False, explicit_model=True)
        session._config = router_config(enabled=True)
        router = session._build_router()
        assert router.enabled is False
        assert router.available is True  # /model auto can still opt back in

    def test_model_auto_cli_overrides_config_off(self):
        """--model auto force-enables routing over a disabled config."""
        session = REPLSession(enable_tui=False, router_enabled=True)
        session._config = router_config(enabled=False)
        assert session._build_router().enabled is True


# ---------------------------------------------------------------------------
# /model auto toggle
# ---------------------------------------------------------------------------


class TestModelAutoCommand:
    @pytest.fixture
    def mock_session(self, monkeypatch) -> REPLSession:
        monkeypatch.setattr("wairu.credentials.configured_providers", lambda session: {})
        session = REPLSession(provider="ollama", model="qwen2.5:14b", enable_tui=False)
        provider = SimpleNamespace(default_model="qwen2.5:14b", get_name=lambda: "ollama")
        session._llmcore = SimpleNamespace(
            get_available_providers=lambda: ["ollama"],
            get_provider=lambda name: provider,
            get_chat_model_card=lambda provider, model: None,
        )
        return session

    @pytest.mark.asyncio
    async def test_model_auto_toggles_router(self, mock_session):
        mock_session._router = SmartRouter(ALL_TIERS, enabled=False)
        handler = REPLCommandHandler(mock_session)

        assert await handler.handle("/model auto") is True
        assert mock_session._router.enabled is True
        assert await handler.handle("/model auto") is True
        assert mock_session._router.enabled is False

    @pytest.mark.asyncio
    async def test_model_auto_unavailable_without_tiers(self, mock_session):
        mock_session._router = SmartRouter({}, enabled=False)
        handler = REPLCommandHandler(mock_session)

        assert await handler.handle("/model auto") is True
        assert mock_session._router.enabled is False  # unchanged

    @pytest.mark.asyncio
    async def test_model_auto_without_router(self, mock_session):
        mock_session._router = None
        handler = REPLCommandHandler(mock_session)
        assert await handler.handle("/model auto") is True

    @pytest.mark.asyncio
    async def test_explicit_model_set_disables_routing(self, mock_session):
        mock_session._router = SmartRouter(ALL_TIERS, enabled=True)
        handler = REPLCommandHandler(mock_session)

        assert await handler.handle("/model pinned-model") is True
        assert mock_session.model == "pinned-model"
        assert mock_session.manual_route is True
        assert mock_session._router.enabled is False


# ---------------------------------------------------------------------------
# fly: goal-intake routing
# ---------------------------------------------------------------------------


class TestFlySmartRouter:
    def test_routes_goal_when_enabled(self):
        provider, model, decision = _apply_smart_router(
            "build a web scraper application", None, None, router_config(enabled=True)
        )
        assert decision is not None
        assert decision.tier == "capable"
        assert (provider, model) == ("anthropic", "claude-sonnet-4")

    def test_disabled_by_default(self):
        cfg = router_config()
        del cfg["wairu"]["router"]
        provider, model, decision = _apply_smart_router("hello", None, None, cfg)
        assert decision is None
        assert (provider, model) == (None, None)

    def test_explicit_model_wins(self):
        provider, model, decision = _apply_smart_router(
            "hello", None, "pinned-model", router_config(enabled=True)
        )
        assert decision is None
        assert (provider, model) == (None, "pinned-model")

    def test_explicit_provider_wins(self):
        provider, model, decision = _apply_smart_router(
            "hello", "openai", None, router_config(enabled=True)
        )
        assert decision is None
        assert (provider, model) == ("openai", None)


# ---------------------------------------------------------------------------
# run (REPL front-end): --provider/--model pinning at session intake
# ---------------------------------------------------------------------------


class TestRunProviderPinning:
    """`wairu run` pins the session for --provider OR --model, like fly."""

    async def _capture_repl_kwargs(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        provider: Any,
        model: Any,
    ) -> dict[str, Any]:
        from wairu.cli.commands import run as run_module

        captured: dict[str, Any] = {}

        class _FakeREPL:
            fresh_conversation = None
            session_selection = None
            startup_route_notice = ""
            startup_credential_missing = False
            has_turn_to_resume = False

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            async def initialize(self) -> None:
                pass

            def get_session_info(self) -> dict[str, Any]:
                return {"provider": captured["provider"] or "default", "model": captured["model"] or "default"}

            async def run(self) -> None:
                pass

            async def cleanup(self) -> None:
                pass

        monkeypatch.setattr(run_module, "REPLSession", _FakeREPL)
        monkeypatch.setattr(run_module, "display_welcome", lambda **kwargs: None)
        monkeypatch.setattr("wairu.repl.startup_route.read_startup_route", lambda config: None)
        await run_module._run_interactive(
            config=None,
            provider=provider,
            model=model,
            session_id=None,
            enable_tui=False,
            early_config={},
        )
        return captured

    @pytest.mark.asyncio
    async def test_explicit_provider_pins_session(self, monkeypatch):
        """--provider alone must disable routing (parity with fly)."""
        kwargs = await self._capture_repl_kwargs(monkeypatch, provider="ollama", model=None)
        assert kwargs["explicit_model"] is True
        assert kwargs["router_enabled"] is None
        assert kwargs["launch_provider_default"] is True
        assert kwargs.get("launch_effort") is None

    @pytest.mark.asyncio
    async def test_explicit_model_pins_session(self, monkeypatch):
        kwargs = await self._capture_repl_kwargs(monkeypatch, provider=None, model="pinned")
        assert kwargs["explicit_model"] is True

    @pytest.mark.asyncio
    async def test_model_auto_opts_in_even_with_provider(self, monkeypatch):
        """--model auto force-enables routing, exactly like fly."""
        kwargs = await self._capture_repl_kwargs(monkeypatch, provider="ollama", model="auto")
        assert kwargs["explicit_model"] is False
        assert kwargs["router_enabled"] is True

    @pytest.mark.asyncio
    async def test_no_pins_defer_to_config(self, monkeypatch):
        kwargs = await self._capture_repl_kwargs(monkeypatch, provider=None, model=None)
        assert kwargs["explicit_model"] is False
        assert kwargs["router_enabled"] is None

    def test_model_auto_force_enables_and_strips_sentinel(self):
        provider, model, decision = _apply_smart_router(
            "hello", None, "auto", router_config(enabled=False)
        )
        assert decision is not None
        assert decision.tier == "fast"
        assert (provider, model) == ("ollama", "gemma3:4b")
        assert model != "auto"  # sentinel never used as a literal model name

    def test_model_auto_without_tiers_falls_back(self):
        """--model auto with no tier config: sentinel stripped, no routing."""
        provider, model, decision = _apply_smart_router("hello", None, "auto", {})
        assert decision is None
        assert (provider, model) == (None, None)

    def test_never_raises_on_garbage_config(self):
        provider, model, decision = _apply_smart_router("hello", None, None, "garbage")
        assert decision is None
        assert (provider, model) == (None, None)
