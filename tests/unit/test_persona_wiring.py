# tests/unit/test_persona_wiring.py
"""Persona wiring: router tier override + REPL apply/clear/propagation (F7)."""

from __future__ import annotations

from typing import Any

import pytest

from wairu.router import SmartRouter, TierTarget

TIERS = {
    "fast": TierTarget(provider="ollama", model="gemma3:4b"),
    "capable": TierTarget(provider="anthropic", model="claude-sonnet-4"),
}


# ---------------------------------------------------------------------------
# Router tier override
# ---------------------------------------------------------------------------


class TestRouterTierOverride:
    def test_override_forces_tier_even_when_disabled(self):
        router = SmartRouter(TIERS, enabled=False)
        router.set_tier_override("capable")
        decision = router.route("anything at all")
        assert decision is not None
        assert decision.tier == "capable"
        assert (decision.provider, decision.model) == ("anthropic", "claude-sonnet-4")
        assert decision.complexity == "persona"

    def test_override_without_target_does_not_route(self):
        router = SmartRouter({"fast": TIERS["fast"]}, enabled=True)
        router.set_tier_override("capable")  # no capable target configured
        assert router.route("x") is None

    def test_clear_override_restores_default(self):
        router = SmartRouter(TIERS, enabled=False)
        router.set_tier_override("capable")
        assert router.route("x") is not None
        router.set_tier_override(None)
        assert router.tier_override is None
        # Disabled + no override → no routing.
        assert router.route("x") is None


# ---------------------------------------------------------------------------
# REPL apply / clear / propagation
# ---------------------------------------------------------------------------


class FakeDispatcher:
    def __init__(self) -> None:
        self.allowlist: Any = "unset"
        self.system_message_sent = False

    def set_tool_allowlist(self, names: Any) -> None:
        self.allowlist = None if names is None else set(names)


def _repl_config() -> dict:
    return {
        "wairu": {
            "persona": {"default": ""},
            "personas": {
                "reviewer": {
                    "description": "Careful reviewer",
                    "system_prompt": "Review carefully.",
                    "tier": "capable",
                    "tool_allow": ["read_file", "grep"],
                }
            },
        }
    }


def _wired_session(persona: str | None = None):
    from wairu.repl.session import REPLSession

    session = REPLSession(persona=persona)
    session._config = _repl_config()
    session._router = SmartRouter(TIERS, enabled=False)
    session._tool_dispatcher = FakeDispatcher()
    return session


class TestReplPersonaApply:
    def test_use_persona_applies_all_levers(self):
        session = _wired_session()
        profile = session.use_persona("reviewer")

        assert profile.name == "reviewer"
        assert session.active_persona is profile
        # Tool allowlist pushed to the dispatcher.
        assert session._tool_dispatcher.allowlist == {"read_file", "grep"}
        # Tier override installed on the router.
        assert session._router.tier_override == "capable"
        # Prompt overlay queued for the next turn.
        assert session._persona_overlay_pending is True

    def test_prompt_section_and_system_prompt(self):
        session = _wired_session()
        session.use_persona("reviewer")
        section = session._persona_prompt_section()
        assert "--- Persona: reviewer ---" in section
        assert "Review carefully." in section
        # And it lands in the built system prompt.
        prompt = session._build_repl_system_prompt()
        assert "Review carefully." in prompt

    def test_clear_persona_resets_levers(self):
        session = _wired_session()
        session.use_persona("reviewer")
        session.clear_persona()
        assert session.active_persona is None
        assert session._tool_dispatcher.allowlist is None
        assert session._router.tier_override is None
        assert session._persona_prompt_section() == ""

    def test_cli_persona_propagates(self):
        # --persona reviewer stored, then applied by _apply_initial_persona.
        session = _wired_session(persona="reviewer")
        assert session._persona_cli == "reviewer"
        session._apply_initial_persona()
        assert getattr(session.active_persona, "name", None) == "reviewer"
        assert session._router.tier_override == "capable"

    def test_default_persona_from_config_applies(self):
        session = _wired_session()
        session._config["wairu"]["persona"]["default"] = "reviewer"
        session._apply_initial_persona()
        assert getattr(session.active_persona, "name", None) == "reviewer"

    def test_no_persona_by_default(self):
        session = _wired_session()
        session._apply_initial_persona()
        assert session.active_persona is None
        assert session._tool_dispatcher.allowlist == "unset"  # never touched
        assert session._router.tier_override is None


class TestPersonaCommand:
    """The /persona command dispatched through the real command handler."""

    def _handler(self, session):
        from wairu.repl.commands import REPLCommandHandler

        return REPLCommandHandler(session)

    @pytest.mark.asyncio
    async def test_use_then_off(self):
        session = _wired_session()
        handler = self._handler(session)

        assert await handler.handle("/persona use reviewer") is True
        assert getattr(session.active_persona, "name", None) == "reviewer"
        assert session._router.tier_override == "capable"
        assert session._tool_dispatcher.allowlist == {"read_file", "grep"}

        assert await handler.handle("/persona off") is True
        assert session.active_persona is None
        assert session._router.tier_override is None
        assert session._tool_dispatcher.allowlist is None

    @pytest.mark.asyncio
    async def test_bare_name_is_use_alias(self):
        session = _wired_session()
        handler = self._handler(session)
        assert await handler.handle("/persona reviewer") is True
        assert getattr(session.active_persona, "name", None) == "reviewer"

    @pytest.mark.asyncio
    async def test_unknown_persona_does_not_crash(self):
        session = _wired_session()
        handler = self._handler(session)
        assert await handler.handle("/persona use ghost") is True
        assert session.active_persona is None

    @pytest.mark.asyncio
    async def test_list_show_and_active(self):
        session = _wired_session()
        handler = self._handler(session)
        assert await handler.handle("/persona list") is True
        assert await handler.handle("/persona show reviewer") is True
        assert await handler.handle("/persona") is True  # no active persona yet
