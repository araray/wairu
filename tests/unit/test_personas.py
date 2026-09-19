# tests/unit/test_personas.py
"""Unit tests for persona profiles & resolution (F7).

Covers config-profile parsing, the resolution precedence (config profile >
llmcore builtin > PersonaError), the llmcore-builtin fallback with a mock
PersonaManager, and prompt-overlay rendering (grimoire → system_prompt →
none degrade).
"""

from __future__ import annotations

import pytest

from wairu.exceptions import PersonaError
from wairu.personas import (
    PersonaProfile,
    default_persona_name,
    list_available_personas,
    load_persona_profiles,
    parse_persona_profile,
    profile_from_builtin,
    render_persona_prompt_section,
    resolve_persona,
)

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakePersona:
    def __init__(self, persona_id: str, description: str = "", addition: str = ""):
        self.id = persona_id
        self.name = persona_id.title()
        self.description = description
        self._addition = addition

    def get_system_prompt_addition(self) -> str:
        return self._addition


class FakePersonaManager:
    """Minimal stand-in for llmcore's PersonaManager."""

    def __init__(self, personas: list[FakePersona]):
        self._personas = {p.id: p for p in personas}

    def get_persona(self, persona_id: str):
        return self._personas.get(persona_id)

    def list_personas(self):
        return list(self._personas.values())

    def apply_persona_to_prompt(self, base_prompt: str, persona: FakePersona) -> str:
        addition = persona.get_system_prompt_addition()
        if not addition:
            return base_prompt
        return f"{addition}\n\n{base_prompt}"


BUILTINS = [
    FakePersona("assistant", "Balanced helper", "Be helpful and concise."),
    FakePersona("developer", "Software developer", "Follow best practices."),
]


def cfg(personas: dict | None = None, default: str = "") -> dict:
    wairu: dict = {"persona": {"default": default}}
    if personas is not None:
        wairu["personas"] = personas
    return {"wairu": wairu}


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


class TestProfileParsing:
    def test_parses_all_fields(self):
        profile = parse_persona_profile(
            "reviewer",
            {
                "description": "Careful reviewer",
                "system_prompt": "Review carefully.",
                "tier": "capable",
                "tool_allow": ["read_file_lines", "grep"],
                "llmcore_persona": "developer",
            },
        )
        assert profile == PersonaProfile(
            name="reviewer",
            description="Careful reviewer",
            system_prompt="Review carefully.",
            grimoire_spell=None,
            tier="capable",
            tool_allow=["read_file_lines", "grep"],
            llmcore_persona="developer",
        )

    def test_unknown_tier_is_dropped(self):
        profile = parse_persona_profile("x", {"tier": "turbo"})
        assert profile.tier is None

    def test_tool_allow_string_is_split(self):
        profile = parse_persona_profile("x", {"tool_allow": "read_file_lines, grep glob"})
        assert profile.tool_allow == ["read_file_lines", "grep", "glob"]

    def test_tool_allow_absent_means_all(self):
        assert parse_persona_profile("x", {}).tool_allow is None

    def test_tool_allow_empty_list_means_deny_all(self):
        assert parse_persona_profile("x", {"tool_allow": []}).tool_allow == []

    def test_non_table_section_raises(self):
        with pytest.raises(PersonaError):
            parse_persona_profile("x", "not-a-table")

    def test_load_profiles_skips_non_table_entries(self):
        profiles = load_persona_profiles(
            cfg({"good": {"description": "ok"}, "bad": "nope"})
        )
        assert set(profiles) == {"good"}

    def test_default_persona_name(self):
        assert default_persona_name(cfg(default="reviewer")) == "reviewer"
        assert default_persona_name(cfg()) == ""
        assert default_persona_name({}) == ""


# ---------------------------------------------------------------------------
# Resolution order
# ---------------------------------------------------------------------------


class TestResolutionOrder:
    def test_config_profile_wins_over_builtin(self):
        manager = FakePersonaManager(BUILTINS)
        # "developer" exists both as a config profile and a builtin.
        config = cfg({"developer": {"description": "wairu-defined", "tier": "fast"}})
        profile = resolve_persona("developer", config, persona_manager=manager)
        assert profile.description == "wairu-defined"
        assert profile.tier == "fast"
        assert profile.llmcore_persona is None  # config profile, not the builtin

    def test_builtin_fallback_with_mock(self):
        manager = FakePersonaManager(BUILTINS)
        profile = resolve_persona("developer", cfg(), persona_manager=manager)
        assert profile.name == "developer"
        assert profile.llmcore_persona == "developer"
        assert "best practices" in (profile.system_prompt or "")

    def test_unknown_persona_raises_with_available_list(self):
        manager = FakePersonaManager(BUILTINS)
        config = cfg({"reviewer": {"description": "r"}})
        with pytest.raises(PersonaError) as exc_info:
            resolve_persona("ghost", config, persona_manager=manager)
        err = exc_info.value
        assert err.persona_name == "ghost"
        # Config profiles first, then builtins.
        assert "reviewer" in err.available
        assert "assistant" in err.available
        assert "developer" in err.available

    def test_blank_name_raises(self):
        with pytest.raises(PersonaError):
            resolve_persona("   ", cfg(), persona_manager=FakePersonaManager(BUILTINS))

    def test_no_manager_and_no_profile_raises(self):
        # persona_manager explicitly None-yielding: builtins unavailable.
        with pytest.raises(PersonaError):
            resolve_persona("developer", cfg(), persona_manager=_NoManager())

    def test_list_available_config_then_builtins(self):
        manager = FakePersonaManager(BUILTINS)
        config = cfg({"reviewer": {}, "developer": {}})
        names = list_available_personas(config, persona_manager=manager)
        assert names[:2] == ["reviewer", "developer"]  # config order preserved
        assert "assistant" in names
        # "developer" defined in config must not be duplicated by the builtin.
        assert names.count("developer") == 1


class _NoManager:
    """A manager whose lookups all miss (stands in for llmcore-absent)."""

    def get_persona(self, persona_id: str):
        return None

    def list_personas(self):
        return []


# ---------------------------------------------------------------------------
# Builtin wrapping
# ---------------------------------------------------------------------------


class TestBuiltinWrapping:
    def test_wraps_apply_persona_to_prompt(self):
        manager = FakePersonaManager(BUILTINS)
        persona = manager.get_persona("assistant")
        profile = profile_from_builtin(persona, persona_manager=manager)
        assert profile.system_prompt == "Be helpful and concise."
        assert profile.llmcore_persona == "assistant"
        assert profile.description == "Balanced helper"

    def test_falls_back_to_addition_without_manager(self):
        persona = FakePersona("analyst", "Analyst", "Analyze data.")
        profile = profile_from_builtin(persona)
        assert profile.system_prompt == "Analyze data."


# ---------------------------------------------------------------------------
# Prompt overlay
# ---------------------------------------------------------------------------


class FakeConjured:
    def __init__(self, text: str):
        self._text = text

    def to_messages(self, fmt: str = "openai"):
        return [{"role": "SYSTEM", "content": self._text}]


class FakeGrimoire:
    def __init__(self, spells: dict[str, str]):
        self._spells = spells

    def conjure_spell(self, spell_id: str, variables=None):
        if spell_id not in self._spells:
            raise KeyError(spell_id)
        return FakeConjured(self._spells[spell_id])


class TestPromptOverlay:
    def test_system_prompt_overlay(self):
        profile = PersonaProfile(name="rev", system_prompt="Be careful.")
        section = render_persona_prompt_section(profile)
        assert "--- Persona: rev ---" in section
        assert "Be careful." in section

    def test_empty_profile_yields_nothing(self):
        assert render_persona_prompt_section(PersonaProfile(name="x")) == ""

    def test_grimoire_spell_rendered_when_enabled(self):
        profile = PersonaProfile(name="rev", grimoire_spell="personas/reviewer")
        grimoire = FakeGrimoire({"personas/reviewer": "You review code."})
        section = render_persona_prompt_section(profile, grimoire=grimoire)
        assert "You review code." in section

    def test_grimoire_degrades_to_system_prompt_when_disabled(self):
        profile = PersonaProfile(
            name="rev",
            system_prompt="fallback prompt",
            grimoire_spell="personas/reviewer",
        )
        section = render_persona_prompt_section(profile, grimoire=None)
        assert "fallback prompt" in section

    def test_grimoire_render_failure_degrades_to_system_prompt(self):
        profile = PersonaProfile(
            name="rev",
            system_prompt="fallback prompt",
            grimoire_spell="missing/spell",
        )
        grimoire = FakeGrimoire({})  # spell not present → conjure raises
        section = render_persona_prompt_section(profile, grimoire=grimoire)
        assert "fallback prompt" in section
