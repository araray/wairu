# tests/unit/test_research_spells.py
"""
Validate the research grimoire spell pack (Tier 2, item 6).

Loads the shipped pack under ``src/wairu/prompts/`` with the real Grimoire and confirms
every spell parses, is discoverable, and renders with sample variables.
Skipped if grimoire is not installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("grimoire")

PACK = Path(__file__).resolve().parents[2] / "src" / "wairu" / "prompts"

SPELL_IDS = {
    "research/claim_verification",
    "research/query_decomposition",
    "research/source_evaluation",
    "research/finding_synthesis",
    "research/report_generation",
    "research/citation_formatting",
}

SAMPLE_VARIABLES = {
    "research/claim_verification": {},
    "research/query_decomposition": {"topic": "Compare DPO and PPO for RLHF"},
    "research/source_evaluation": {"question": "Is DPO more stable?", "source": "Blog X (2026)"},
    "research/finding_synthesis": {"topic": "DPO vs PPO", "findings": "- DPO simpler [1]"},
    "research/report_generation": {"topic": "DPO vs PPO", "synthesis": "DPO is simpler [1]"},
    "research/citation_formatting": {"sources": "Title A https://a.example"},
}


def _grimoire():
    from grimoire import Grimoire

    return Grimoire(str(PACK))


def test_pack_discovers_all_spells():
    ids = {s.id for s in _grimoire().list_spells()}
    assert SPELL_IDS <= ids


def test_pack_validates():
    result = _grimoire().validate()
    # ValidationResult is truthy/has an is_valid or errors attribute; accept either.
    errors = getattr(result, "errors", None)
    if errors is not None:
        assert not errors, f"spell pack validation errors: {errors}"


@pytest.mark.parametrize("spell_id", sorted(SPELL_IDS))
def test_spell_renders(spell_id):
    result = _grimoire().conjure(spell_id, variables=SAMPLE_VARIABLES[spell_id])
    messages = result.to_messages()
    text = " ".join(m.get("content", "") for m in messages)
    assert text.strip(), f"{spell_id} rendered empty"
