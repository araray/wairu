# tests/unit/test_working_memory.py
"""
Unit tests for the working-memory feature (Tier 2, items 5 + 8):

- WorkingMemoryContextSource.get_context formatting.
- AutonomousSession._register_working_memory_source gating.
- AutonomousSession._accumulate_working_memory accumulation.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from wairu.sessions.manager import AutonomousSession
from wairu.sessions.working_memory_source import WorkingMemoryContextSource

# --------------------------------------------------------------------------
# WorkingMemoryContextSource
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_source_formats_populated_memory():
    src = WorkingMemoryContextSource(
        lambda: {"findings": ["a", "b"], "iterations_completed": 2}
    )
    chunk = await src.get_context()
    assert chunk.source == "working_memory"
    assert "Working Memory" in chunk.content
    assert "findings" in chunk.content
    assert "- a" in chunk.content
    assert chunk.priority == 85
    assert chunk.tokens == len(chunk.content) // 4


@pytest.mark.asyncio
async def test_source_empty_memory_yields_empty_chunk():
    src = WorkingMemoryContextSource(lambda: {})
    chunk = await src.get_context()
    assert chunk.content == ""
    assert chunk.tokens == 0


@pytest.mark.asyncio
async def test_source_handles_none_and_errors():
    assert (await WorkingMemoryContextSource(lambda: None).get_context()).content == ""

    def _boom():
        raise RuntimeError("no state")

    # Must not raise — synthesis should never break.
    chunk = await WorkingMemoryContextSource(_boom).get_context()
    assert chunk.content == ""


# --------------------------------------------------------------------------
# _register_working_memory_source
# --------------------------------------------------------------------------


def test_register_source_with_enhanced_state():
    from llmcore.agents.cognitive.models import EnhancedAgentState

    session = AutonomousSession.__new__(AutonomousSession)
    session._context_synthesizer = MagicMock()
    session._agent_state = EnhancedAgentState(goal="g")

    session._register_working_memory_source()

    call = session._context_synthesizer.add_source.call_args
    assert call is not None
    assert call.args[0] == "working_memory"
    assert call.kwargs.get("priority") == 85


def test_register_source_skips_base_state():
    session = AutonomousSession.__new__(AutonomousSession)
    session._context_synthesizer = MagicMock()
    session._agent_state = MagicMock(spec=[])  # no working_memory attribute

    session._register_working_memory_source()

    session._context_synthesizer.add_source.assert_not_called()


# --------------------------------------------------------------------------
# _accumulate_working_memory
# --------------------------------------------------------------------------


def test_accumulate_populates_enhanced_state():
    from llmcore.agents.cognitive.models import EnhancedAgentState

    session = AutonomousSession.__new__(AutonomousSession)
    session._iteration = 1
    session._agent_state = EnhancedAgentState(goal="g")

    session._accumulate_working_memory(
        {"response": "found X", "tools_executed": [{"tool_name": "web_search"}]}
    )

    state = session._agent_state
    assert state.get_working_memory("iterations_completed") == 1
    assert any("found X" in f for f in state.get_working_memory("findings"))
    assert "web_search" in state.get_working_memory("tools_used")


def test_accumulate_noop_on_base_state():
    session = AutonomousSession.__new__(AutonomousSession)
    session._iteration = 1
    session._agent_state = MagicMock(spec=[])  # no set_working_memory

    # Must not raise.
    session._accumulate_working_memory({"response": "x"})


# --------------------------------------------------------------------------
# F9: structured research state accumulation
# --------------------------------------------------------------------------


def _research_session():
    from llmcore.agents.cognitive.models import EnhancedAgentState

    session = AutonomousSession.__new__(AutonomousSession)
    session._iteration = 1
    session._agent_state = EnhancedAgentState(goal="g")
    session._research_mode = True
    return session


def test_research_mode_extracts_and_dedups_sources():
    session = _research_session()
    web_search_result = {
        "results": [
            {"title": "A", "url": "http://a.com/1?utm_source=x", "snippet": "sa"},
            {"title": "B", "url": "http://b.com/2", "snippet": "sb"},
        ]
    }
    session._accumulate_working_memory(
        {
            "response": "found things",
            "tools_executed": [{"tool_name": "web_search", "result": web_search_result}],
        }
    )
    state = session._agent_state
    sources = state.get_working_memory("sources")
    assert [s["url"] for s in sources] == ["http://a.com/1", "http://b.com/2"]
    # Typed keys are initialized.
    assert state.get_working_memory("open_questions") == []
    assert state.get_working_memory("sub_queries") == []
    assert state.get_working_memory("synthesis_draft") == ""

    # A second iteration re-encountering a.com (trailing slash) must NOT re-add.
    session._iteration = 2
    session._accumulate_working_memory(
        {
            "response": "more",
            "tools_executed": [
                {"tool_name": "web_fetch", "result": {"status": "success", "url": "http://a.com/1/"}}
            ],
        }
    )
    sources = session._agent_state.get_working_memory("sources")
    assert [s["url"] for s in sources] == ["http://a.com/1", "http://b.com/2"]
    # ...but the re-fetch upgrades the fetched flag.
    assert sources[0]["fetched"] is True


def test_non_research_mode_does_not_add_sources():
    from llmcore.agents.cognitive.models import EnhancedAgentState

    session = AutonomousSession.__new__(AutonomousSession)
    session._iteration = 1
    session._agent_state = EnhancedAgentState(goal="g")
    session._research_mode = False

    session._accumulate_working_memory(
        {
            "response": "x",
            "tools_executed": [
                {"tool_name": "web_search", "result": {"results": [{"url": "http://a.com"}]}}
            ],
        }
    )
    # No structured 'sources' key when research mode is off.
    assert session._agent_state.get_working_memory("sources", None) is None


def test_accumulate_missing_research_mode_attr_defaults_off():
    """A session built via __new__ without _research_mode set must not crash."""
    from llmcore.agents.cognitive.models import EnhancedAgentState

    session = AutonomousSession.__new__(AutonomousSession)
    session._iteration = 1
    session._agent_state = EnhancedAgentState(goal="g")
    # deliberately do NOT set _research_mode
    session._accumulate_working_memory({"response": "x", "tools_executed": []})
    assert session._agent_state.get_working_memory("sources", None) is None


# --------------------------------------------------------------------------
# F9: _resolve_research_mode gating
# --------------------------------------------------------------------------


def test_resolve_research_mode_from_preset_flag():
    session = AutonomousSession.__new__(AutonomousSession)
    session._research_flag = True
    assert session._resolve_research_mode() is True


def test_resolve_research_mode_from_config():
    session = AutonomousSession.__new__(AutonomousSession)
    session._research_flag = False
    session._wairu_config_section = lambda name: {"enabled": True} if name == "research" else {}
    assert session._resolve_research_mode() is True


def test_resolve_research_mode_default_off():
    session = AutonomousSession.__new__(AutonomousSession)
    session._research_flag = False
    session._wairu_config_section = lambda name: {}
    assert session._resolve_research_mode() is False


# --------------------------------------------------------------------------
# F9: research-state injection seam
# --------------------------------------------------------------------------


def test_inject_research_state_into_plugins():
    from wairu.plugins.registry import inject_research_state_into_plugins

    plugin = MagicMock()
    registry = MagicMock()
    registry.get_enabled.return_value = [plugin]

    getter = lambda: []  # noqa: E731
    count = inject_research_state_into_plugins(registry, getter)
    assert count == 1
    plugin.set_research_state.assert_called_once_with(getter)


def test_inject_research_state_skips_plugins_without_hook():
    from wairu.plugins.registry import inject_research_state_into_plugins

    plugin = MagicMock(spec=[])  # no set_research_state
    registry = MagicMock()
    registry.get_enabled.return_value = [plugin]
    assert inject_research_state_into_plugins(registry, lambda: []) == 0


def test_inject_research_state_none_getter_noop():
    from wairu.plugins.registry import inject_research_state_into_plugins

    assert inject_research_state_into_plugins(MagicMock(), None) == 0


def test_inject_research_run_into_plugins():
    from wairu.plugins.registry import inject_research_run_into_plugins

    plugin = MagicMock()
    registry = MagicMock()
    registry.get_enabled.return_value = [plugin]

    count = inject_research_run_into_plugins(registry, "fly-1234")
    assert count == 1
    plugin.set_run_id.assert_called_once_with("fly-1234")


def test_inject_research_run_skips_plugins_without_hook():
    from wairu.plugins.registry import inject_research_run_into_plugins

    plugin = MagicMock(spec=[])  # no set_run_id
    registry = MagicMock()
    registry.get_enabled.return_value = [plugin]
    assert inject_research_run_into_plugins(registry, "fly-1234") == 0


def test_inject_research_run_blank_id_noop():
    from wairu.plugins.registry import inject_research_run_into_plugins

    assert inject_research_run_into_plugins(MagicMock(), "") == 0
