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
