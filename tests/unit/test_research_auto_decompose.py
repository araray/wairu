# tests/unit/test_research_auto_decompose.py
"""
Unit tests for the auto_decompose flag threading (research → GoalManager).

- research_command sets auto_decompose = (depth in medium/deep) and forwards it.
- AutonomousSession._init_goal_manager passes self.auto_decompose to
  GoalManager.set_primary_goal.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

import wairu.cli.commands.research as research_mod
from wairu.sessions.manager import AutonomousSession


@pytest.mark.parametrize(
    "depth,expected",
    [("deep", True), ("medium", True), ("shallow", False)],
)
def test_research_command_sets_auto_decompose(monkeypatch, depth, expected):
    """research_command forwards auto_decompose based on depth."""
    captured: dict = {}

    def fake_fly(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(research_mod, "fly_command", fake_fly)

    research_mod.research_command("some topic", depth=depth)

    assert captured["auto_decompose"] is expected


def test_research_command_activates_research_preset(monkeypatch):
    """research_command forwards research=True so the F9 preset activates."""
    captured: dict = {}

    monkeypatch.setattr(research_mod, "fly_command", lambda **kwargs: captured.update(kwargs))
    research_mod.research_command("some topic")

    assert captured["research"] is True


@pytest.mark.asyncio
async def test_init_goal_manager_leaves_decomposition_to_fly(monkeypatch, tmp_path):
    """Goal storage starts without issuing an unmanaged model request."""
    session = AutonomousSession.__new__(AutonomousSession)
    session.goal = "research quantum error correction"
    session.auto_decompose = True
    session._llmcore = MagicMock()
    session._goal_manager = None
    session._goal_store_path = None
    session._manager = MagicMock()
    session._manager._data_dir = tmp_path
    session._runtime_config = {}
    session._grimoire_prompt_registry = None

    gm = MagicMock()
    gm.initialize = AsyncMock()
    gm.set_primary_goal = AsyncMock()
    monkeypatch.setattr("llmcore.autonomous.goals.GoalManager", MagicMock(return_value=gm))
    monkeypatch.setattr("llmcore.autonomous.goals.GoalStore", MagicMock())

    await session._init_goal_manager()

    gm.set_primary_goal.assert_awaited_once()
    assert gm.set_primary_goal.await_args.kwargs.get("auto_decompose") is False


@pytest.mark.asyncio
async def test_init_goal_manager_default_no_decompose(monkeypatch, tmp_path):
    """Default (fly) path keeps auto_decompose False."""
    session = AutonomousSession.__new__(AutonomousSession)
    session.goal = "build a thing"
    session.auto_decompose = False
    session._llmcore = MagicMock()
    session._goal_manager = None
    session._goal_store_path = None
    session._manager = MagicMock()
    session._manager._data_dir = tmp_path
    session._runtime_config = {}
    session._grimoire_prompt_registry = None

    gm = MagicMock()
    gm.initialize = AsyncMock()
    gm.set_primary_goal = AsyncMock()
    monkeypatch.setattr("llmcore.autonomous.goals.GoalManager", MagicMock(return_value=gm))
    monkeypatch.setattr("llmcore.autonomous.goals.GoalStore", MagicMock())

    await session._init_goal_manager()

    assert gm.set_primary_goal.await_args.kwargs.get("auto_decompose") is False
