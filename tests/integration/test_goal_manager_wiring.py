# tests/integration/test_goal_manager_wiring.py
"""
Tests for GoalManager ↔ AutonomousSession API wiring.

Validates fixes for:
- A1: auto_decompose kwarg (was incorrectly `decompose`)
- A2: report_success kwarg (was incorrectly `result=`)
- A3: report_failure called on error phases
- A4: Goal initialization stays local while Fly owns model admission
- A5: Token count propagated to ResourceMonitor via result dict

All tests use mocks to isolate the wiring logic from real LLM/storage.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from wairu.sessions.manager import AutonomousSession, SessionManager

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_manager():
    """Create a mock SessionManager."""
    manager = MagicMock(spec=SessionManager)
    manager.config_path = None
    manager._data_dir = MagicMock()
    manager._data_dir.__truediv__ = MagicMock(return_value="/tmp/test_goals.json")
    manager.close = AsyncMock()
    return manager


@pytest.fixture
def session(mock_manager):
    """Create an AutonomousSession for testing."""
    return AutonomousSession(
        session_id="test-gm-001",
        goal="Implement the fibonacci function",
        provider="ollama",
        model="qwen3:4b",
        max_iterations=5,
        max_cost_usd=1.0,
        deadline=None,
        manager=mock_manager,
    )


@pytest.fixture
def mock_goal():
    """Create a mock Goal object."""
    goal = MagicMock()
    goal.id = "goal-abc-123"
    goal.description = "Implement the fibonacci function"
    goal.progress = 0.0
    goal.status = MagicMock()
    goal.status.value = "active"
    return goal


@pytest.fixture
def mock_goal_manager(mock_goal):
    """Create a mock GoalManager with standard behavior."""
    gm = AsyncMock()
    gm.initialize = AsyncMock()
    gm.set_primary_goal = AsyncMock(return_value=mock_goal)
    gm.get_active_goals = AsyncMock(return_value=[mock_goal])
    gm.get_next_actionable = AsyncMock(return_value=mock_goal)
    gm.report_success = AsyncMock()
    gm.report_failure = AsyncMock()
    return gm


# ---------------------------------------------------------------------------
# A1: auto_decompose kwarg fix
# ---------------------------------------------------------------------------


class TestAutoDecomposeKwarg:
    """Validate that set_primary_goal is called with auto_decompose, not decompose."""

    async def test_set_primary_goal_uses_auto_decompose(self, session, mock_goal_manager):
        """_init_goal_manager calls set_primary_goal(auto_decompose=False)."""
        mock_goal_store_cls = MagicMock()

        with (
            patch("wairu.sessions.manager.GoalManager", create=True) as mock_gm_cls,
            patch(
                "wairu.sessions.manager.GoalStore",
                create=True,
                new=mock_goal_store_cls,
            ),
        ):
            # Make the import work inside _init_goal_manager
            mock_gm_cls.return_value = mock_goal_manager

            # Directly call _init_goal_manager
            session._llmcore = MagicMock()  # Needed for llm_provider pass-through
            session._manager._data_dir = MagicMock()
            session._manager._data_dir.__truediv__ = MagicMock(return_value="/tmp/test.json")

            # Patch the import inside the method
            import sys

            mock_goals_module = MagicMock()
            mock_goals_module.GoalManager = mock_gm_cls
            mock_goals_module.GoalStore = mock_goal_store_cls
            sys.modules["llmcore.autonomous.goals"] = mock_goals_module

            try:
                await session._init_goal_manager()
            finally:
                del sys.modules["llmcore.autonomous.goals"]

            # Verify set_primary_goal was called with auto_decompose=False
            mock_goal_manager.set_primary_goal.assert_called_once()
            call_kwargs = mock_goal_manager.set_primary_goal.call_args
            # Positional arg is the goal text
            assert call_kwargs[0][0] == "Implement the fibonacci function"
            # Keyword arg is auto_decompose=False (NOT decompose=False)
            assert call_kwargs[1]["auto_decompose"] is False


# ---------------------------------------------------------------------------
# A2: report_success correct kwargs
# ---------------------------------------------------------------------------


class TestReportSuccessKwargs:
    """Validate report_success is called with progress_delta + notes, not result=."""

    async def test_goal_complete_reports_progress_1_0(self, session, mock_goal_manager, mock_goal):
        """On goal_complete=True, report_success(progress_delta=1.0, notes=...)."""
        session._goal_manager = mock_goal_manager

        result = {
            "phase": "think",
            "response": "Done! GOAL_COMPLETE",
            "goal_complete": True,
            "cost": 0.01,
            "tokens": 500,
        }
        await session._post_iteration(result)

        mock_goal_manager.report_success.assert_called_once_with(
            mock_goal.id,
            progress_delta=1.0,
            notes="Done! GOAL_COMPLETE",
        )

    async def test_normal_iteration_reports_incremental_progress(
        self, session, mock_goal_manager, mock_goal
    ):
        """On normal iteration, report_success(progress_delta=0.1, notes=...)."""
        session._goal_manager = mock_goal_manager
        session._iteration = 3

        result = {
            "phase": "think",
            "response": "Analyzing the problem...",
            "goal_complete": False,
            "cost": 0.005,
            "tokens": 300,
        }
        await session._post_iteration(result)

        mock_goal_manager.report_success.assert_called_once_with(
            mock_goal.id,
            progress_delta=0.1,
            notes="Iteration 3",
        )

    async def test_no_report_on_empty_response(self, session, mock_goal_manager):
        """No report_success when response is empty (and not goal_complete)."""
        session._goal_manager = mock_goal_manager

        result = {
            "phase": "think",
            "response": "",
            "goal_complete": False,
            "cost": 0.0,
            "tokens": 0,
        }
        await session._post_iteration(result)

        mock_goal_manager.report_success.assert_not_called()
        mock_goal_manager.report_failure.assert_not_called()


# ---------------------------------------------------------------------------
# A3: report_failure on error phases
# ---------------------------------------------------------------------------


class TestReportFailureOnError:
    """Validate report_failure is called when phase='error'."""

    async def test_error_phase_triggers_report_failure(self, session, mock_goal_manager, mock_goal):
        """Error iterations call report_failure with the escalation message."""
        session._goal_manager = mock_goal_manager

        result = {
            "phase": "error",
            "response": None,
            "goal_complete": False,
            "needs_escalation": True,
            "escalation_message": "Connection refused",
            "cost": 0.0,
            "tokens": 0,
        }
        await session._post_iteration(result)

        mock_goal_manager.report_failure.assert_called_once_with(
            mock_goal.id,
            reason="Connection refused",
        )
        # Should NOT call report_success
        mock_goal_manager.report_success.assert_not_called()

    async def test_error_with_empty_message_uses_fallback(
        self, session, mock_goal_manager, mock_goal
    ):
        """Error without escalation_message uses 'iteration error' fallback."""
        session._goal_manager = mock_goal_manager

        result = {
            "phase": "error",
            "response": None,
            "goal_complete": False,
            "cost": 0.0,
            "tokens": 0,
        }
        await session._post_iteration(result)

        mock_goal_manager.report_failure.assert_called_once_with(
            mock_goal.id,
            reason="iteration error",
        )


# ---------------------------------------------------------------------------
# A4: Fly owns model admission
# ---------------------------------------------------------------------------


class TestGoalInitialization:
    """Goal creation stays local while Fly admits its own planning calls."""

    @pytest.mark.parametrize("configured", [False, True])
    async def test_goal_manager_initializes_without_a_model(self, session, mock_goal_manager, monkeypatch, configured):
        import sys

        session._llmcore = MagicMock()
        session._grimoire_prompt_registry = MagicMock()
        runtime_config = {"autonomous": {"goals": {"auto_decompose": True}}} if configured else {}
        monkeypatch.setattr(session, "_load_runtime_config", lambda: runtime_config)
        mock_module = MagicMock()
        mock_module.GoalManager.return_value = mock_goal_manager
        mock_module.GoalManager.from_config.return_value = mock_goal_manager
        monkeypatch.setitem(sys.modules, "llmcore.autonomous.goals", mock_module)

        await session._init_goal_manager()

        factory = mock_module.GoalManager.from_config if configured else mock_module.GoalManager
        factory.assert_called_once()
        if configured:
            assert factory.call_args.args[0].auto_decompose is True
        assert factory.call_args.kwargs == {
            "storage": mock_module.GoalStore.return_value,
            "prompt_registry": session._grimoire_prompt_registry,
        }
        mock_goal_manager.initialize.assert_awaited_once()
        mock_goal_manager.set_primary_goal.assert_awaited_once_with(session.goal, auto_decompose=False)


# ---------------------------------------------------------------------------
# A5: Token count in result dict
# ---------------------------------------------------------------------------


class TestTokenCountPropagation:
    """Validate tokens are included in iteration result and passed to ResourceMonitor."""

    @pytest.fixture
    def session_with_llm(self, session):
        """Session with mocked LLMCore that returns token info."""
        mock_llm = AsyncMock()
        mock_llm.chat = AsyncMock(return_value="I'll implement fibonacci iteratively.")
        mock_llm.close = AsyncMock()

        # Mock context info with token counts
        mock_info = MagicMock()
        mock_info.prompt_tokens = 150
        mock_info.completion_tokens = 80
        mock_info.provider = "ollama"
        mock_info.model = "qwen3:4b"
        mock_llm.get_last_interaction_context_info = MagicMock(return_value=mock_info)

        # Mock estimate_cost for Ollama (no pricing)
        mock_estimate = MagicMock()
        mock_estimate.total_cost = 0.0
        mock_estimate.pricing_source = "unavailable"
        mock_llm.estimate_cost = MagicMock(return_value=mock_estimate)

        session._llmcore = mock_llm
        return session

    async def test_result_contains_token_count(self, session_with_llm):
        """run_iteration result dict includes 'tokens' key."""
        result = await session_with_llm.run_iteration()

        assert "tokens" in result
        assert result["tokens"] == 230  # 150 + 80

    async def test_error_result_has_zero_tokens(self, session):
        """Error result dict includes tokens=0."""
        mock_llm = AsyncMock()
        mock_llm.chat = AsyncMock(side_effect=RuntimeError("Connection refused"))
        mock_llm.close = AsyncMock()
        session._llmcore = mock_llm

        result = await session.run_iteration()

        assert result["tokens"] == 0

    async def test_tokens_passed_to_resource_monitor(self, session_with_llm):
        """ResourceMonitor.record_usage receives token count."""
        mock_monitor = MagicMock()
        mock_monitor.can_proceed = MagicMock(return_value=True)
        mock_monitor.should_throttle = MagicMock(return_value=False)
        mock_monitor.record_usage = MagicMock()
        session_with_llm._resource_monitor = mock_monitor

        await session_with_llm.run_iteration()

        mock_monitor.record_usage.assert_called_once_with(
            tokens=230,
            cost_usd=0.0,
        )

    async def test_tokens_zero_when_no_info(self, session):
        """Token count is 0 when context info is None."""
        mock_llm = AsyncMock()
        mock_llm.chat = AsyncMock(return_value="response")
        mock_llm.get_last_interaction_context_info = MagicMock(return_value=None)
        mock_llm.close = AsyncMock()
        session._llmcore = mock_llm

        result = await session.run_iteration()

        assert result["tokens"] == 0


# ---------------------------------------------------------------------------
# Integration: GoalManager + ResourceMonitor + RecentSource together
# ---------------------------------------------------------------------------


class TestPostIterationIntegration:
    """Test that _post_iteration updates all infrastructure components."""

    async def test_all_components_updated_on_success(self, session, mock_goal_manager, mock_goal):
        """Success iteration updates GoalManager, ResourceMonitor, and RecentSource."""
        session._goal_manager = mock_goal_manager
        session._iteration = 2

        mock_monitor = MagicMock()
        mock_monitor.record_usage = MagicMock()
        session._resource_monitor = mock_monitor

        mock_recent = MagicMock()
        mock_recent.add_turn = MagicMock()
        session._recent_source = mock_recent

        result = {
            "phase": "think",
            "response": "Step 2 complete",
            "goal_complete": False,
            "cost": 0.003,
            "tokens": 400,
        }
        await session._post_iteration(result)

        # RecentSource got 2 turns (user + assistant)
        assert mock_recent.add_turn.call_count == 2

        # ResourceMonitor got tokens + cost
        mock_monitor.record_usage.assert_called_once_with(tokens=400, cost_usd=0.003)

        # GoalManager got incremental progress
        mock_goal_manager.report_success.assert_called_once_with(
            mock_goal.id,
            progress_delta=0.1,
            notes="Iteration 2",
        )

    async def test_components_survive_individual_failures(self, session, mock_goal_manager):
        """If one component fails, others still get updated."""
        session._goal_manager = mock_goal_manager
        mock_goal_manager.get_active_goals = AsyncMock(side_effect=RuntimeError("DB error"))

        mock_monitor = MagicMock()
        mock_monitor.record_usage = MagicMock()
        session._resource_monitor = mock_monitor

        mock_recent = MagicMock()
        mock_recent.add_turn = MagicMock()
        session._recent_source = mock_recent

        result = {
            "phase": "think",
            "response": "Some progress",
            "goal_complete": False,
            "cost": 0.001,
            "tokens": 100,
        }

        # Should not raise
        await session._post_iteration(result)

        # ResourceMonitor and RecentSource still got called despite GoalManager failure
        mock_monitor.record_usage.assert_called_once()
        assert mock_recent.add_turn.call_count == 2
