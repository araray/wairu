# tests/e2e/test_fly_lifecycle.py
"""
Tests for fly.py autonomous mode lifecycle.

Validates:
- Signal handlers are saved/restored so Ctrl+C works after loop exits
- Autonomous session is properly closed (LLMCore connections released)
- Session cleanup happens even on dry-run and on exceptions
"""

import os
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from wairu.cli.commands.fly import _run_autonomous


@pytest.fixture(autouse=True)
def isolated_fly_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for area in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{area}_HOME", str(tmp_path / area.lower()))


@pytest.fixture
def mock_session():
    """Create a mock AutonomousSession with AsyncMock methods."""
    session = MagicMock()
    session.session_id = "test-fly-session"
    session.goal = "Test goal"
    session.execution_engine = "lite"
    session.provider = None
    session.model = None
    session._llmcore.config = {"providers": {"fixture": {"type": "openai"}}}
    session._llmcore.get_provider.return_value = SimpleNamespace(default_model="fixture-model")
    session._llmcore._provider_manager.configured_name.return_value = "fixture"
    session._darwin_model_checkpoint_available = True
    session.close = AsyncMock()
    session.finish_research_corpus = AsyncMock()
    session.get_plan = AsyncMock(return_value=[{"description": "Step 1"}])
    session.run_iteration = AsyncMock(
        return_value={
            "iteration": 1,
            "goal_complete": True,
            "needs_escalation": False,
            "cost": 0.001,
            "phase": "think",
        }
    )
    return session


@pytest.fixture
def mock_session_manager(mock_session):
    """Create a mock SessionManager that returns mock_session."""
    manager = MagicMock()

    async def create_session(*, before_work=None, **kwargs):
        if kwargs.get("session_id") is not None:
            mock_session.session_id = kwargs["session_id"]
        if before_work is not None:
            await before_work(mock_session)
        return mock_session

    manager.create_autonomous_session = AsyncMock(side_effect=create_session)
    manager.close = AsyncMock()
    return manager


class TestSessionCleanup:
    """Verify autonomous session and manager are properly closed."""

    @pytest.mark.asyncio
    async def test_session_closed_on_completion(self, mock_session, mock_session_manager):
        """Session.close() must be called after normal completion."""
        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=1,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
            )

        mock_session.close.assert_awaited_once()
        mock_session_manager.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_failed_admission_closes_the_partial_session_before_planning(self, tmp_path):
        from wairu.sessions.manager import AutonomousSession, SessionManager

        manager = SessionManager(data_dir=tmp_path)
        admit = AsyncMock(side_effect=PermissionError("Checkpoint is not writable"))
        with (
            patch.object(AutonomousSession, "_init_grimoire", new_callable=AsyncMock),
            patch.object(AutonomousSession, "_init_llmcore", new_callable=AsyncMock),
            patch.object(AutonomousSession, "_init_goal_manager", new_callable=AsyncMock) as plan,
            patch.object(AutonomousSession, "close", new_callable=AsyncMock) as close,
            pytest.raises(PermissionError, match="Checkpoint is not writable"),
        ):
            await manager.create_autonomous_session("Research the fixture", before_work=admit)

        admit.assert_awaited_once()
        plan.assert_not_awaited()
        close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_research_receipt_is_linked_before_the_session_closes(
        self, mock_session, mock_session_manager, tmp_path,
    ):
        from wairu.sessions.research_receipt import verify_research_receipt

        receipt = tmp_path / "evidence.json"
        report = tmp_path / "report.md"
        mock_session.get_research_state.return_value = {"goal": "Research topic"}

        async def close():
            checked = verify_research_receipt(receipt)
            assert checked["receipt_verified"]
            assert checked["sha256"] in report.read_text()

        mock_session.close.side_effect = close
        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=1,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
                research=True,
                final_output_path=report,
                evidence_output=receipt,
            )
        mock_session.set_research_evidence_observer.assert_called_once()
        mock_session.close.assert_awaited_once()
        mock_session_manager.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_darwin_engine_skips_wairu_solver(self, mock_session, mock_session_manager):
        """Darwin engine results are not overridden by the Wairu solver."""
        mock_session.execution_engine = "darwin"
        mock_session.run_iteration = AsyncMock(
            return_value={
                "iteration": 1,
                "goal_complete": True,
                "needs_escalation": False,
                "cost": 0.0,
                "phase": "darwin",
                "response": "done",
                "pricing_available": False,
            }
        )

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=5,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
                engine="darwin",
            )

        assert mock_session.run_iteration.await_count == 1
        assert (
            mock_session_manager.create_autonomous_session.call_args.kwargs["execution_engine"]
            == "darwin"
        )

    @pytest.mark.asyncio
    async def test_warm_up_config_passed_to_session(self, mock_session, mock_session_manager):
        """Config-driven warm-up is passed into autonomous session creation."""
        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=1,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
                early_config={"wairu": {"autonomous": {"warm_up": True}}},
            )

        assert mock_session_manager.create_autonomous_session.call_args.kwargs["warm_up"] is True

    @pytest.mark.asyncio
    async def test_warm_up_cli_override_can_disable_config(
        self,
        mock_session,
        mock_session_manager,
    ):
        """Explicit --no-warm-up wins over warm_up=true in config."""
        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=1,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
                warm_up=False,
                early_config={"wairu": {"autonomous": {"warm_up": True}}},
            )

        assert mock_session_manager.create_autonomous_session.call_args.kwargs["warm_up"] is False

    @pytest.mark.asyncio
    async def test_resume_restores_state_and_continues_from_checkpoint(
        self,
        tmp_path,
        mock_session,
        mock_session_manager,
    ):
        """--resume restores session id, counters, engine, and Darwin state."""
        from wairu.config import fly_checkpoint_paths
        from wairu.sessions.darwin_effects import save_fly_checkpoint
        from wairu.sessions.fly_checkpoint import read_fly_checkpoint

        mock_session.execution_engine = "darwin"
        mock_session._iteration = 0
        mock_session._total_cost = 0.0
        mock_session._agent_state = None
        mock_session.run_iteration = AsyncMock(
            return_value={
                "iteration": 3,
                "goal_complete": True,
                "needs_escalation": False,
                "cost": 0.0,
                "phase": "darwin",
                "response": "done",
                "pricing_available": False,
                "engine": "darwin",
            }
        )
        checkpoint, _ = fly_checkpoint_paths(None, tmp_path.resolve())
        save_fly_checkpoint(checkpoint, {
            "session_id": "resume-session",
            "iteration": 2,
            "phase": "think",
            "total_cost_usd": 0.25,
            "extra": {
                "execution_engine": "darwin",
                "darwin_state": {
                    "resume_snapshot": {
                        "schema_version": "llmcore.enhanced_agent_state.v1",
                        "session_id": "fly-resume-session",
                        "goal": "test",
                        "plan": ["continue"],
                        "plan_steps_status": ["pending"],
                        "current_plan_step_index": 0,
                    }
                },
            },
        })
        snapshots = []

        def record(path, snapshot, **options):
            save_fly_checkpoint(path, snapshot, **options)
            snapshots.append(read_fly_checkpoint(path))

        with (
            patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager),
            patch("wairu.sessions.darwin_effects.save_fly_checkpoint", side_effect=record),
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
                resume=True,
            )

        create_kwargs = mock_session_manager.create_autonomous_session.await_args.kwargs
        assert create_kwargs["execution_engine"] == "darwin"
        assert create_kwargs["session_id"] == "resume-session"
        assert mock_session.session_id == "resume-session"
        assert mock_session._iteration == 2
        assert mock_session._total_cost == 0.25
        assert mock_session._agent_state.session_id == "fly-resume-session"
        assert snapshots[0]["extra"]["darwin_route"]["model"] == "fixture-model"
        phases = [snapshot["phase"] for snapshot in snapshots]
        assert set(phases[:-3]) == {"think"}
        assert phases[-3:] == ["resumed", "iteration_start", "completion_ready"]
        completion = snapshots[-1]
        assert completion["iteration"] == 3
        assert completion["extra"]["darwin_completion"]["answer"] == "done"
        assert not checkpoint.exists()

    @pytest.mark.asyncio
    async def test_session_closed_on_dry_run(self, mock_session, mock_session_manager):
        """Session.close() must be called even for dry-run."""
        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=1,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=True,
            )

        mock_session.close.assert_awaited_once()
        mock_session_manager.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_session_closed_on_iteration_error(self, mock_session, mock_session_manager):
        """Session.close() must be called even when iteration raises."""
        mock_session.run_iteration = AsyncMock(side_effect=RuntimeError("LLM failed"))

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            with pytest.raises(RuntimeError, match="LLM failed"):
                await _run_autonomous(
                    goal="test",
                    config=None,
                    provider=None,
                    model=None,
                    max_iterations=3,
                    max_hours=1.0,
                    max_cost=10.0,
                    dry_run=False,
                )

        # Cleanup still happened
        mock_session.close.assert_awaited_once()
        mock_session_manager.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_manager_closed_when_session_creation_fails(self, mock_session_manager):
        """Manager.close() called even when session creation fails."""
        mock_session_manager.create_autonomous_session = AsyncMock(
            side_effect=RuntimeError("Config error")
        )

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            with pytest.raises(RuntimeError, match="Config error"):
                await _run_autonomous(
                    goal="test",
                    config=None,
                    provider=None,
                    model=None,
                    max_iterations=1,
                    max_hours=1.0,
                    max_cost=10.0,
                    dry_run=False,
                )

        # Session was never created, so no session.close(), but manager cleanup runs
        mock_session_manager.close.assert_awaited_once()


class TestSignalHandlerRestoration:
    """Verify SIGINT/SIGTERM handlers are restored after the loop."""

    @pytest.mark.asyncio
    async def test_sigint_restored_after_normal_run(self, mock_session, mock_session_manager):
        """SIGINT handler must be restored so Ctrl+C works after the loop."""
        original_handler = signal.getsignal(signal.SIGINT)

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=1,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
            )

        restored_handler = signal.getsignal(signal.SIGINT)
        assert restored_handler is original_handler, (
            "SIGINT handler was not restored — process would hang on Ctrl+C"
        )

    @pytest.mark.asyncio
    async def test_sigterm_restored_after_normal_run(self, mock_session, mock_session_manager):
        """SIGTERM handler must be restored after the loop."""
        original_handler = signal.getsignal(signal.SIGTERM)

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=1,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
            )

        restored_handler = signal.getsignal(signal.SIGTERM)
        assert restored_handler is original_handler, "SIGTERM handler was not restored"

    @pytest.mark.asyncio
    async def test_double_ctrlc_raises_keyboard_interrupt(
        self,
        mock_session,
        mock_session_manager,
    ):
        """Second Ctrl+C must raise KeyboardInterrupt to force exit."""
        # Make iteration slow enough to send two signals
        call_count = 0

        async def slow_iteration(**kwargs):
            nonlocal call_count
            call_count += 1
            # On first call, simulate two rapid SIGINTs
            if call_count == 1:
                os.kill(os.getpid(), signal.SIGINT)  # First: sets flag
                os.kill(os.getpid(), signal.SIGINT)  # Second: raises
            return {
                "goal_complete": False,
                "needs_escalation": False,
                "cost": 0.0,
                "phase": "think",
            }

        mock_session.run_iteration = AsyncMock(side_effect=slow_iteration)

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            with pytest.raises(KeyboardInterrupt):
                await _run_autonomous(
                    goal="test",
                    config=None,
                    provider=None,
                    model=None,
                    max_iterations=10,
                    max_hours=1.0,
                    max_cost=10.0,
                    dry_run=False,
                )


class TestGoalCompletionStopsLoop:
    """Verify that goal_complete=True stops iteration."""

    @pytest.mark.asyncio
    async def test_stops_on_goal_complete(self, mock_session, mock_session_manager):
        """Loop should stop immediately when goal_complete is True."""
        call_count = 0

        async def iteration_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            return {
                "iteration": call_count,
                "goal_complete": call_count >= 2,
                "needs_escalation": False,
                "cost": 0.001,
                "phase": "think",
            }

        mock_session.run_iteration = AsyncMock(side_effect=iteration_side_effect)

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=10,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
            )

        # The mock returns no "response" key, so the first non-complete
        # iteration is treated as an error (no step advance).  Subsequent
        # iterations send goal_complete=True, but the solver overrides it
        # until plan progress reaches the 25% threshold.  With a 7-step
        # default plan, two overrides are needed (0% → 14% → 29%):
        #   1 (no complete, error) + 2 (overridden) + 1 (accepted) = 4
        assert call_count == 4

    @pytest.mark.asyncio
    async def test_stops_on_max_iterations(self, mock_session, mock_session_manager):
        """Loop should stop when max_iterations is reached."""
        mock_session.run_iteration = AsyncMock(
            return_value={
                "iteration": 1,
                "goal_complete": False,
                "needs_escalation": False,
                "cost": 0.001,
                "phase": "think",
            }
        )

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=3,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
            )

        assert mock_session.run_iteration.await_count == 3


class TestEscalationHandling:
    """Verify escalation pauses progress and allows user input."""

    @pytest.mark.asyncio
    async def test_escalation_user_continues(self, mock_session, mock_session_manager):
        """User typing 'y' at escalation prompt should continue the loop."""
        call_count = 0

        async def iteration_with_escalation(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {
                    "goal_complete": False,
                    "needs_escalation": True,
                    "escalation_message": "Need help",
                    "cost": 0.001,
                    "phase": "think",
                }
            return {
                "goal_complete": True,
                "needs_escalation": False,
                "cost": 0.001,
                "phase": "think",
            }

        mock_session.run_iteration = AsyncMock(side_effect=iteration_with_escalation)

        with (
            patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager),
            patch("wairu.cli.commands.fly.console.input", return_value="y"),
        ):
            await _run_autonomous(
                goal="test",
                config=None,
                provider=None,
                model=None,
                max_iterations=5,
                max_hours=1.0,
                max_cost=10.0,
                dry_run=False,
            )

        # Iteration 1: escalation (no advance). Iterations 2-3:
        # goal_complete overridden at 0% and 14% (7-step plan needs
        # 2 overrides to reach 25% threshold).
        # Iteration 4: goal_complete at 29% → accepted.
        assert call_count == 4

    @pytest.mark.asyncio
    async def test_escalation_user_declines(self, mock_session, mock_session_manager):
        """User typing 'n' at escalation prompt should raise KeyboardInterrupt."""
        mock_session.run_iteration = AsyncMock(
            return_value={
                "goal_complete": False,
                "needs_escalation": True,
                "escalation_message": "Need help",
                "cost": 0.001,
                "phase": "think",
            }
        )

        with (
            patch("wairu.sessions.manager.SessionManager", return_value=mock_session_manager),
            patch("wairu.cli.commands.fly.console.input", return_value="n"),
        ):
            with pytest.raises(KeyboardInterrupt):
                await _run_autonomous(
                    goal="test",
                    config=None,
                    provider=None,
                    model=None,
                    max_iterations=5,
                    max_hours=1.0,
                    max_cost=10.0,
                    dry_run=False,
                )

        # Cleanup still called
        mock_session.close.assert_awaited_once()
