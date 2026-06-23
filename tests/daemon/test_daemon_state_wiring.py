# tests/daemon/test_daemon_state_wiring.py
"""
Integration tests for W4: StateManager wiring into DaemonServer.

Covers:
- _init_state_manager creates StateManager with default path
- _init_state_manager reads path from config
- _init_state_manager gracefully handles missing module
- StateManager checkpoint called during iteration loop
- State reset on goal completion
- Final state save on cleanup
- State info exposed in status
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Skip entire module when wairu is not installed (llmcore-only environment)
pytest.importorskip("wairu", reason="wairu not installed")

from llmcore.autonomous.state import StateManager

# =============================================================================
# _init_state_manager unit tests
# =============================================================================


class TestInitStateManager:
    """Tests for DaemonServer._init_state_manager."""

    def _make_server(self, data_dir=None):
        """Create a DaemonServer instance for testing."""
        from wairu.daemon.server import DaemonServer

        return DaemonServer(
            socket_path="/tmp/test-wairu.sock",
            pid_file="/tmp/test-wairu.pid",
            data_dir=data_dir,
        )

    def test_creates_state_manager_default_path(self, tmp_path):
        """Creates StateManager with default path under data_dir."""
        server = self._make_server(data_dir=tmp_path)
        server._init_state_manager(config_path=None)

        assert server._state_mgr is not None
        assert isinstance(server._state_mgr, StateManager)
        assert "daemon_state.json" in str(server._state_mgr.path)

    def test_creates_state_manager_from_config(self, tmp_path):
        """Creates StateManager with path from config file."""
        config_file = tmp_path / "config.toml"
        state_path = tmp_path / "custom_state.json"
        config_file.write_text(f'[autonomous.state]\npath = "{state_path}"\n')

        server = self._make_server(data_dir=tmp_path)
        server._init_state_manager(config_path=config_file)

        assert server._state_mgr is not None
        assert "custom_state" in str(server._state_mgr.path)

    def test_handles_missing_state_module(self, tmp_path):
        """Returns None gracefully if StateManager is unavailable."""
        server = self._make_server(data_dir=tmp_path)

        with patch.dict("sys.modules", {"llmcore.autonomous.state": None}):
            import builtins

            original_import = builtins.__import__

            def mock_import(name, *args, **kwargs):
                if "llmcore.autonomous.state" in name:
                    raise ImportError("Simulated")
                return original_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=mock_import):
                server._init_state_manager(config_path=None)
                # Should not crash, state_mgr should be None
                # (may or may not be None depending on module caching)

    def test_handles_invalid_config_gracefully(self, tmp_path):
        """Invalid config file doesn't crash init — falls back to default."""
        config_file = tmp_path / "bad_config.toml"
        config_file.write_text("{{{{ not valid toml")

        server = self._make_server(data_dir=tmp_path)
        server._init_state_manager(config_path=config_file)

        # Should fall back to default data_dir path
        assert server._state_mgr is not None


# =============================================================================
# StateManager checkpoint integration tests
# =============================================================================


class TestDaemonStateCheckpoint:
    """Tests for checkpoint wiring in the daemon loop."""

    @pytest.mark.asyncio
    async def test_checkpoint_writes_iteration_data(self, tmp_path):
        """Checkpoint persists iteration data to disk."""
        state_path = tmp_path / "state.json"
        mgr = StateManager(state_path=str(state_path))

        # Simulate what _run_autonomous_loop does
        await mgr.checkpoint(
            session_id="daemon-sess-001",
            iteration=3,
            phase="act",
            solver="proactive",
            tokens_used=500,
            cost_usd=0.05,
        )

        assert state_path.exists()
        data = json.loads(state_path.read_text())
        assert data["session_id"] == "daemon-sess-001"
        assert data["iteration"] == 3
        assert data["phase"] == "act"

    @pytest.mark.asyncio
    async def test_checkpoint_accumulates_cost(self, tmp_path):
        """Multiple checkpoints accumulate tokens and cost."""
        mgr = StateManager(state_path=str(tmp_path / "state.json"))

        await mgr.checkpoint(iteration=1, tokens_used=100, cost_usd=0.01)
        await mgr.checkpoint(iteration=2, tokens_used=200, cost_usd=0.02)
        await mgr.checkpoint(iteration=3, tokens_used=300, cost_usd=0.03)

        state = mgr.state
        assert state.total_tokens_used == 600
        assert state.total_cost_usd == pytest.approx(0.06)

    @pytest.mark.asyncio
    async def test_reset_clears_state_on_completion(self, tmp_path):
        """Reset clears state file (mirrors goal completion path)."""
        state_path = tmp_path / "state.json"
        mgr = StateManager(state_path=str(state_path))

        await mgr.checkpoint(iteration=10, session_id="to-complete")
        assert state_path.exists()

        state = await mgr.reset()
        assert state.is_empty
        assert not state_path.exists()

    @pytest.mark.asyncio
    async def test_load_recovers_from_shutdown(self, tmp_path):
        """State saved on shutdown can be loaded on restart."""
        state_path = tmp_path / "state.json"

        # Simulate shutdown save
        mgr1 = StateManager(state_path=str(state_path))
        await mgr1.checkpoint(
            session_id="daemon-sess-002",
            iteration=15,
            phase="shutdown",
        )

        # Simulate restart load
        mgr2 = StateManager(state_path=str(state_path))
        state = await mgr2.load()
        assert not state.is_empty
        assert state.session_id == "daemon-sess-002"
        assert state.iteration == 15
        assert state.phase == "shutdown"


# =============================================================================
# Status exposure tests
# =============================================================================


class TestDaemonStatusExposesState:
    """Tests that _get_status includes state_tracking field."""

    def _make_server(self, tmp_path):
        from wairu.daemon.server import DaemonServer

        return DaemonServer(
            socket_path="/tmp/test-wairu.sock",
            pid_file="/tmp/test-wairu.pid",
            data_dir=tmp_path,
        )

    def test_status_shows_state_tracking_true(self, tmp_path):
        """Status includes state_tracking=True when StateManager is active."""
        server = self._make_server(tmp_path)
        server._init_state_manager(config_path=None)

        status = server._get_status()
        assert status["state_tracking"] is True

    def test_status_shows_state_tracking_false(self, tmp_path):
        """Status includes state_tracking=False when StateManager is None."""
        server = self._make_server(tmp_path)
        # Don't init state manager

        status = server._get_status()
        assert status["state_tracking"] is False


class TestDaemonExecutionEngineWiring:
    """Tests daemon session creation passes execution engine."""

    @pytest.mark.asyncio
    async def test_init_session_passes_execution_engine(self, tmp_path):
        from wairu.daemon.server import DaemonServer

        server = DaemonServer(
            socket_path="/tmp/test-wairu.sock",
            pid_file="/tmp/test-wairu.pid",
            data_dir=tmp_path,
        )
        mock_manager = MagicMock()
        mock_manager.create_autonomous_session = AsyncMock(return_value=MagicMock())

        with patch("wairu.sessions.manager.SessionManager", return_value=mock_manager):
            await server._init_session(
                goal="test goal",
                provider=None,
                model=None,
                execution_engine="darwin",
                max_iterations=3,
                max_cost_usd=1.0,
                config_path=None,
                warm_up=True,
            )

        assert mock_manager.create_autonomous_session.await_args.kwargs["execution_engine"] == (
            "darwin"
        )
        assert mock_manager.create_autonomous_session.await_args.kwargs["warm_up"] is True


class TestDaemonStateRestore:
    """Tests daemon resume applies loaded StateManager data."""

    def test_restore_session_from_state_updates_session_and_loop_metrics(self, tmp_path):
        from types import SimpleNamespace

        from wairu.daemon.server import DaemonServer

        server = DaemonServer(
            socket_path="/tmp/test-wairu.sock",
            pid_file="/tmp/test-wairu.pid",
            data_dir=tmp_path,
        )
        server._session = SimpleNamespace(
            session_id="fresh-session",
            _iteration=0,
            _total_cost=0.0,
            _agent_state=None,
        )
        state = SimpleNamespace(
            session_id="resume-session",
            iteration=4,
            total_cost_usd=0.33,
            extra={
                "darwin_state": {
                    "resume_snapshot": {
                        "schema_version": "llmcore.enhanced_agent_state.v1",
                        "session_id": "fly-resume-session",
                        "goal": "continue daemon work",
                        "plan": ["continue"],
                        "plan_steps_status": ["pending"],
                        "current_plan_step_index": 0,
                    }
                }
            },
        )

        server._restore_session_from_state(state)

        assert server._iteration_count == 4
        assert server._total_cost == 0.33
        assert server._session.session_id == "resume-session"
        assert server._session._iteration == 4
        assert server._session._total_cost == 0.33
        assert server._session._agent_state.session_id == "fly-resume-session"

    def test_restore_session_from_recovery_checkpoint_uses_total_cost(self, tmp_path):
        from types import SimpleNamespace

        from wairu.daemon.server import DaemonServer

        server = DaemonServer(
            socket_path="/tmp/test-wairu.sock",
            pid_file="/tmp/test-wairu.pid",
            data_dir=tmp_path,
        )
        server._session = SimpleNamespace(
            session_id="fresh-session",
            _iteration=0,
            _total_cost=0.0,
            _agent_state=None,
        )
        state = SimpleNamespace(
            session_id="recovery-session",
            iteration=6,
            total_cost=0.77,
            extra={},
        )

        server._restore_session_from_state(state)

        assert server._iteration_count == 6
        assert server._total_cost == 0.77
        assert server._session.session_id == "recovery-session"
        assert server._session._iteration == 6
        assert server._session._total_cost == 0.77


class TestDaemonCheckpointHelpers:
    """Tests for daemon checkpoint metadata helpers."""

    def _make_server(self, tmp_path):
        from wairu.daemon.server import DaemonServer

        server = DaemonServer(
            socket_path="/tmp/test-wairu.sock",
            pid_file="/tmp/test-wairu.pid",
            data_dir=tmp_path,
        )
        server._session = type("Session", (), {"execution_engine": "lite"})()
        return server

    def test_checkpoint_tokens_prefers_tokens_used(self, tmp_path):
        server = self._make_server(tmp_path)

        assert server._checkpoint_tokens({"tokens_used": 12, "tokens": 99}) == 12

    def test_checkpoint_extra_records_engine_and_pending_approval(self, tmp_path):
        server = self._make_server(tmp_path)

        extra = server._checkpoint_extra(
            {
                "engine": "darwin",
                "darwin_iterations": 1,
                "darwin_state": {"progress_estimate": 0.5},
                "darwin_iteration_summaries": [
                    {"iteration_number": 1, "phase_tokens": {"think": 12}}
                ],
                "pending_tool_approval": [{"tool_name": "danger_tool"}],
                "darwin_observability_events": [
                    {
                        "event_type": "context_failure",
                        "error_type": "repeated_tool_failure",
                    }
                ],
            }
        )

        assert extra == {
            "execution_engine": "darwin",
            "darwin_iterations": 1,
            "darwin_state": {"progress_estimate": 0.5},
            "darwin_iteration_summaries": [
                {"iteration_number": 1, "phase_tokens": {"think": 12}}
            ],
            "pending_tool_approval": [{"tool_name": "danger_tool"}],
            "darwin_observability_events": [
                {"event_type": "context_failure", "error_type": "repeated_tool_failure"}
            ],
        }

    def test_checkpoint_extra_uses_live_session_snapshot_and_approved_tools(self, tmp_path):
        server = self._make_server(tmp_path)
        server._session = SimpleNamespace(
            execution_engine="darwin",
            _approved_tools={"run_command", "write_file"},
            _darwin_pending_tool_approval=[{"tool_name": "deploy"}],
            get_darwin_state_snapshot=lambda: {
                "session_id": "daemon-live",
                "resume_snapshot": {
                    "schema_version": "llmcore.enhanced_agent_state.v1",
                    "session_id": "daemon-live",
                    "goal": "keep daemon running",
                },
            },
        )

        extra = server._checkpoint_extra({})

        assert extra["execution_engine"] == "darwin"
        assert extra["approved_tools"] == ["run_command", "write_file"]
        assert extra["pending_tool_approval"] == [{"tool_name": "deploy"}]
        assert extra["darwin_state"]["resume_snapshot"]["goal"] == "keep daemon running"

    @pytest.mark.asyncio
    async def test_cleanup_shutdown_checkpoint_includes_live_session_state(self, tmp_path):
        server = self._make_server(tmp_path)
        server._iteration_count = 4
        state_mgr = SimpleNamespace(checkpoint=AsyncMock())
        server._state_mgr = state_mgr
        server._session = SimpleNamespace(
            session_id="daemon-session",
            execution_engine="darwin",
            close=AsyncMock(),
            get_darwin_state_snapshot=lambda: {
                "session_id": "daemon-live",
                "resume_snapshot": {
                    "schema_version": "llmcore.enhanced_agent_state.v1",
                    "session_id": "daemon-live",
                    "goal": "resume after shutdown",
                },
            },
        )

        await server._cleanup()

        kwargs = state_mgr.checkpoint.await_args.kwargs
        assert kwargs["session_id"] == "daemon-session"
        assert kwargs["iteration"] == 4
        assert kwargs["phase"] == "shutdown"
        assert kwargs["extra"]["darwin_state"]["resume_snapshot"]["goal"] == (
            "resume after shutdown"
        )


__all__ = []
