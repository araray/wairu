# tests/integration/test_daemon_integration.py
"""
Integration tests for the Wairu daemon system.

Tests full IPC roundtrip: server ← socket → client.
Uses a real Unix domain socket with mock AutonomousSession.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


class TestDaemonIPCRoundtrip:
    """Full IPC server/client communication tests over real sockets."""

    @pytest.fixture
    def socket_path(self, tmp_path):
        """Unique socket path for each test."""
        return str(tmp_path / "test_daemon.sock")

    @pytest.fixture
    def pid_file(self, tmp_path):
        """Unique PID file for each test."""
        return str(tmp_path / "test_daemon.pid")

    @pytest.fixture
    def server(self, socket_path, pid_file, tmp_path):
        """Create a DaemonServer with test paths."""
        from wairu.daemon.server import DaemonServer

        return DaemonServer(
            socket_path=socket_path,
            pid_file=pid_file,
            data_dir=tmp_path,
            checkpoint_interval=1,
        )

    @pytest.mark.asyncio
    async def test_server_client_ping(self, server, socket_path):
        """Client can ping a running server."""
        from wairu.daemon.client import DaemonClient

        # Start IPC server in background
        server._ipc_server = await asyncio.start_unix_server(
            server._handle_ipc_client,
            path=socket_path,
        )

        try:
            client = DaemonClient(socket_path=socket_path, timeout=5.0)
            result = await client.ping()
            assert result is True
        finally:
            server._ipc_server.close()
            await server._ipc_server.wait_closed()

    @pytest.mark.asyncio
    async def test_server_client_status(self, server, socket_path):
        """Client can get status from server."""
        from wairu.daemon.client import DaemonClient

        server._session = MagicMock()
        server._session.goal = "integration test goal"
        server._iteration_count = 3
        server._total_cost = 0.5

        # Start IPC server
        server._ipc_server = await asyncio.start_unix_server(
            server._handle_ipc_client,
            path=socket_path,
        )

        try:
            client = DaemonClient(socket_path=socket_path, timeout=5.0)
            status = await client.status()
            assert status["goal"] == "integration test goal"
            assert status["iteration"] == 3
            assert status["total_cost"] == 0.5
        finally:
            server._ipc_server.close()
            await server._ipc_server.wait_closed()

    @pytest.mark.asyncio
    async def test_server_client_stop(self, server, socket_path):
        """Client can request stop and server sets shutdown event."""
        from wairu.daemon.client import DaemonClient

        server._ipc_server = await asyncio.start_unix_server(
            server._handle_ipc_client,
            path=socket_path,
        )

        try:
            client = DaemonClient(socket_path=socket_path, timeout=5.0)
            result = await client.stop()
            assert result is True
            assert server._shutdown_event.is_set()
        finally:
            server._ipc_server.close()
            await server._ipc_server.wait_closed()

    @pytest.mark.asyncio
    async def test_server_client_pause_resume(self, server, socket_path):
        """Client can pause and resume the server."""
        from wairu.daemon.client import DaemonClient

        server._ipc_server = await asyncio.start_unix_server(
            server._handle_ipc_client,
            path=socket_path,
        )

        try:
            client = DaemonClient(socket_path=socket_path, timeout=5.0)

            # Pause
            result = await client.pause()
            assert result is True
            assert server._paused is True

            # Resume
            result = await client.resume()
            assert result is True
            assert server._paused is False
        finally:
            server._ipc_server.close()
            await server._ipc_server.wait_closed()

    @pytest.mark.asyncio
    async def test_server_client_goal_status(self, server, socket_path):
        """Client can query goal status."""
        from wairu.daemon.client import DaemonClient

        server._session = MagicMock()
        server._session.get_goal_status.return_value = {
            "primary_goal": "integration test",
            "progress": 0.5,
        }

        server._ipc_server = await asyncio.start_unix_server(
            server._handle_ipc_client,
            path=socket_path,
        )

        try:
            client = DaemonClient(socket_path=socket_path, timeout=5.0)
            goal_status = await client.goal_status()
            assert goal_status is not None
            assert goal_status["primary_goal"] == "integration test"
            assert goal_status["progress"] == 0.5
        finally:
            server._ipc_server.close()
            await server._ipc_server.wait_closed()

    @pytest.mark.asyncio
    async def test_server_client_metrics(self, server, socket_path):
        """Client can get metrics."""
        from wairu.daemon.client import DaemonClient

        server._ipc_server = await asyncio.start_unix_server(
            server._handle_ipc_client,
            path=socket_path,
        )

        try:
            client = DaemonClient(socket_path=socket_path, timeout=5.0)
            metrics = await client.metrics()
            assert "running" in metrics
            assert "checkpoint_interval" in metrics
        finally:
            server._ipc_server.close()
            await server._ipc_server.wait_closed()

    @pytest.mark.asyncio
    async def test_multiple_clients_sequential(self, server, socket_path):
        """Multiple sequential client requests work correctly."""
        from wairu.daemon.client import DaemonClient

        server._ipc_server = await asyncio.start_unix_server(
            server._handle_ipc_client,
            path=socket_path,
        )

        try:
            client = DaemonClient(socket_path=socket_path, timeout=5.0)

            # Multiple requests in sequence
            for _ in range(5):
                result = await client.ping()
                assert result is True
        finally:
            server._ipc_server.close()
            await server._ipc_server.wait_closed()

    @pytest.mark.asyncio
    async def test_client_connection_refused(self):
        """Client raises ConnectionError when no server is running."""
        from wairu.daemon.client import DaemonClient

        client = DaemonClient(
            socket_path="/tmp/wairu_nonexistent_test.sock",
            timeout=2.0,
        )

        with pytest.raises((ConnectionError, RuntimeError)):
            await client.status()

    @pytest.mark.asyncio
    async def test_completed_goal_leaves_queue_running_and_stop_drains_current_handoff(self, server, socket_path, tmp_path,
                                                                                    monkeypatch):
        from wairu.daemon.client import DaemonClient
        from wairu.sessions.journal import SessionJournal
        from wairu.sessions.worktree_handoffs import WorktreeHandoffs

        queue = WorktreeHandoffs(SimpleNamespace(origin=tmp_path, journal=SessionJournal(tmp_path), workspace="fixture"))
        monkeypatch.setattr(queue, "due", lambda now: ["first", "second"])
        claimed = []
        active = asyncio.Event()
        settled = asyncio.Event()

        async def run(job, review):
            claimed.append(job)
            active.set()
            await settled.wait()
            return {"id": job, "state": "reviewed"}

        monkeypatch.setattr(queue, "run", run)
        session = SimpleNamespace(goal="Finish test", run_iteration=AsyncMock(return_value={"goal_complete": True}),
                                  close=AsyncMock())
        heartbeat = SimpleNamespace(start=AsyncMock(), stop=AsyncMock(), is_running=True, _tasks=["fixture"])

        async def init_session(**kwargs):
            server._session = session

        monkeypatch.setattr(server, "_init_session", init_session)
        monkeypatch.setattr(server, "_init_heartbeat", lambda _: setattr(server, "_heartbeat", heartbeat))
        monkeypatch.setattr(server, "_init_state_manager", lambda _: None)
        monkeypatch.setattr(server, "_save_checkpoint", AsyncMock())
        daemon = asyncio.create_task(server.start(goal=session.goal, handoff_worker=(queue, AsyncMock())))
        client = DaemonClient(socket_path=socket_path)
        try:
            await asyncio.wait_for(active.wait(), timeout=3)
            status = await client.status()
            assert status["running"] and not status["goal_active"]
            assert status["heartbeat_running"] and status["heartbeat_tasks"] == 1
            assert await client.stop()
            assert not daemon.done()
        finally:
            server._shutdown_event.set()
            settled.set()
            await asyncio.wait_for(daemon, timeout=3)

        assert claimed == ["first"]
        assert server._last_handoff == {"id": "first", "state": "reviewed"}
        heartbeat.start.assert_awaited_once()
        heartbeat.stop.assert_awaited_once()
        session.close.assert_awaited_once()


class TestDaemonCheckpointing:
    """Tests for daemon checkpointing during autonomous loop."""

    @pytest.mark.asyncio
    async def test_checkpoint_saved_during_loop(self, tmp_path):
        """Checkpoints are saved at configured interval."""
        from wairu.daemon.server import DaemonServer
        from wairu.sessions.recovery import RecoveryManager

        server = DaemonServer(
            socket_path=str(tmp_path / "cp.sock"),
            pid_file=str(tmp_path / "cp.pid"),
            data_dir=tmp_path,
            checkpoint_interval=2,
        )

        # Mock session
        mock_session = MagicMock()
        mock_session.session_id = "cp_test"
        mock_session.goal = "checkpoint test"
        mock_session._iteration = 0
        mock_session._total_cost = 0.0
        mock_session._total_tokens = 0
        mock_session._provider = "mock"
        mock_session._model = "mock-model"
        mock_session._max_iterations = 4
        mock_session._max_cost_usd = 10.0
        mock_session.execution_engine = "darwin"
        mock_session._approved_tools = {"run_command"}
        mock_session._darwin_pending_tool_approval = [{"tool_name": "write_file"}]
        mock_session.get_darwin_state_snapshot = lambda: {
            "session_id": "cp_test",
            "resume_snapshot": {
                "schema_version": "llmcore.enhanced_agent_state.v1",
                "session_id": "cp_test",
                "goal": "checkpoint test",
            },
        }
        mock_session.get_goal_status.return_value = None

        # Each iteration returns a simple result
        call_count = 0

        async def mock_iteration():
            nonlocal call_count
            call_count += 1
            return {
                "iteration": call_count,
                "phase": "think",
                "response": f"Step {call_count}",
                "goal_complete": call_count >= 4,
                "needs_escalation": False,
                "cost": 0.01,
            }

        mock_session.run_iteration = mock_iteration

        server._session = mock_session

        # Run the loop
        await server._run_autonomous_loop()

        # Check checkpoints were saved (at iterations 2 and 4)
        recovery = RecoveryManager(data_dir=tmp_path)
        cp = await recovery.load_checkpoint("cp_test")
        assert cp is not None
        assert cp.status == "completed"
        assert cp.extra["execution_engine"] == "darwin"
        assert cp.extra["approved_tools"] == ["run_command"]
        assert cp.extra["pending_tool_approval"] == [{"tool_name": "write_file"}]
        assert cp.extra["darwin_state"]["resume_snapshot"]["goal"] == "checkpoint test"


class TestDaemonRecovery:
    """Tests for session recovery after crash."""

    @pytest.mark.asyncio
    async def test_incomplete_sessions_detected(self, tmp_path):
        """Recovery manager detects interrupted sessions."""
        from wairu.sessions.recovery import RecoveryManager, SessionCheckpoint

        recovery = RecoveryManager(data_dir=tmp_path)

        # Simulate a crash: save a "running" checkpoint
        cp = SessionCheckpoint(
            session_id="crashed1",
            goal="was running when we crashed",
            iteration=5,
            total_cost=1.0,
            status="running",
        )
        await recovery.save_checkpoint(cp)

        # Check for incomplete sessions
        incomplete = await recovery.get_incomplete_sessions()
        assert len(incomplete) == 1
        assert incomplete[0].session_id == "crashed1"
        assert incomplete[0].iteration == 5
