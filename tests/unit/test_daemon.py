# tests/unit/test_daemon.py
"""
Unit tests for the Wairu daemon system.

Tests IPC protocol, session recovery, daemon server logic,
daemon client, and systemd unit generation.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ============================================================================
# IPC Protocol Tests
# ============================================================================


class TestIPCMessages:
    """Tests for IPC message serialization and deserialization."""

    def test_request_to_dict(self):
        """IPCRequest serializes command and params."""
        from wairu.daemon.ipc import IPCRequest

        req = IPCRequest(id="abc", command="status", params={"verbose": True})
        d = req.to_dict()
        assert d["type"] == "request"
        assert d["id"] == "abc"
        assert d["command"] == "status"
        assert d["params"] == {"verbose": True}

    def test_response_to_dict(self):
        """IPCResponse serializes data and error."""
        from wairu.daemon.ipc import IPCResponse

        resp = IPCResponse(id="xyz", data={"running": True}, error=None)
        d = resp.to_dict()
        assert d["type"] == "response"
        assert d["data"]["running"] is True
        assert d["error"] is None

    def test_response_ok_property(self):
        """IPCResponse.ok reflects error state."""
        from wairu.daemon.ipc import IPCResponse

        assert IPCResponse(data={"ok": True}).ok is True
        assert IPCResponse(error="fail").ok is False

    def test_event_to_dict(self):
        """IPCEvent serializes name and data."""
        from wairu.daemon.ipc import IPCEvent

        evt = IPCEvent(id="e1", name="iteration_complete", data={"iter": 5})
        d = evt.to_dict()
        assert d["type"] == "event"
        assert d["name"] == "iteration_complete"
        assert d["data"]["iter"] == 5

    def test_trace_context_serializes_when_present(self):
        """IPC messages include trace context only when a carrier is present."""
        from wairu.daemon.ipc import IPCRequest

        trace_context = {
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "tracestate": "vendor=value",
        }
        req = IPCRequest(id="abc", command="status", trace_context=trace_context)

        assert req.to_dict()["trace_context"] == trace_context
        assert "trace_context" not in IPCRequest(id="plain", command="status").to_dict()

    def test_message_to_bytes(self):
        """IPCMessage.to_bytes produces length-prefixed JSON."""
        from wairu.daemon.ipc import HEADER_FORMAT, HEADER_SIZE, IPCRequest

        req = IPCRequest(command="ping")
        raw = req.to_bytes()

        # Verify header
        assert len(raw) > HEADER_SIZE
        (length,) = struct.unpack(HEADER_FORMAT, raw[:HEADER_SIZE])
        payload = raw[HEADER_SIZE:]
        assert len(payload) == length

        # Verify JSON
        data = json.loads(payload.decode("utf-8"))
        assert data["type"] == "request"
        assert data["command"] == "ping"

    def test_parse_message_request(self):
        """parse_message returns IPCRequest for type=request."""
        from wairu.daemon.ipc import IPCRequest, parse_message

        msg = parse_message({"type": "request", "id": "r1", "command": "stop", "params": {}})
        assert isinstance(msg, IPCRequest)
        assert msg.command == "stop"

    def test_parse_message_preserves_trace_context(self):
        """parse_message preserves the optional W3C trace carrier."""
        from wairu.daemon.ipc import IPCRequest, parse_message

        trace_context = {
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        }
        msg = parse_message(
            {
                "type": "request",
                "id": "r1",
                "command": "status",
                "params": {},
                "trace_context": trace_context,
            }
        )

        assert isinstance(msg, IPCRequest)
        assert msg.trace_context == trace_context

    def test_parse_message_drops_invalid_trace_context(self):
        """Malformed trace carriers are ignored without rejecting the message."""
        from wairu.daemon.ipc import parse_message

        msg = parse_message(
            {
                "type": "request",
                "id": "r1",
                "command": "status",
                "params": {},
                "trace_context": "not-a-carrier",
            }
        )

        assert msg.trace_context is None

    def test_parse_message_response(self):
        """parse_message returns IPCResponse for type=response."""
        from wairu.daemon.ipc import IPCResponse, parse_message

        msg = parse_message({"type": "response", "id": "r2", "data": {"x": 1}, "error": None})
        assert isinstance(msg, IPCResponse)
        assert msg.data == {"x": 1}

    def test_parse_message_event(self):
        """parse_message returns IPCEvent for type=event."""
        from wairu.daemon.ipc import IPCEvent, parse_message

        msg = parse_message({"type": "event", "id": "e1", "name": "test", "data": {}})
        assert isinstance(msg, IPCEvent)
        assert msg.name == "test"

    def test_parse_message_unknown_type(self):
        """parse_message raises ValueError for unknown type."""
        from wairu.daemon.ipc import parse_message

        with pytest.raises(ValueError, match="Unknown message type"):
            parse_message({"type": "magic", "id": "x"})

    def test_message_too_large(self):
        """to_bytes raises ValueError if payload exceeds limit."""
        from wairu.daemon.ipc import MAX_MESSAGE_SIZE, IPCResponse

        resp = IPCResponse(data={"huge": "x" * (MAX_MESSAGE_SIZE + 1)})
        with pytest.raises(ValueError, match="too large"):
            resp.to_bytes()


class TestIPCStreamIO:
    """Tests for read_message / write_message over asyncio streams."""

    @pytest.mark.asyncio
    async def test_read_write_roundtrip(self):
        """Message survives write → read roundtrip over in-memory streams."""
        from wairu.daemon.ipc import IPCRequest, read_message, write_message

        # Create in-memory stream pair
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        transport = MagicMock()
        transport.is_closing.return_value = False

        writer = asyncio.StreamWriter(transport, protocol, reader, asyncio.get_event_loop())

        # Mock write to capture data
        written_data = bytearray()

        def mock_write(data):
            written_data.extend(data)

        transport.write = mock_write

        # Write a request
        req = IPCRequest(id="t1", command="status", params={"v": True})
        await write_message(writer, req)

        # Feed written data into the reader
        reader.feed_data(bytes(written_data))
        reader.feed_eof()

        # Read it back
        msg = await read_message(reader)
        assert isinstance(msg, IPCRequest)
        assert msg.command == "status"
        assert msg.params == {"v": True}

    @pytest.mark.asyncio
    async def test_send_request_injects_trace_context(self):
        """send_request injects the active trace carrier into outgoing requests."""
        from wairu.daemon.ipc import IPCResponse, send_request

        trace_context = {
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        }
        reader = MagicMock()
        writer = MagicMock()
        writer.wait_closed = AsyncMock()
        captured: dict[str, Any] = {}

        async def fake_write(_writer, message):
            captured["message"] = message

        async def fake_read(_reader):
            return IPCResponse(id=captured["message"].id, data={"pong": True})

        with (
            patch("asyncio.open_unix_connection", AsyncMock(return_value=(reader, writer))),
            patch("wairu.daemon.ipc.capture_trace_context", return_value=trace_context),
            patch("wairu.daemon.ipc.write_message", side_effect=fake_write),
            patch("wairu.daemon.ipc.read_message", side_effect=fake_read),
        ):
            response = await send_request("/tmp/wairu.sock", "ping")

        assert response.data == {"pong": True}
        assert captured["message"].trace_context == trace_context
        writer.close.assert_called_once()


class TestCommand:
    """Tests for the Command enum."""

    def test_command_values(self):
        """All expected commands exist."""
        from wairu.daemon.ipc import Command

        assert Command.STATUS.value == "status"
        assert Command.STOP.value == "stop"
        assert Command.PAUSE.value == "pause"
        assert Command.RESUME.value == "resume"
        assert Command.PING.value == "ping"
        assert Command.LOGS.value == "logs"
        assert Command.METRICS.value == "metrics"
        assert Command.GOAL_STATUS.value == "goal_status"
        assert Command.DIAGNOSTICS.value == "diagnostics"


# ============================================================================
# Session Recovery Tests
# ============================================================================


class TestSessionCheckpoint:
    """Tests for SessionCheckpoint serialization."""

    def test_to_dict(self):
        """Checkpoint serializes all fields."""
        from wairu.sessions.recovery import SessionCheckpoint

        cp = SessionCheckpoint(
            session_id="s1",
            goal="fix tests",
            iteration=5,
            total_cost=1.23,
            provider="ollama",
            model="llama3.2",
            status="running",
        )
        d = cp.to_dict()
        assert d["version"] == 1
        assert d["session_id"] == "s1"
        assert d["goal"] == "fix tests"
        assert d["iteration"] == 5
        assert d["total_cost"] == 1.23
        assert d["status"] == "running"
        assert d["extra"] == {}

    def test_from_dict_roundtrip(self):
        """from_dict(to_dict()) preserves all fields."""
        from wairu.sessions.recovery import SessionCheckpoint

        original = SessionCheckpoint(
            session_id="s2",
            goal="deploy app",
            iteration=10,
            total_cost=5.0,
            total_tokens=10000,
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            max_iterations=50,
            max_cost_usd=100.0,
            status="completed",
            goal_status={"primary": "done"},
            conversation_summary="All tests passed.",
            extra={"execution_engine": "darwin", "approved_tools": ["run_command"]},
        )
        restored = SessionCheckpoint.from_dict(original.to_dict())
        assert restored.session_id == original.session_id
        assert restored.goal == original.goal
        assert restored.iteration == original.iteration
        assert restored.total_cost == original.total_cost
        assert restored.total_tokens == original.total_tokens
        assert restored.status == original.status
        assert restored.goal_status == original.goal_status
        assert restored.conversation_summary == original.conversation_summary
        assert restored.extra == original.extra

    def test_from_dict_accepts_legacy_checkpoint_without_extra(self):
        """Older checkpoint files without extra metadata still load."""
        from wairu.sessions.recovery import SessionCheckpoint

        restored = SessionCheckpoint.from_dict(
            {
                "version": 1,
                "session_id": "legacy",
                "goal": "old checkpoint",
            }
        )

        assert restored.session_id == "legacy"
        assert restored.extra == {}

    def test_from_dict_unsupported_version(self):
        """from_dict raises ValueError for wrong version."""
        from wairu.sessions.recovery import SessionCheckpoint

        with pytest.raises(ValueError, match="Unsupported checkpoint version"):
            SessionCheckpoint.from_dict({"version": 999, "session_id": "x", "goal": "y"})


class TestRecoveryManager:
    """Tests for RecoveryManager persistence."""

    @pytest.fixture
    def tmp_data_dir(self, tmp_path):
        """Create a temporary data directory."""
        return tmp_path / "wairu_test"

    @pytest.fixture
    def recovery(self, tmp_data_dir):
        """Create a RecoveryManager with temp directory."""
        from wairu.sessions.recovery import RecoveryManager

        return RecoveryManager(data_dir=tmp_data_dir)

    @pytest.mark.asyncio
    async def test_save_and_load(self, recovery):
        """Save then load a checkpoint."""
        from wairu.sessions.recovery import SessionCheckpoint

        cp = SessionCheckpoint(session_id="test1", goal="test goal", iteration=3)
        await recovery.save_checkpoint(cp)

        loaded = await recovery.load_checkpoint("test1")
        assert loaded is not None
        assert loaded.session_id == "test1"
        assert loaded.goal == "test goal"
        assert loaded.iteration == 3

    @pytest.mark.asyncio
    async def test_load_nonexistent(self, recovery):
        """Loading a nonexistent checkpoint returns None."""
        result = await recovery.load_checkpoint("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_remove_checkpoint(self, recovery):
        """Remove deletes the checkpoint file."""
        from wairu.sessions.recovery import SessionCheckpoint

        cp = SessionCheckpoint(session_id="rm1", goal="to remove")
        await recovery.save_checkpoint(cp)

        assert await recovery.remove_checkpoint("rm1") is True
        assert await recovery.load_checkpoint("rm1") is None
        assert await recovery.remove_checkpoint("rm1") is False

    @pytest.mark.asyncio
    async def test_list_checkpoints(self, recovery):
        """list_checkpoints returns all saved checkpoints."""
        from wairu.sessions.recovery import SessionCheckpoint

        for i in range(3):
            cp = SessionCheckpoint(session_id=f"list{i}", goal=f"goal {i}")
            await recovery.save_checkpoint(cp)

        all_cps = await recovery.list_checkpoints()
        assert len(all_cps) == 3
        ids = {cp.session_id for cp in all_cps}
        assert ids == {"list0", "list1", "list2"}

    @pytest.mark.asyncio
    async def test_get_incomplete_sessions(self, recovery):
        """get_incomplete_sessions returns only running/paused."""
        from wairu.sessions.recovery import SessionCheckpoint

        await recovery.save_checkpoint(
            SessionCheckpoint(session_id="run1", goal="g", status="running")
        )
        await recovery.save_checkpoint(
            SessionCheckpoint(session_id="done1", goal="g", status="completed")
        )
        await recovery.save_checkpoint(
            SessionCheckpoint(session_id="pause1", goal="g", status="paused")
        )
        await recovery.save_checkpoint(
            SessionCheckpoint(session_id="fail1", goal="g", status="failed")
        )

        incomplete = await recovery.get_incomplete_sessions()
        ids = {cp.session_id for cp in incomplete}
        assert ids == {"run1", "pause1"}

    @pytest.mark.asyncio
    async def test_mark_completed(self, recovery):
        """mark_completed updates status."""
        from wairu.sessions.recovery import SessionCheckpoint

        await recovery.save_checkpoint(
            SessionCheckpoint(session_id="mc1", goal="g", status="running")
        )

        await recovery.mark_completed("mc1")

        loaded = await recovery.load_checkpoint("mc1")
        assert loaded is not None
        assert loaded.status == "completed"

    @pytest.mark.asyncio
    async def test_mark_failed(self, recovery):
        """mark_failed updates status and appends reason."""
        from wairu.sessions.recovery import SessionCheckpoint

        await recovery.save_checkpoint(
            SessionCheckpoint(session_id="mf1", goal="g", status="running")
        )

        await recovery.mark_failed("mf1", reason="OOM")

        loaded = await recovery.load_checkpoint("mf1")
        assert loaded is not None
        assert loaded.status == "failed"
        assert "OOM" in loaded.conversation_summary


class TestCreateCheckpointFromSession:
    """Tests for create_checkpoint_from_session helper."""

    def test_extracts_session_attributes(self):
        """Creates checkpoint from session-like object."""
        from wairu.sessions.recovery import create_checkpoint_from_session

        session = MagicMock()
        session.session_id = "s99"
        session.goal = "test goal"
        session._iteration = 7
        session._total_cost = 2.5
        session._total_tokens = 5000
        session._provider = "openai"
        session._model = "gpt-4o"
        session._max_iterations = 20
        session._max_cost_usd = 10.0
        session.execution_engine = "darwin"
        session._approved_tools = {"run_command"}
        session._darwin_pending_tool_approval = [{"tool_name": "write_file"}]
        session.get_darwin_state_snapshot = lambda: {
            "session_id": "s99",
            "resume_snapshot": {
                "schema_version": "llmcore.enhanced_agent_state.v1",
                "session_id": "s99",
                "goal": "resume me",
            },
        }
        session.get_goal_status.return_value = {"primary": "active"}

        cp = create_checkpoint_from_session(session, status="running")
        assert cp.session_id == "s99"
        assert cp.goal == "test goal"
        assert cp.iteration == 7
        assert cp.total_cost == 2.5
        assert cp.status == "running"
        assert cp.goal_status == {"primary": "active"}
        assert cp.extra["execution_engine"] == "darwin"
        assert cp.extra["approved_tools"] == ["run_command"]
        assert cp.extra["pending_tool_approval"] == [{"tool_name": "write_file"}]
        assert cp.extra["darwin_state"]["resume_snapshot"]["goal"] == "resume me"

    def test_handles_missing_attributes(self):
        """Gracefully handles sessions missing optional attributes."""
        from wairu.sessions.recovery import create_checkpoint_from_session

        session = MagicMock(spec=[])  # No attributes
        cp = create_checkpoint_from_session(session)
        assert cp.session_id == "unknown"
        assert cp.iteration == 0


# ============================================================================
# Daemon Server Tests
# ============================================================================


class TestDaemonServerCommandHandling:
    """Tests for DaemonServer IPC command handling."""

    @pytest.fixture
    def server(self, tmp_path):
        """Create a DaemonServer with temp paths."""
        from wairu.daemon.server import DaemonServer

        return DaemonServer(
            socket_path=str(tmp_path / "test.sock"),
            pid_file=str(tmp_path / "test.pid"),
            data_dir=tmp_path,
        )

    @pytest.mark.asyncio
    async def test_handle_ping(self, server):
        """Ping command returns pong."""
        from wairu.daemon.ipc import IPCRequest

        req = IPCRequest(command="ping")
        resp = await server._handle_command(req)
        assert resp.ok
        assert resp.data["pong"] is True

    @pytest.mark.asyncio
    async def test_handle_status(self, server):
        """Status command returns status dict."""
        from wairu.daemon.ipc import IPCRequest

        req = IPCRequest(command="status")
        resp = await server._handle_command(req)
        assert resp.ok
        assert "running" in resp.data
        assert "pid" in resp.data

    @pytest.mark.asyncio
    async def test_handle_stop(self, server):
        """Stop command sets shutdown event."""
        from wairu.daemon.ipc import IPCRequest

        req = IPCRequest(command="stop")
        resp = await server._handle_command(req)
        assert resp.ok
        assert resp.data["stopped"] is True
        assert server._shutdown_event.is_set()

    @pytest.mark.asyncio
    async def test_handle_pause(self, server):
        """Pause command sets paused flag."""
        from wairu.daemon.ipc import IPCRequest

        req = IPCRequest(command="pause")
        resp = await server._handle_command(req)
        assert resp.ok
        assert server._paused is True

    @pytest.mark.asyncio
    async def test_handle_resume(self, server):
        """Resume command clears paused flag."""
        from wairu.daemon.ipc import IPCRequest

        server._paused = True
        req = IPCRequest(command="resume")
        resp = await server._handle_command(req)
        assert resp.ok
        assert server._paused is False

    @pytest.mark.asyncio
    async def test_handle_unknown_command(self, server):
        """Unknown command returns error."""
        from wairu.daemon.ipc import IPCRequest

        req = IPCRequest(command="explode")
        resp = await server._handle_command(req)
        assert not resp.ok
        assert "Unknown command" in resp.error

    @pytest.mark.asyncio
    async def test_handle_metrics(self, server):
        """Metrics command returns metrics dict."""
        from wairu.daemon.ipc import IPCRequest

        req = IPCRequest(command="metrics")
        resp = await server._handle_command(req)
        assert resp.ok
        assert "running" in resp.data
        assert "checkpoint_interval" in resp.data

    @pytest.mark.asyncio
    async def test_handle_diagnostics_returns_federated_status_event(self, server):
        """Diagnostics command returns status plus federated events."""
        from wairu.daemon.ipc import IPCRequest

        trace_context = {
            "traceparent": "00-0123456789abcdef0123456789abcdef-fedcba9876543210-01",
        }
        req = IPCRequest(id="diag-1", command="diagnostics", trace_context=trace_context)
        resp = await server._handle_command(req)

        assert resp.ok
        assert resp.data["schema"] == "wairu.daemon.diagnostics.v1"
        assert "running" in resp.data["status"]
        assert len(resp.data["federated_events"]) == 1

        event = resp.data["federated_events"][0]
        assert event["source_system"] == "wairu"
        assert event["source_component"] == "daemon.server"
        assert event["category"] == "daemon"
        assert event["event_type"].startswith("daemon.status.")
        assert event["correlation_id"] == "diag-1"
        assert event["trace_id"] == "0123456789abcdef0123456789abcdef"

    @pytest.mark.asyncio
    async def test_handle_goal_status_no_session(self, server):
        """Goal status without session returns null."""
        from wairu.daemon.ipc import IPCRequest

        req = IPCRequest(command="goal_status")
        resp = await server._handle_command(req)
        assert resp.ok
        assert resp.data["goal_status"] is None

    @pytest.mark.asyncio
    async def test_handle_goal_status_with_session(self, server):
        """Goal status with session returns goal info."""
        from wairu.daemon.ipc import IPCRequest

        server._session = MagicMock()
        server._session.get_goal_status.return_value = {"primary": "active"}

        req = IPCRequest(command="goal_status")
        resp = await server._handle_command(req)
        assert resp.ok
        assert resp.data["goal_status"] == {"primary": "active"}

    @pytest.mark.asyncio
    async def test_ipc_client_handler_propagates_trace_context(self, server):
        """Client handler activates inbound trace context and returns a carrier."""
        from wairu.daemon.ipc import IPCRequest

        inbound = {
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        }
        outbound = {
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-1111111111111111-01",
        }
        request = IPCRequest(id="r1", command="ping", trace_context=inbound)
        writer = MagicMock()
        writer.wait_closed = AsyncMock()
        responses: list[Any] = []

        async def fake_write(_writer, response):
            responses.append(response)

        with (
            patch("wairu.daemon.server.read_message", AsyncMock(return_value=request)),
            patch("wairu.daemon.server.write_message", side_effect=fake_write),
            patch("wairu.daemon.server.activate_trace_context") as activate,
            patch("wairu.daemon.server.capture_trace_context", return_value=outbound),
        ):
            await server._handle_ipc_client(MagicMock(), writer)

        activate.assert_called_once_with(inbound)
        assert responses[0].id == "r1"
        assert responses[0].data == {"pong": True}
        assert responses[0].trace_context == outbound
        writer.close.assert_called_once()


class TestDaemonServerStatus:
    """Tests for daemon status reporting."""

    def test_get_status_no_session(self, tmp_path):
        """Status reports not running when no session."""
        from wairu.daemon.server import DaemonServer

        server = DaemonServer(
            socket_path=str(tmp_path / "s.sock"),
            pid_file=str(tmp_path / "s.pid"),
        )
        status = server._get_status()
        assert "running" in status
        assert status["goal"] == "N/A"

    def test_get_status_with_session(self, tmp_path):
        """Status includes goal and metrics from session."""
        from wairu.daemon.server import DaemonServer

        server = DaemonServer(
            socket_path=str(tmp_path / "s.sock"),
            pid_file=str(tmp_path / "s.pid"),
        )
        server._session = MagicMock()
        server._session.goal = "test goal"
        server._iteration_count = 5
        server._total_cost = 1.23
        server._started_at = datetime.now(timezone.utc)

        status = server._get_status()
        assert status["goal"] == "test goal"
        assert status["iteration"] == 5
        assert status["total_cost"] == 1.23
        assert status["uptime_seconds"] is not None


class TestIsDaemonRunning:
    """Tests for the is_daemon_running utility."""

    def test_no_pid_file(self, tmp_path):
        """Returns None when PID file doesn't exist."""
        from wairu.daemon.server import is_daemon_running

        result = is_daemon_running(
            pid_file=str(tmp_path / "nope.pid"),
            socket_path=str(tmp_path / "nope.sock"),
        )
        assert result is None

    def test_stale_pid_file(self, tmp_path):
        """Returns None and cleans up when PID is stale."""
        from wairu.daemon.server import is_daemon_running

        pid_file = tmp_path / "stale.pid"
        pid_file.write_text("999999999")  # PID that doesn't exist

        result = is_daemon_running(
            pid_file=str(pid_file),
            socket_path=str(tmp_path / "stale.sock"),
        )
        assert result is None

    def test_current_pid(self, tmp_path):
        """Returns PID when process is alive (using our own PID)."""
        from wairu.daemon.server import is_daemon_running

        pid_file = tmp_path / "alive.pid"
        pid_file.write_text(str(os.getpid()))

        result = is_daemon_running(
            pid_file=str(pid_file),
            socket_path=str(tmp_path / "alive.sock"),
        )
        assert result == os.getpid()


class TestStopDaemon:
    """Tests for the stop_daemon utility."""

    def test_no_pid_file(self, tmp_path):
        """Returns False when no PID file exists."""
        from wairu.daemon.server import stop_daemon

        result = stop_daemon(pid_file=str(tmp_path / "nope.pid"))
        assert result is False


# ============================================================================
# Daemon Client Tests
# ============================================================================


class TestDaemonClient:
    """Tests for DaemonClient methods."""

    @pytest.fixture
    def mock_send_request(self):
        """Patch send_request to return controlled responses."""
        with patch("wairu.daemon.client.send_request") as mock:
            yield mock

    @pytest.mark.asyncio
    async def test_ping_success(self, mock_send_request):
        """ping() returns True on pong response."""
        from wairu.daemon.client import DaemonClient
        from wairu.daemon.ipc import IPCResponse

        mock_send_request.return_value = IPCResponse(data={"pong": True})
        client = DaemonClient(socket_path="/tmp/test.sock")
        result = await client.ping()
        assert result is True

    @pytest.mark.asyncio
    async def test_ping_failure(self, mock_send_request):
        """ping() returns False on connection error."""
        from wairu.daemon.client import DaemonClient

        mock_send_request.side_effect = ConnectionError("not running")
        client = DaemonClient(socket_path="/tmp/test.sock")
        result = await client.ping()
        assert result is False

    @pytest.mark.asyncio
    async def test_status(self, mock_send_request):
        """status() returns the data dict."""
        from wairu.daemon.client import DaemonClient
        from wairu.daemon.ipc import IPCResponse

        mock_send_request.return_value = IPCResponse(data={"running": True, "iteration": 5})
        client = DaemonClient(socket_path="/tmp/test.sock")
        status = await client.status()
        assert status["running"] is True
        assert status["iteration"] == 5

    @pytest.mark.asyncio
    async def test_stop(self, mock_send_request):
        """stop() returns True on acknowledgment."""
        from wairu.daemon.client import DaemonClient
        from wairu.daemon.ipc import IPCResponse

        mock_send_request.return_value = IPCResponse(data={"stopped": True})
        client = DaemonClient(socket_path="/tmp/test.sock")
        result = await client.stop()
        assert result is True

    @pytest.mark.asyncio
    async def test_pause(self, mock_send_request):
        """pause() returns True on acknowledgment."""
        from wairu.daemon.client import DaemonClient
        from wairu.daemon.ipc import IPCResponse

        mock_send_request.return_value = IPCResponse(data={"paused": True})
        client = DaemonClient(socket_path="/tmp/test.sock")
        result = await client.pause()
        assert result is True

    @pytest.mark.asyncio
    async def test_resume(self, mock_send_request):
        """resume() returns True on acknowledgment."""
        from wairu.daemon.client import DaemonClient
        from wairu.daemon.ipc import IPCResponse

        mock_send_request.return_value = IPCResponse(data={"resumed": True})
        client = DaemonClient(socket_path="/tmp/test.sock")
        result = await client.resume()
        assert result is True

    @pytest.mark.asyncio
    async def test_logs(self, mock_send_request):
        """logs() returns list of lines."""
        from wairu.daemon.client import DaemonClient
        from wairu.daemon.ipc import IPCResponse

        mock_send_request.return_value = IPCResponse(data={"logs": ["line1", "line2"]})
        client = DaemonClient(socket_path="/tmp/test.sock")
        logs = await client.logs(lines=2)
        assert logs == ["line1", "line2"]

    @pytest.mark.asyncio
    async def test_diagnostics(self, mock_send_request):
        """diagnostics() returns the diagnostics payload."""
        from wairu.daemon.client import DaemonClient
        from wairu.daemon.ipc import IPCResponse

        payload = {
            "schema": "wairu.daemon.diagnostics.v1",
            "status": {"running": True},
            "federated_events": [{"event_type": "daemon.status.running"}],
        }
        mock_send_request.return_value = IPCResponse(data=payload)
        client = DaemonClient(socket_path="/tmp/test.sock")

        diagnostics = await client.diagnostics()

        assert diagnostics == payload

    @pytest.mark.asyncio
    async def test_error_response_raises(self, mock_send_request):
        """Client raises RuntimeError on error response."""
        from wairu.daemon.client import DaemonClient
        from wairu.daemon.ipc import IPCResponse

        mock_send_request.return_value = IPCResponse(error="something broke")
        client = DaemonClient(socket_path="/tmp/test.sock")

        with pytest.raises(RuntimeError, match="something broke"):
            await client.status()


# ============================================================================
# systemd Tests
# ============================================================================


class TestSystemdGeneration:
    """Tests for systemd unit file generation."""

    def test_generate_basic(self):
        """Generates valid unit file with required fields."""
        from wairu.daemon.systemd import generate_unit_file

        content = generate_unit_file(goal="Fix tests")
        assert "[Unit]" in content
        assert "[Service]" in content
        assert "[Install]" in content
        assert "Fix tests" in content
        assert "Type=simple" in content
        assert "Restart=on-failure" in content

    def test_generate_with_provider(self):
        """Provider and model appear in ExecStart."""
        from wairu.daemon.systemd import generate_unit_file

        content = generate_unit_file(
            goal="Monitor",
            provider="anthropic",
            model="claude-sonnet-4-20250514",
        )
        assert "--provider anthropic" in content
        assert "--model claude-sonnet-4-20250514" in content

    def test_generate_custom_user(self):
        """Custom user appears in User= directive."""
        from wairu.daemon.systemd import generate_unit_file

        content = generate_unit_file(goal="Test", user="wairu")
        assert "User=wairu" in content

    def test_generate_resource_limits(self):
        """Resource limits appear in unit file."""
        from wairu.daemon.systemd import generate_unit_file

        content = generate_unit_file(
            goal="Test",
            memory_max="4G",
            cpu_quota="50%",
        )
        assert "MemoryMax=4G" in content
        assert "CPUQuota=50%" in content

    def test_generate_env_vars(self):
        """Custom environment variables are included."""
        from wairu.daemon.systemd import generate_unit_file

        content = generate_unit_file(
            goal="Test",
            env_vars={"ANTHROPIC_API_KEY": "sk-test"},
        )
        assert "Environment=ANTHROPIC_API_KEY=sk-test" in content

    def test_generate_config_path(self):
        """Config path appears as environment and CLI flag."""
        from wairu.daemon.systemd import generate_unit_file

        content = generate_unit_file(
            goal="Test",
            config_path="/etc/wairu/config.toml",
        )
        assert "WAIRU_CONFIG=/etc/wairu/config.toml" in content
        assert "--config /etc/wairu/config.toml" in content

    def test_generate_warm_up_flag(self):
        """Warm-up appears in ExecStart when explicitly enabled."""
        from wairu.daemon.systemd import generate_unit_file

        content = generate_unit_file(goal="Test", warm_up=True)
        assert "--warm-up" in content

    def test_write_unit_file(self, tmp_path):
        """write_unit_file creates the file on disk."""
        from wairu.daemon.systemd import write_unit_file

        output = tmp_path / "wairu.service"
        result = write_unit_file(output, goal="Test goal")
        assert result == output
        assert output.exists()
        content = output.read_text()
        assert "Test goal" in content
