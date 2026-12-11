# src/wairu/daemon/server.py
"""
Wairu Daemon Server

Runs an AutonomousSession in the background, accepting IPC commands
over a Unix domain socket. The server manages the full lifecycle:

    1. Parse goal and configuration
    2. Initialize AutonomousSession
    3. Start the autonomous loop + IPC listener concurrently
    4. Checkpoint state periodically
    5. Handle graceful shutdown on SIGTERM/SIGINT or IPC stop command

Usage (programmatic):
    server = DaemonServer(socket_path="/tmp/wairu.sock")
    await server.start(goal="Fix all failing tests", provider="ollama")

Usage (CLI):
    wairu daemon start --goal "Fix all failing tests"
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wairu.daemon.ipc import (
    Command,
    IPCRequest,
    IPCResponse,
    activate_trace_context,
    capture_trace_context,
    read_message,
    write_message,
)
from wairu.sessions.checkpoint_metadata import build_checkpoint_extra
from wairu.sessions.recovery import (
    RecoveryManager,
    create_checkpoint_from_session,
)

if TYPE_CHECKING:
    from wairu.sessions.workflow_schedules import RunOccurrence, WorkflowSchedules
    from wairu.sessions.worktree_handoffs import Review, WorktreeHandoffs

logger = logging.getLogger(__name__)


class DaemonServer:
    """Background daemon that runs an autonomous session.

    The server concurrently:
    - Runs the AutonomousSession's iteration loop
    - Listens for IPC commands on a Unix domain socket
    - Checkpoints session state at configurable intervals

    Args:
        socket_path: Path for the Unix domain socket.
        pid_file: Path for the PID file.
        log_file: Path for the daemon log file.
        data_dir: Data directory for checkpoints.
        checkpoint_interval: Checkpoint every N iterations.
        shutdown_timeout: Seconds to wait for graceful shutdown.
    """

    def __init__(
        self,
        socket_path: str = "/tmp/wairu.sock",
        pid_file: str = "/tmp/wairu.pid",
        log_file: str | None = None,
        data_dir: Path | None = None,
        checkpoint_interval: int = 5,
        shutdown_timeout: float = 30.0,
    ) -> None:
        self.socket_path = socket_path
        self.pid_file = pid_file
        self.log_file = log_file
        self.checkpoint_interval = checkpoint_interval
        self.shutdown_timeout = shutdown_timeout

        self._data_dir = data_dir or (Path.home() / ".local" / "share" / "wairu")
        self._recovery = RecoveryManager(data_dir=self._data_dir)

        # Runtime state
        self._session: Any = None  # AutonomousSession
        self._session_manager: Any = None  # SessionManager
        self._heartbeat: Any = None  # HeartbeatManager (optional)
        self._ipc_server: asyncio.AbstractServer | None = None
        self._ipc_ready = asyncio.Event()
        self._shutdown_event = asyncio.Event()
        self._paused = False
        self._started_at: datetime | None = None
        self._goal_finished = False
        self._handoffs: WorktreeHandoffs | None = None
        self._handoff_poll_seconds = 5
        self._last_handoff: dict[str, str] | None = None
        self._workflow_schedules: WorkflowSchedules | None = None
        self._workflow_poll_seconds = 5
        self._last_workflow: dict[str, str] | None = None

        # Metrics
        self._iteration_count = 0
        self._total_cost = 0.0
        self._last_response = ""

        # StateManager for fine-grained iteration-level state (W4)
        self._state_mgr: Any = None

    @property
    def is_running(self) -> bool:
        """Whether the daemon is currently running."""
        return (self._session is not None or self._queues_enabled) and not self._shutdown_event.is_set()

    @property
    def _queues_enabled(self) -> bool:
        return self._handoffs is not None or self._workflow_schedules is not None

    async def start(
        self,
        goal: str | None,
        provider: str | None = None,
        model: str | None = None,
        execution_engine: str = "lite",
        max_iterations: int = 100,
        max_cost_usd: float = 50.0,
        config_path: Path | None = None,
        warm_up: bool = False,
        handoff_worker: tuple[WorktreeHandoffs, Review] | None = None,
        handoff_poll_seconds: int = 5,
        workflow_worker: tuple[WorkflowSchedules, RunOccurrence] | None = None,
        workflow_poll_seconds: int = 5,
    ) -> None:
        """Serve an autonomous goal and any enabled local scheduler queues.

        This is the main entry point. It runs until shutdown is requested
        or all iterations complete.

        Args:
            goal: Primary goal for the autonomous session.
            provider: LLM provider override.
            model: Model override.
            execution_engine: Autonomous execution engine.
            max_iterations: Maximum iterations for the session.
            max_cost_usd: Maximum cost limit.
            config_path: Optional config file path.
            warm_up: Enable llmcore provider and embedding warm-up during startup.
            handoff_worker: Explicitly bound repository queue and enrolled review runner.
            handoff_poll_seconds: Delay between scans of the handoff queue.
            workflow_worker: Explicitly bound local workflow schedule and runner.
            workflow_poll_seconds: Delay between scans of the workflow queue.
        """
        if not goal and handoff_worker is None and workflow_worker is None:
            raise ValueError("The daemon needs a goal or a scheduled queue")
        if handoff_worker is not None:
            if type(handoff_poll_seconds) is not int or not 1 <= handoff_poll_seconds <= 300:
                raise ValueError("handoff_poll_seconds must be an integer between 1 and 300")
            self._handoffs = handoff_worker[0]
            self._handoff_poll_seconds = handoff_poll_seconds
        if workflow_worker is not None:
            if type(workflow_poll_seconds) is not int or not 1 <= workflow_poll_seconds <= 300:
                raise ValueError("workflow_poll_seconds must be an integer between 1 and 300")
            self._workflow_schedules = workflow_worker[0]
            self._workflow_poll_seconds = workflow_poll_seconds
        self._started_at = datetime.now(timezone.utc)

        # Write PID file
        self._write_pid_file()

        # Set up signal handlers
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._signal_shutdown)

        try:
            if goal:
                await self._init_session(
                    goal=goal,
                    provider=provider,
                    model=model,
                    execution_engine=execution_engine,
                    max_iterations=max_iterations,
                    max_cost_usd=max_cost_usd,
                    config_path=config_path,
                    warm_up=warm_up,
                )
                await self._start_goal_background(config_path)

            # Run IPC server and autonomous loop concurrently
            logger.info(
                "Daemon started — goal=%r socket=%s pid=%d",
                goal,
                self.socket_path,
                os.getpid(),
            )

            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self._run_ipc_server())
                if self._session is not None:
                    tasks.create_task(self._run_autonomous_loop())
                if handoff_worker is not None:
                    tasks.create_task(self._run_handoff_loop(*handoff_worker))
                if workflow_worker is not None:
                    tasks.create_task(self._run_workflow_loop(*workflow_worker))

        except Exception as e:
            logger.error("Daemon error: %s", e, exc_info=True)
            if self._session and not self._goal_finished:
                try:
                    checkpoint = create_checkpoint_from_session(self._session, status="failed")
                    await self._recovery.save_checkpoint(checkpoint)
                except Exception:
                    pass
            raise
        finally:
            await self._cleanup()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.remove_signal_handler(sig)

    async def _start_goal_background(self, config_path: Path | None) -> None:
        self._init_heartbeat(config_path)
        if self._heartbeat is not None:
            await self._heartbeat.start()
            logger.info("Heartbeat started with %d task(s)", len(self._heartbeat._tasks))

        self._init_state_manager(config_path)
        if self._state_mgr is not None:
            try:
                prev_state = await self._state_mgr.load()
                if not prev_state.is_empty:
                    self._restore_session_from_state(prev_state)
                    logger.info("Resuming from iteration %d, phase: %s", prev_state.iteration, prev_state.phase or "unknown")
            except Exception as exc:
                logger.debug("State load failed (non-fatal): %s", exc)

    async def _init_session(
        self,
        goal: str,
        provider: str | None,
        model: str | None,
        execution_engine: str,
        max_iterations: int,
        max_cost_usd: float,
        config_path: Path | None,
        warm_up: bool = False,
    ) -> None:
        """Initialize the AutonomousSession."""
        from wairu.sessions.manager import SessionManager

        self._session_manager = SessionManager(config_path=config_path)
        self._session = await self._session_manager.create_autonomous_session(
            goal=goal,
            provider=provider,
            model=model,
            execution_engine=execution_engine,
            max_iterations=max_iterations,
            max_cost_usd=max_cost_usd,
            warm_up=warm_up,
        )

    def _init_heartbeat(self, config_path: Path | None = None) -> None:
        """Initialize a HeartbeatManager with plugin tasks.

        Creates a HeartbeatManager from config and registers heartbeat
        tasks from all enabled plugins.  Non-fatal — if the heartbeat
        system is unavailable or has no tasks, ``self._heartbeat``
        remains ``None``.
        """
        if self._session is None:
            return

        try:
            from llmcore.autonomous import HeartbeatManager

            # Load heartbeat config
            heartbeat_config = None
            try:
                from llmcore.config.autonomous_config import HeartbeatConfig

                cfg: dict = {}
                if config_path is not None and config_path.exists():
                    import toml

                    cfg = toml.load(config_path)

                hb_section = cfg.get("autonomous", {}).get("heartbeat", {})
                heartbeat_config = (
                    HeartbeatConfig(**hb_section) if hb_section else HeartbeatConfig()
                )
            except Exception:
                heartbeat_config = None

            if heartbeat_config is not None and not getattr(heartbeat_config, "enabled", True):
                return

            manager = (
                HeartbeatManager.from_config(heartbeat_config)
                if heartbeat_config is not None
                else HeartbeatManager()
            )

            # Collect plugin heartbeat tasks
            try:
                plugin_tasks = self._session.get_plugin_heartbeat_tasks()
                for task in plugin_tasks:
                    manager.register(task)
            except Exception as e:
                logger.debug("Plugin heartbeat task collection failed: %s", e)

            if manager._tasks:
                self._heartbeat = manager
            else:
                logger.debug("No heartbeat tasks registered for daemon")

        except ImportError:
            logger.debug("HeartbeatManager not available")
        except Exception as e:
            logger.debug("Heartbeat init failed (non-fatal): %s", e)

    def _init_state_manager(self, config_path: Path | None = None) -> None:
        """Initialize a StateManager for iteration-level checkpointing.

        Reads the state file path from ``[autonomous.state].path`` in config,
        falling back to ``<data_dir>/daemon_state.json``.  Non-fatal — if
        the StateManager module is unavailable, ``self._state_mgr`` stays None.
        """
        try:
            from llmcore.autonomous.state import StateManager

            # Determine state path from config
            state_path: str | None = None
            if config_path is not None and config_path.exists():
                try:
                    import toml

                    cfg = toml.load(config_path)
                    state_path = cfg.get("autonomous", {}).get("state", {}).get("path")
                except Exception:
                    pass

            if not state_path:
                state_path = str(self._data_dir / "daemon_state.json")

            self._state_mgr = StateManager(state_path=state_path)
            logger.debug("StateManager initialized at %s", state_path)

        except ImportError:
            logger.debug("StateManager not available — iteration state disabled")
        except Exception as e:
            logger.debug("StateManager init failed (non-fatal): %s", e)

    def _restore_session_from_state(self, state: Any) -> None:
        """Apply persisted autonomous state to the live session and daemon counters."""
        if self._session is None:
            return

        from wairu.sessions.state_restore import restore_session_from_state, state_total_cost

        restore_session_from_state(self._session, state)
        self._iteration_count = int(getattr(state, "iteration", 0) or 0)
        self._total_cost = state_total_cost(state)

    async def _run_autonomous_loop(self) -> None:
        """Run the autonomous iteration loop until completion or shutdown."""
        if not self._session:
            return

        max_iterations = getattr(self._session, "_max_iterations", 100)

        while self._iteration_count < max_iterations and not self._shutdown_event.is_set():
            # Check if paused
            if self._paused:
                try:
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue

            try:
                result = await self._session.run_iteration()
            except Exception as e:
                logger.error("Iteration %d failed: %s", self._iteration_count + 1, e)
                # Don't crash the loop on individual iteration failures
                await asyncio.sleep(1.0)
                continue

            self._iteration_count += 1
            self._total_cost += result.get("cost", 0.0)

            response = result.get("response", "")
            if response:
                self._last_response = response

            logger.info(
                "Iteration %d: phase=%s cost=%.4f",
                self._iteration_count,
                result.get("phase", "unknown"),
                result.get("cost", 0.0),
            )

            # StateManager checkpoint (fine-grained, every iteration)
            if self._state_mgr is not None:
                try:
                    session_id = getattr(self._session, "session_id", None)
                    await self._state_mgr.checkpoint(
                        session_id=session_id,
                        iteration=self._iteration_count,
                        phase=result.get("phase", "unknown"),
                        solver=result.get("solver"),
                        extra=self._checkpoint_extra(result),
                        tokens_used=self._checkpoint_tokens(result),
                        cost_usd=result.get("cost", 0.0),
                        error=result.get("error", False),
                    )
                except Exception as e:
                    logger.debug("State checkpoint failed (non-fatal): %s", e)

            # Checkpoint periodically (session-level, via RecoveryManager)
            if self._iteration_count % self.checkpoint_interval == 0:
                await self._save_checkpoint()

            # Check if goal is complete
            if result.get("goal_complete", False):
                logger.info("Goal completed after %d iterations", self._iteration_count)
                await self._save_checkpoint(status="completed")
                # Reset iteration-level state on successful completion
                if self._state_mgr is not None:
                    try:
                        await self._state_mgr.reset()
                    except Exception as e:
                        logger.debug("State reset failed (non-fatal): %s", e)
                break

            # Check if escalation needed (log it; daemon can't prompt interactively)
            if result.get("needs_escalation", False):
                logger.warning(
                    "Escalation needed: %s",
                    result.get("escalation_message", "Unknown"),
                )

        # Final checkpoint
        if not self._shutdown_event.is_set():
            await self._save_checkpoint(status="completed")
            self._goal_finished = True

        if not self._queues_enabled:
            self._shutdown_event.set()

    def _may_start_queue_item(self) -> bool:
        return not self._paused and not self._shutdown_event.is_set()

    async def _run_handoff_loop(self, queue: WorktreeHandoffs, review: Review) -> None:
        def observed(result):
            self._last_handoff = {"id": result["id"], "state": result["state"]}
            if "schedule_id" in result:
                self._last_handoff["schedule_id"] = result["schedule_id"]
            logger.info("Scheduled worktree handoff %s: %s", result["id"], result["state"])

        await self._run_scheduled_queue(queue, review, observed, self._handoff_poll_seconds)

    async def _run_workflow_loop(self, queue: WorkflowSchedules, run: RunOccurrence) -> None:
        def observed(result):
            state = "worker_blocked" if "worker" in result else result["state"]
            self._last_workflow = {"id": result["id"], "state": state, "schedule_id": result["schedule"]["id"]}
            logger.info("Scheduled workflow %s: %s", result["id"], state)

        await self._run_scheduled_queue(queue, run, observed, self._workflow_poll_seconds)

    async def _run_scheduled_queue(self, queue, run, observed, poll_seconds) -> None:
        await self._ipc_ready.wait()
        while not self._shutdown_event.is_set():
            if self._may_start_queue_item():
                async for result in queue.run_due(run, may_start=self._may_start_queue_item):
                    observed(result)
            try:
                await asyncio.wait_for(self._shutdown_event.wait(), timeout=poll_seconds)
            except TimeoutError:
                continue

    async def _run_ipc_server(self) -> None:
        """Run the Unix domain socket IPC server."""
        # Clean up stale socket
        # Keep startup deterministic; executor-backed async file helpers can hang here.
        if os.path.exists(self.socket_path):  # noqa: ASYNC240
            os.unlink(self.socket_path)

        self._ipc_server = await asyncio.start_unix_server(
            self._handle_ipc_client,
            path=self.socket_path,
            start_serving=False,
        )
        try:
            os.chmod(self.socket_path, 0o600 if self._queues_enabled else 0o660)
            await self._ipc_server.start_serving()
            self._ipc_ready.set()
            logger.debug("IPC server listening on %s", self.socket_path)
            # Wait until shutdown is requested
            await self._shutdown_event.wait()
        finally:
            self._ipc_server.close()
            await self._ipc_server.wait_closed()

    async def _handle_ipc_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handle a single IPC client connection."""
        try:
            message = await read_message(reader)
            activate_trace_context(message.trace_context)

            with _ipc_dispatch_span(message):
                if not isinstance(message, IPCRequest):
                    response = IPCResponse(
                        id=message.id,
                        error="Expected a request message",
                    )
                else:
                    response = await self._handle_command(message)

                response.trace_context = capture_trace_context()

            await write_message(writer, response)

        except asyncio.IncompleteReadError:
            logger.debug("IPC client disconnected")
        except Exception as e:
            logger.debug("IPC handler error: %s", e)
            try:
                error_resp = IPCResponse(
                    error=f"Internal error: {e}",
                    trace_context=capture_trace_context(),
                )
                await write_message(writer, error_resp)
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _handle_command(self, request: IPCRequest) -> IPCResponse:
        """Dispatch an IPC command and return a response.

        Args:
            request: The incoming IPC request.

        Returns:
            IPCResponse with the result or error.
        """
        cmd = request.command

        try:
            if cmd == Command.PING.value:
                return IPCResponse(id=request.id, data={"pong": True})

            elif cmd == Command.STATUS.value:
                return IPCResponse(id=request.id, data=self._get_status())

            elif cmd == Command.STOP.value:
                logger.info("Stop requested via IPC")
                self._shutdown_event.set()
                return IPCResponse(id=request.id, data={"stopped": True})

            elif cmd == Command.PAUSE.value:
                self._paused = True
                logger.info("Paused via IPC")
                return IPCResponse(id=request.id, data={"paused": True})

            elif cmd == Command.RESUME.value:
                self._paused = False
                logger.info("Resumed via IPC")
                return IPCResponse(id=request.id, data={"resumed": True})

            elif cmd == Command.GOAL_STATUS.value:
                goal_status = None
                if self._session:
                    try:
                        goal_status = self._session.get_goal_status()
                    except Exception:
                        pass
                return IPCResponse(
                    id=request.id,
                    data={"goal_status": goal_status},
                )

            elif cmd == Command.METRICS.value:
                return IPCResponse(id=request.id, data=self._get_metrics())

            elif cmd == Command.DIAGNOSTICS.value:
                return IPCResponse(id=request.id, data=self._get_diagnostics(request))

            elif cmd == Command.LOGS.value:
                n = request.params.get("lines", 50)
                logs = self._read_logs(n)
                return IPCResponse(id=request.id, data={"logs": logs})

            else:
                return IPCResponse(
                    id=request.id,
                    error=f"Unknown command: {cmd}",
                )

        except Exception as e:
            logger.error("Command %s failed: %s", cmd, e)
            return IPCResponse(id=request.id, error=str(e))

    def _get_status(self) -> dict[str, Any]:
        """Build a status dictionary for the current daemon state."""
        uptime = None
        if self._started_at:
            uptime = (datetime.now(timezone.utc) - self._started_at).total_seconds()

        goal = getattr(self._session, "goal", "N/A") if self._session else "N/A"

        return {
            "running": self.is_running,
            "paused": self._paused,
            "pid": os.getpid(),
            "socket": self.socket_path,
            "goal": goal,
            "goal_active": self._session is not None and not self._goal_finished and self.is_running,
            "iteration": self._iteration_count,
            "total_cost": self._total_cost,
            "uptime_seconds": uptime,
            "heartbeat_running": self._heartbeat is not None and self._heartbeat.is_running,
            "heartbeat_tasks": (len(self._heartbeat._tasks) if self._heartbeat is not None else 0),
            "state_tracking": self._state_mgr is not None,
            "worktree_handoffs": {
                "repository": str(self._handoffs.worktrees.origin),
                "poll_seconds": self._handoff_poll_seconds,
                "last": self._last_handoff,
            } if self._handoffs is not None else None,
            "workflow_schedules": {
                "workspace": self._workflow_schedules.workspace,
                "poll_seconds": self._workflow_poll_seconds,
                "last": self._last_workflow,
            } if self._workflow_schedules is not None else None,
            "last_response_preview": (self._last_response[:200] + "...")
            if len(self._last_response) > 200
            else self._last_response,
        }

    def _get_metrics(self) -> dict[str, Any]:
        """Build a metrics dictionary."""
        status = self._get_status()
        status["checkpoint_interval"] = self.checkpoint_interval

        if self._session:
            try:
                plugin_tools = self._session.get_plugin_tools()
                status["plugin_tools_count"] = len(plugin_tools)
            except Exception:
                status["plugin_tools_count"] = 0

        return status

    def _get_diagnostics(self, request: IPCRequest | None = None) -> dict[str, Any]:
        """Build daemon diagnostics with federated P-01 event output."""

        status = self._get_status()
        federated_events: list[dict[str, Any]] = []
        try:
            from wairu.federation import federate_daemon_status

            event = federate_daemon_status(
                status,
                correlation_id=request.id if request else None,
                trace_context=request.trace_context if request else None,
            )
            federated_events.append(event.to_dict())
        except Exception as exc:
            logger.debug("Daemon diagnostics federation skipped: %s", exc)

        return {
            "schema": "wairu.daemon.diagnostics.v1",
            "status": status,
            "federated_events": federated_events,
        }

    def _read_logs(self, lines: int = 50) -> list[str]:
        """Read the last N lines of the log file.

        Args:
            lines: Number of lines to read.

        Returns:
            List of log lines.
        """
        if not self.log_file:
            return ["No log file configured"]

        log_path = Path(self.log_file).expanduser()
        if not log_path.exists():
            return [f"Log file not found: {log_path}"]

        try:
            all_lines = log_path.read_text(encoding="utf-8").splitlines()
            return all_lines[-lines:]
        except Exception as e:
            return [f"Error reading logs: {e}"]

    async def _save_checkpoint(self, status: str = "running") -> None:
        """Save a checkpoint of the current session state."""
        if not self._session:
            return

        try:
            checkpoint = create_checkpoint_from_session(self._session, status=status)
            # Override with our tracked metrics (more accurate)
            checkpoint.iteration = self._iteration_count
            checkpoint.total_cost = self._total_cost
            await self._recovery.save_checkpoint(checkpoint)
        except Exception as e:
            logger.warning("Checkpoint save failed: %s", e)

    def _checkpoint_tokens(self, result: dict[str, Any]) -> int:
        """Return token usage from either Darwin or lite iteration results."""
        return int(result.get("tokens_used", result.get("tokens", 0)) or 0)

    def _checkpoint_extra(self, result: dict[str, Any]) -> dict[str, Any]:
        """Build JSON-safe extra checkpoint metadata for daemon state."""
        return build_checkpoint_extra(result, self._session)

    def _signal_shutdown(self) -> None:
        """Handle SIGTERM/SIGINT by requesting graceful shutdown."""
        logger.info("Shutdown signal received")
        self._shutdown_event.set()

    def _write_pid_file(self) -> None:
        """Write the current PID to the PID file."""
        try:
            Path(self.pid_file).write_text(str(os.getpid()), encoding="utf-8")
        except Exception as e:
            logger.warning("Failed to write PID file: %s", e)

    async def _cleanup(self) -> None:
        """Clean up resources on shutdown."""
        logger.info("Cleaning up daemon resources")

        # Stop heartbeat
        if self._heartbeat is not None:
            try:
                await self._heartbeat.stop()
            except Exception as e:
                logger.debug("Heartbeat stop error: %s", e)
            self._heartbeat = None

        # Save final state (preserve for recovery on non-complete shutdown)
        if self._state_mgr is not None:
            try:
                if not self._goal_finished:
                    await self._state_mgr.checkpoint(
                        session_id=getattr(self._session, "session_id", None),
                        iteration=self._iteration_count,
                        phase="shutdown",
                        extra=self._checkpoint_extra({}) if self._session is not None else None,
                    )
            except Exception as e:
                logger.debug("Final state save error: %s", e)
            self._state_mgr = None

        # Close session
        if self._session:
            try:
                await self._session.close()
            except Exception as e:
                logger.debug("Session close error: %s", e)
            self._session = None

        # Close session manager
        if self._session_manager:
            try:
                await self._session_manager.close()
            except Exception as e:
                logger.debug("Session manager close error: %s", e)
            self._session_manager = None

        # Close IPC server
        if self._ipc_server:
            try:
                self._ipc_server.close()
            except Exception:
                pass

        # Remove socket file
        # Keep shutdown deterministic; executor-backed async file helpers can hang here.
        if os.path.exists(self.socket_path):  # noqa: ASYNC240
            try:
                os.unlink(self.socket_path)
            except Exception:
                pass

        # Remove PID file
        if os.path.exists(self.pid_file):  # noqa: ASYNC240
            try:
                os.unlink(self.pid_file)
            except Exception:
                pass

        logger.info("Daemon stopped")
        self._handoffs = None
        self._workflow_schedules = None


def _ipc_dispatch_span(message: Any):
    """Create a daemon IPC dispatch span when llmcore tracing is available."""
    try:
        from llmcore.tracing import create_span, get_tracer
    except ImportError:
        return nullcontext()

    try:
        raw_type = getattr(message, "type", "")
        msg_type = getattr(raw_type, "value", str(raw_type))
        command = str(getattr(message, "command", "") or "")
        span_name = f"wairu.daemon.ipc.{command or msg_type or 'message'}"
        return create_span(
            get_tracer("wairu.daemon"),
            span_name,
            **{
                "ipc.message_id": str(getattr(message, "id", "") or ""),
                "ipc.message_type": msg_type,
                "wairu.daemon.command": command,
            },
        )
    except Exception as exc:
        logger.debug("Failed to create daemon IPC span: %s", exc)
        return nullcontext()


def is_daemon_running(
    pid_file: str = "/tmp/wairu.pid",
    socket_path: str = "/tmp/wairu.sock",
) -> int | None:
    """Check if a daemon is currently running.

    Args:
        pid_file: Path to the PID file.
        socket_path: Path to the Unix socket.

    Returns:
        The PID if the daemon is running, None otherwise.
    """
    pid_path = Path(pid_file)
    if not pid_path.exists():
        return None

    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None

    # Check if process is alive
    try:
        os.kill(pid, 0)
        return pid
    except (ProcessLookupError, PermissionError):
        # Stale PID file — clean up
        try:
            pid_path.unlink(missing_ok=True)
            Path(socket_path).unlink(missing_ok=True)
        except Exception:
            pass
        return None


def stop_daemon(pid_file: str = "/tmp/wairu.pid") -> bool:
    """Stop a running daemon by sending SIGTERM.

    Args:
        pid_file: Path to the PID file.

    Returns:
        True if SIGTERM was sent, False if daemon not found.
    """
    pid_path = Path(pid_file)
    if not pid_path.exists():
        return False

    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        os.kill(pid, signal.SIGTERM)
        return True
    except (ValueError, OSError, ProcessLookupError):
        return False


__all__ = [
    "DaemonServer",
    "is_daemon_running",
    "stop_daemon",
]
