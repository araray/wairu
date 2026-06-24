# src/wairu/daemon/client.py
"""
Wairu Daemon Client

Provides a high-level async client for communicating with the daemon server
via IPC. Used by the CLI commands (wairu daemon status/stop/logs) to query
and control the running daemon.

Usage:
    client = DaemonClient(socket_path="/tmp/wairu.sock")
    status = await client.status()
    await client.stop()
"""

from __future__ import annotations

import logging
from typing import Any

from wairu.daemon.ipc import Command, IPCResponse, send_request

logger = logging.getLogger(__name__)


class DaemonClient:
    """Client for communicating with the Wairu daemon.

    Args:
        socket_path: Path to the daemon's Unix domain socket.
        timeout: Default timeout for IPC operations in seconds.
    """

    def __init__(
        self,
        socket_path: str = "/tmp/wairu.sock",
        timeout: float = 10.0,
    ) -> None:
        self.socket_path = socket_path
        self.timeout = timeout

    async def ping(self) -> bool:
        """Check if the daemon is responding.

        Returns:
            True if the daemon responded with pong.
        """
        try:
            resp = await send_request(
                self.socket_path,
                Command.PING.value,
                timeout=self.timeout,
            )
            return resp.ok and resp.data.get("pong") is True
        except (ConnectionError, TimeoutError):
            return False

    async def status(self) -> dict[str, Any]:
        """Get the daemon's current status.

        Returns:
            Status dictionary with keys: running, paused, pid, goal,
            iteration, total_cost, uptime_seconds, etc.

        Raises:
            ConnectionError: If the daemon is not reachable.
        """
        resp = await self._send(Command.STATUS.value)
        return resp.data

    async def stop(self) -> bool:
        """Request the daemon to stop gracefully.

        Returns:
            True if the stop was acknowledged.

        Raises:
            ConnectionError: If the daemon is not reachable.
        """
        resp = await self._send(Command.STOP.value)
        return resp.data.get("stopped", False)

    async def pause(self) -> bool:
        """Pause the autonomous loop.

        Returns:
            True if pause was acknowledged.

        Raises:
            ConnectionError: If the daemon is not reachable.
        """
        resp = await self._send(Command.PAUSE.value)
        return resp.data.get("paused", False)

    async def resume(self) -> bool:
        """Resume a paused autonomous loop.

        Returns:
            True if resume was acknowledged.

        Raises:
            ConnectionError: If the daemon is not reachable.
        """
        resp = await self._send(Command.RESUME.value)
        return resp.data.get("resumed", False)

    async def goal_status(self) -> dict[str, Any] | None:
        """Get goal manager status.

        Returns:
            Goal status dictionary or None.
        """
        resp = await self._send(Command.GOAL_STATUS.value)
        return resp.data.get("goal_status")

    async def metrics(self) -> dict[str, Any]:
        """Get daemon metrics.

        Returns:
            Metrics dictionary.
        """
        resp = await self._send(Command.METRICS.value)
        return resp.data

    async def diagnostics(self) -> dict[str, Any]:
        """Get daemon diagnostics with federated event output.

        Returns:
            Diagnostics dictionary containing daemon status and
            P-01-compatible federated events.
        """
        resp = await self._send(Command.DIAGNOSTICS.value)
        return resp.data

    async def logs(self, lines: int = 50) -> list[str]:
        """Get recent daemon log lines.

        Args:
            lines: Number of lines to retrieve.

        Returns:
            List of log lines.
        """
        resp = await self._send(Command.LOGS.value, params={"lines": lines})
        return resp.data.get("logs", [])

    async def _send(
        self,
        command: str,
        params: dict[str, Any] | None = None,
    ) -> IPCResponse:
        """Send a command and return the response.

        Args:
            command: IPC command string.
            params: Optional parameters.

        Returns:
            IPCResponse from the daemon.

        Raises:
            ConnectionError: If the daemon is not reachable.
            RuntimeError: If the daemon returned an error.
        """
        resp = await send_request(
            self.socket_path,
            command,
            params=params,
            timeout=self.timeout,
        )

        if not resp.ok:
            raise RuntimeError(f"Daemon error: {resp.error}")

        return resp


__all__ = ["DaemonClient"]
