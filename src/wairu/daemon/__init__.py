# src/wairu/daemon/__init__.py
"""
Wairu Daemon Module

Provides background daemon functionality for autonomous 24/7 operation.
The daemon runs goals in the background and communicates via IPC
(JSON-over-Unix-socket).

Key components:
    - ``DaemonServer`` — Runs AutonomousSession in background with IPC.
    - ``DaemonClient`` — Async client for communicating with the daemon.
    - ``ipc`` — IPC protocol (messages, framing, commands).
    - ``systemd`` — systemd unit file generation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wairu.daemon.client import DaemonClient
    from wairu.daemon.server import DaemonServer


def __getattr__(name: str):
    """Lazy imports to keep startup fast."""
    if name == "DaemonServer":
        from wairu.daemon.server import DaemonServer

        return DaemonServer
    if name == "DaemonClient":
        from wairu.daemon.client import DaemonClient

        return DaemonClient
    if name == "is_daemon_running":
        from wairu.daemon.server import is_daemon_running

        return is_daemon_running
    if name == "stop_daemon":
        from wairu.daemon.server import stop_daemon

        return stop_daemon
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DaemonClient",
    "DaemonServer",
    "is_daemon_running",
    "stop_daemon",
]
