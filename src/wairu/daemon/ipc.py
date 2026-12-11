# src/wairu/daemon/ipc.py
"""
Wairu Daemon IPC Protocol

Provides JSON-over-Unix-socket communication between the daemon server
and CLI clients. Messages are length-prefixed for reliable framing.

Protocol format:
    [4 bytes: message length (big-endian uint32)]
    [N bytes: JSON-encoded message]

Message structure:
    Request:  {"type": "request",  "id": "<uuid>", "command": "<cmd>", "params": {...}}
    Response: {"type": "response", "id": "<uuid>", "data": {...}, "error": null}
    Event:    {"type": "event",    "name": "<event>", "data": {...}}

Messages may also carry an optional ``trace_context`` dictionary containing
W3C Trace Context keys such as ``traceparent`` and ``tracestate``. The field
is telemetry-only; older clients and servers can safely ignore it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from wairu.host.local_socket import local_socket_path

logger = logging.getLogger(__name__)

# Maximum message size: 16 MB
MAX_MESSAGE_SIZE = 16 * 1024 * 1024

# Header size: 4 bytes for uint32 length prefix
HEADER_SIZE = 4
HEADER_FORMAT = "!I"  # big-endian unsigned int


class MessageType(str, Enum):
    """IPC message types."""

    REQUEST = "request"
    RESPONSE = "response"
    EVENT = "event"


class Command(str, Enum):
    """Supported daemon IPC commands."""

    STATUS = "status"
    STOP = "stop"
    PAUSE = "pause"
    RESUME = "resume"
    GOAL_STATUS = "goal_status"
    METRICS = "metrics"
    LOGS = "logs"
    DIAGNOSTICS = "diagnostics"
    PING = "ping"


@dataclass
class IPCMessage:
    """Base IPC message.

    Attributes:
        type: Message type (request, response, event).
        id: Unique message identifier for request/response correlation.
        trace_context: Optional OpenTelemetry/W3C trace carrier propagated
            across the CLI <-> daemon IPC boundary.
    """

    type: MessageType = MessageType.REQUEST
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    trace_context: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize message to dictionary."""
        data: dict[str, Any] = {"type": self.type.value, "id": self.id}
        if self.trace_context:
            data["trace_context"] = dict(self.trace_context)
        return data

    def to_bytes(self) -> bytes:
        """Serialize message to length-prefixed bytes."""
        payload = json.dumps(self.to_dict()).encode("utf-8")
        if len(payload) > MAX_MESSAGE_SIZE:
            raise ValueError(f"Message too large: {len(payload)} bytes (max {MAX_MESSAGE_SIZE})")
        header = struct.pack(HEADER_FORMAT, len(payload))
        return header + payload


@dataclass
class IPCRequest(IPCMessage):
    """IPC request message.

    Attributes:
        command: The command to execute on the daemon.
        params: Optional parameters for the command.
    """

    command: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.type = MessageType.REQUEST

    def to_dict(self) -> dict[str, Any]:
        """Serialize request to dictionary."""
        d = super().to_dict()
        d["command"] = self.command
        d["params"] = self.params
        return d


@dataclass
class IPCResponse(IPCMessage):
    """IPC response message.

    Attributes:
        data: Response payload data.
        error: Error message if the request failed, else None.
    """

    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        self.type = MessageType.RESPONSE

    @property
    def ok(self) -> bool:
        """Whether the response indicates success."""
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        """Serialize response to dictionary."""
        d = super().to_dict()
        d["data"] = self.data
        d["error"] = self.error
        return d


@dataclass
class IPCEvent(IPCMessage):
    """IPC event message (server → client push).

    Attributes:
        name: Event name (e.g., "iteration_complete", "goal_progress").
        data: Event payload data.
    """

    name: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.type = MessageType.EVENT

    def to_dict(self) -> dict[str, Any]:
        """Serialize event to dictionary."""
        d = super().to_dict()
        d["name"] = self.name
        d["data"] = self.data
        return d


def parse_message(data: dict[str, Any]) -> IPCMessage:
    """Parse a dictionary into a typed IPC message.

    Args:
        data: Deserialized JSON dictionary.

    Returns:
        Typed IPCMessage subclass.

    Raises:
        ValueError: If the message type is unknown or data is malformed.
    """
    msg_type = data.get("type")
    msg_id = data.get("id", str(uuid.uuid4())[:8])
    trace_context = _coerce_trace_context(data.get("trace_context"))

    if msg_type == MessageType.REQUEST.value:
        return IPCRequest(
            id=msg_id,
            trace_context=trace_context,
            command=data.get("command", ""),
            params=data.get("params", {}),
        )
    elif msg_type == MessageType.RESPONSE.value:
        return IPCResponse(
            id=msg_id,
            trace_context=trace_context,
            data=data.get("data", {}),
            error=data.get("error"),
        )
    elif msg_type == MessageType.EVENT.value:
        return IPCEvent(
            id=msg_id,
            trace_context=trace_context,
            name=data.get("name", ""),
            data=data.get("data", {}),
        )
    else:
        raise ValueError(f"Unknown message type: {msg_type!r}")


async def read_message(reader: asyncio.StreamReader) -> IPCMessage:
    """Read a single length-prefixed JSON message from a stream.

    Args:
        reader: Async stream reader.

    Returns:
        Parsed IPC message.

    Raises:
        ConnectionError: If the connection is closed.
        ValueError: If the message is malformed or too large.
    """
    # Read length header
    header = await reader.readexactly(HEADER_SIZE)
    (length,) = struct.unpack(HEADER_FORMAT, header)

    if length > MAX_MESSAGE_SIZE:
        raise ValueError(f"Message too large: {length} bytes (max {MAX_MESSAGE_SIZE})")

    # Read payload
    payload = await reader.readexactly(length)
    data = json.loads(payload.decode("utf-8"))

    return parse_message(data)


async def write_message(
    writer: asyncio.StreamWriter,
    message: IPCMessage,
) -> None:
    """Write a single length-prefixed JSON message to a stream.

    Args:
        writer: Async stream writer.
        message: The IPC message to send.
    """
    writer.write(message.to_bytes())
    await writer.drain()


async def send_request(
    socket_path: str,
    command: str,
    params: dict[str, Any] | None = None,
    timeout: float = 10.0,  # noqa: ASYNC109 - public IPC API uses timeout naming.
) -> IPCResponse:
    """Send a request to the daemon and return the response.

    Convenience function that opens a connection, sends a request,
    reads the response, and closes the connection.

    Args:
        socket_path: Path to the Unix domain socket.
        command: Command to execute.
        params: Optional parameters.
        timeout: Timeout in seconds for the entire operation.

    Returns:
        The daemon's response.

    Raises:
        ConnectionError: If the daemon is not reachable.
        TimeoutError: If the operation times out.
    """
    request = IPCRequest(
        command=command,
        params=params or {},
        trace_context=capture_trace_context(),
    )

    try:
        with local_socket_path(Path(socket_path)) as address:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(address),
                timeout=timeout,
            )
    except FileNotFoundError as exc:
        raise ConnectionError(
            f"Daemon socket not found: {socket_path} — is the daemon running?"
        ) from exc
    except ConnectionRefusedError as exc:
        raise ConnectionError(
            f"Connection refused at {socket_path} — is the daemon running?"
        ) from exc

    try:
        await asyncio.wait_for(write_message(writer, request), timeout=timeout)
        response_msg = await asyncio.wait_for(read_message(reader), timeout=timeout)

        if not isinstance(response_msg, IPCResponse):
            raise ValueError(f"Expected response, got {response_msg.type.value}")
        return response_msg
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


def capture_trace_context() -> dict[str, str] | None:
    """Return the current OpenTelemetry trace carrier, if available."""
    try:
        from llmcore.tracing import inject_trace_context
    except ImportError:
        return None

    try:
        return _coerce_trace_context(inject_trace_context())
    except Exception as exc:
        logger.debug("Failed to capture trace context: %s", exc)
        return None


def activate_trace_context(trace_context: dict[str, str] | None) -> None:
    """Make an incoming OpenTelemetry trace carrier active, if possible."""
    carrier = _coerce_trace_context(trace_context)
    if not carrier:
        return

    try:
        from llmcore.tracing import extract_and_set_trace_context
    except ImportError:
        return

    try:
        extract_and_set_trace_context(carrier)
    except Exception as exc:
        logger.debug("Failed to activate trace context: %s", exc)


def _coerce_trace_context(value: Any) -> dict[str, str] | None:
    """Normalize a wire trace carrier to ``dict[str, str]``."""
    if not isinstance(value, dict):
        return None

    carrier = {
        str(key): str(carrier_value)
        for key, carrier_value in value.items()
        if key is not None and carrier_value is not None
    }
    return carrier or None


__all__ = [
    "HEADER_FORMAT",
    "HEADER_SIZE",
    "MAX_MESSAGE_SIZE",
    "Command",
    "IPCEvent",
    "IPCMessage",
    "IPCRequest",
    "IPCResponse",
    "MessageType",
    "activate_trace_context",
    "capture_trace_context",
    "parse_message",
    "read_message",
    "send_request",
    "write_message",
]
