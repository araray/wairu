"""Async Python client for the inherited-pipe host protocol."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from wairu.host.protocol import MAJOR, MAX_FRAME, MINOR, HostError


class HostConnectionError(ConnectionError):
    """The connection lost framing, timed out, or stopped responding."""


class HostClient:
    def __init__(self, process: asyncio.subprocess.Process, timeout: float):
        self._process = process
        self._timeout = timeout
        self._lock = asyncio.Lock()
        self._next = 0
        self._usable = True
        self.hello: dict[str, Any] = {}

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        """Send one request. Recover a lost receipt by reconnecting."""
        async with self._lock:
            if not self._usable:
                raise HostConnectionError("Open a new host connection")
            self._next += 1
            request_id = str(self._next)
            frame = json.dumps(
                {"v": MAJOR, "id": request_id, "method": method, "params": params},
                allow_nan=False, separators=(",", ":"),
            ).encode("ascii") + b"\n"
            if len(frame) > self.hello.get("max_frame", MAX_FRAME):
                raise ValueError("Request exceeds the negotiated host frame limit")

            try:
                async with asyncio.timeout(self._timeout):
                    self._process.stdin.write(frame)
                    await self._process.stdin.drain()
                    line = await self._process.stdout.readline()
                    if len(line) > MAX_FRAME or not line.endswith(b"\n"):
                        raise ValueError("Missing response frame")
                    response = json.loads(line.decode("utf-8"))
                if (
                    not isinstance(response, dict)
                    or type(response.get("v")) is not int or response["v"] != MAJOR
                    or response.get("id") != request_id
                ):
                    raise ValueError("Response does not match the request")
                if response.keys() == {"v", "id", "result"} and isinstance(response["result"], dict):
                    return response["result"]
                error = response.get("error")
                if (
                    response.keys() != {"v", "id", "error"} or not isinstance(error, dict)
                    or not isinstance(error.get("code"), str) or not isinstance(error.get("message"), str)
                ):
                    raise ValueError("Malformed host error")
            except asyncio.CancelledError:
                self._usable = False
                raise
            except (OSError, ValueError, RecursionError) as exc:
                self._usable = False
                raise HostConnectionError("The host reply is unavailable. Reconnect and check its receipt.") from exc
            raise HostError(error["code"], error["message"],
                            **{k: v for k, v in error.items() if k not in ("code", "message")})


@asynccontextmanager
async def connect_host(
    workspace: str | Path, *, read_only: bool = False, request_timeout: float = 10.0,
    command: Sequence[str] = ("wairu", "host"), env: Mapping[str, str] | None = None,
) -> AsyncIterator[HostClient]:
    """Launch a host under the local user's authority in an exact workspace."""
    process = await asyncio.create_subprocess_exec(
        *command, *(("--read-only",) if read_only else ()), cwd=workspace, env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=MAX_FRAME,
    )
    client = HostClient(process, request_timeout)
    try:
        hello = await client.call("hello", min_minor=MINOR, max_minor=MINOR)
        if (
            type(hello.get("major")) is not int or hello["major"] != MAJOR
            or type(hello.get("minor")) is not int or hello["minor"] != MINOR
            or type(hello.get("max_frame")) is not int or not 1 <= hello["max_frame"] <= MAX_FRAME
            or not isinstance(hello.get("instance_id"), str)
            or not isinstance(hello.get("capabilities"), list)
            or not all(isinstance(method, str) for method in hello["capabilities"])
        ):
            raise HostConnectionError("The host hello has an incompatible shape")
        client.hello = hello
        yield client
    finally:
        client._usable = False
        try:
            await asyncio.wait_for(process.communicate(), timeout=2)
        except TimeoutError:
            if process.returncode is None:
                process.kill()
            await process.communicate()
