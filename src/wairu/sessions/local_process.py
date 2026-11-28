"""Bounded local process capture shared by shell tools and detached jobs."""

from __future__ import annotations

import asyncio
import codecs
import os
import signal
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Protocol


class ShellOutputSink(Protocol):
    def append(self, descriptor: int, data: bytes) -> None: ...

    def publish(self, truncated: tuple[bool, bool]) -> dict: ...


shell_output_sink: ContextVar[ShellOutputSink | None] = ContextVar("shell_output_sink", default=None)


class LiveShellOutput:
    """An in-process tail of each pipe for one approved foreground command."""

    TAIL_BYTES = 16 * 1024

    def __init__(self, turn_id: str, step: int, effect_sequence: int) -> None:
        self.turn_id = turn_id
        self.step = step
        self.effect_sequence = effect_sequence
        self.finished = False
        self._tails = {1: bytearray(), 2: bytearray()}
        self._observed = {1: 0, 2: 0}

    def append(self, descriptor: int, data: bytes) -> None:
        tail = self._tails[descriptor]
        tail.extend(data[-self.TAIL_BYTES:])
        del tail[:-self.TAIL_BYTES]
        self._observed[descriptor] += len(data)

    def snapshot(self, stream: str) -> tuple[bytes, int]:
        descriptor = 1 if stream == "stdout" else 2
        tail = self._tails[descriptor]
        return bytes(tail), self._observed[descriptor] - len(tail)

    def finish(self) -> None:
        self.finished = True


class _OutputPreview:
    """Keep bounded UTF-8 text while draining the entire pipe."""

    def __init__(self, limit: int, *, excerpt: bool) -> None:
        self.limit = max(0, limit)
        self.remaining = self.limit
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.parts: list[str] = []
        self.truncated = False
        self.excerpt = excerpt
        self.tail_limit = self.limit - self.limit // 4 if excerpt else 0
        self.tail = ""
        self.observed = 0

    def append(self, data: bytes, *, final: bool = False) -> None:
        if self.truncated and not self.excerpt:
            return
        decoded = self.decoder.decode(data, final=final)
        if self.excerpt:
            self.observed += len(decoded)
        if self.tail_limit and decoded:
            self.tail = (self.tail + decoded[-self.tail_limit:])[-self.tail_limit:]
        prefix = decoded[: self.remaining]
        if prefix:
            self.parts.append(prefix)
            self.remaining -= len(prefix)
        self.truncated |= len(decoded) > len(prefix)

    def finish(self) -> str:
        self.append(b"", final=True)
        text = "".join(self.parts)
        if self.truncated:
            if self.excerpt:
                head = text[:self.limit - self.tail_limit]
                omitted = self.observed - self.limit
                marker = f"... ({omitted} chars omitted) ..."
                return "\n".join(part for part in (head, marker, self.tail) if part)
            return text + f"\n... (truncated at {self.limit} chars)"
        return text


class _CommandCapture(asyncio.SubprocessProtocol):
    def __init__(self, limit: int, *, excerpt: bool) -> None:
        self.stdout = _OutputPreview(limit, excerpt=excerpt)
        self.stderr = _OutputPreview(limit, excerpt=excerpt)
        self.sink = shell_output_sink.get()
        self.closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        if self.sink is not None:
            self.sink.append(fd, data)
        (self.stdout if fd == 1 else self.stderr).append(data)

    def result(self, returncode: int, *, timeout_diagnostic: str = "") -> dict[str, Any]:
        stdout, stderr = self.stdout.finish(), self.stderr.finish()
        result = {
            "returncode": returncode,
            "stdout": stdout,
            "stderr": "\n".join(filter(None, (stderr, timeout_diagnostic))),
            "timed_out": bool(timeout_diagnostic),
        }
        if self.sink is not None:
            outputs = self.sink.publish((self.stdout.truncated, self.stderr.truncated))
            if outputs:
                result["output_artifacts"] = outputs
        return result

    def connection_lost(self, exc: Exception | None) -> None:
        if exc is None:
            self.closed.set_result(None)
        else:
            self.closed.set_exception(exc)


async def _terminate_command(
    transport: asyncio.SubprocessTransport, capture: _CommandCapture, *, grace: float = 0,
) -> None:
    # POSIX shells and ordinary children share the private group created at spawn.
    # Close our read ends too: a detached descendant can retain a pipe descriptor.
    try:
        if os.name == "posix":
            if grace:
                try:
                    os.killpg(transport.get_pid(), signal.SIGTERM)
                    await asyncio.wait_for(asyncio.shield(capture.closed), grace)
                except (ProcessLookupError, TimeoutError):
                    pass
            try:
                os.killpg(transport.get_pid(), signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        transport.close()
        await asyncio.shield(capture.closed)


async def run_local_command(
    command: str | list[str],
    *,
    timeout_seconds: float,
    output_limit: int,
    output_excerpt: bool = False,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stdin_data: bytes | None = None,
    termination_grace: float = 0,
    on_started: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run shell text or exact argv with bounded output and process-group cancellation."""
    capture = _CommandCapture(output_limit, excerpt=output_excerpt)
    loop = asyncio.get_running_loop()
    options = {
        "cwd": cwd, "env": env, "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE,
        "start_new_session": os.name == "posix",
    }
    stdin = asyncio.subprocess.PIPE if stdin_data is not None else None
    if isinstance(command, str):
        pending = loop.subprocess_shell(lambda: capture, command, stdin=stdin, **options)
    else:
        pending = loop.subprocess_exec(lambda: capture, *command,
                                       stdin=asyncio.subprocess.DEVNULL if stdin is None else stdin, **options)
    spawn = asyncio.create_task(pending)
    try:
        transport, _ = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        transport, _ = await spawn
        await _terminate_command(transport, capture, grace=termination_grace)
        raise

    try:
        if stdin_data is not None:
            pipe = transport.get_pipe_transport(0)
            if pipe is not None:
                pipe.write(stdin_data)
                pipe.close()
        if on_started is not None:
            on_started()
        await asyncio.wait_for(asyncio.shield(capture.closed), timeout_seconds)
    except TimeoutError:
        await _terminate_command(transport, capture, grace=termination_grace)
        return capture.result(-1, timeout_diagnostic=f"Command timed out after {timeout_seconds}s")
    except asyncio.CancelledError:
        await _terminate_command(transport, capture, grace=termination_grace)
        raise
    else:
        return capture.result(transport.get_returncode())
    finally:
        transport.close()
