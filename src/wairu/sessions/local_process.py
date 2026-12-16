"""Bounded local process capture shared by shell tools and detached jobs."""

from __future__ import annotations

import asyncio
import codecs
import os
import signal
import subprocess
import sys
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, closing, nullcontext, suppress
from contextvars import ContextVar
from inspect import isawaitable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeVar

from wairu.sessions.journal import drain_write
from wairu.sessions.live_process_usage import observe_local_process
from wairu.sessions.process_usage import encode_resource_usage, valid_resource_usage

if TYPE_CHECKING:
    from wairu.sessions.windows_command_job import WindowsCommandJob

BASH_PATH = "/bin/bash"
MAX_OUTPUT_TAIL_LINES = 2_000
DEFAULT_SPILL_BUFFER_BYTES = 256 * 1024
MAX_SPILL_BUFFER_BYTES = 4 * 1024 * 1024
_PipeText = TypeVar("_PipeText", str, bytes)
_PipeChunk = Callable[[int, bytes], None]


def last_output_lines(text: _PipeText, limit: int, newline: _PipeText) -> _PipeText:
    """Select the suffix of a pipe, retaining its original line endings."""
    if limit <= 0:
        return text
    # A trailing newline belongs to the previous line. An unterminated
    # final line counts as a line too.
    boundaries = limit + text.endswith(newline)
    parts = text.rsplit(newline, boundaries)
    return newline.join(parts[1:]) if len(parts) > boundaries else text


def valid_output_tail_lines(value: Any) -> bool:
    return type(value) is int and 0 <= value <= MAX_OUTPUT_TAIL_LINES


def valid_spill_buffer_bytes(value: Any) -> bool:
    return type(value) is int and 0 < value <= MAX_SPILL_BUFFER_BYTES


def shell_command_argv(command: str, *, pipefail: bool) -> list[str]:
    if os.name == "nt":
        from wairu.sessions.windows_command_job import windows_shell_executable

        if pipefail:
            raise ValueError("Windows shell commands do not support Bash pipefail")
        return [windows_shell_executable(), "/c", command]
    if pipefail:
        return [BASH_PATH, "--noprofile", "--norc", "-o", "pipefail", "-c", command]
    return ["/bin/sh", "-c", command]


class ShellOutputSink(Protocol):
    """Publish on the owning thread or let the sink arrange async I/O."""

    def append(self, descriptor: int, data: bytes) -> None: ...

    def publish(self, truncated: tuple[bool, bool]) -> dict | Awaitable[dict]: ...


class ShellPipeCapture(NamedTuple):
    observe: _PipeChunk | None
    write: _PipeChunk


def split_shell_pipe_capture(sink: ShellOutputSink | None) -> ShellPipeCapture | None:
    split = getattr(sink, "split_capture", None)
    return split() if split is not None else None


shell_output_sink: ContextVar[ShellOutputSink | None] = ContextVar("shell_output_sink", default=None)


class LiveShellOutput:
    """An in-process tail of each pipe for one approved foreground command."""

    TAIL_BYTES = 16 * 1024

    def __init__(self, turn_id: str, step: int, effect_sequence: int) -> None:
        self.turn_id = turn_id
        self.step = step
        self.effect_sequence = effect_sequence
        self.finished = False
        self.resource_usage = None
        self.process_sample = None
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

    def observe_process_sample(self, sample: dict) -> None:
        if not self.finished:
            self.process_sample = sample

    def finish(self, resource_usage=None) -> None:
        if self.finished:
            return
        self.resource_usage = resource_usage
        self.finished = True


class _OutputPreview:
    """Keep bounded UTF-8 text while draining the entire pipe."""

    def __init__(self, limit: int, *, excerpt: bool, tail_lines: int = 0) -> None:
        self.limit = max(0, limit)
        self.remaining = self.limit
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.parts: list[str] = []
        self.truncated = False
        self.excerpt = excerpt
        self.tail_lines = tail_lines
        self.tail_limit = self.limit if tail_lines else self.limit - self.limit // 4 if excerpt else 0
        self.tail = ""
        self.observed = 0

    def append(self, data: bytes, *, final: bool = False) -> None:
        if self.truncated and not (self.excerpt or self.tail_lines):
            return
        decoded = self.decoder.decode(data, final=final)
        if self.excerpt or self.tail_lines:
            self.observed += len(decoded)
        if self.tail_limit and decoded:
            self.tail = (self.tail + decoded[-self.tail_limit:])[-self.tail_limit:]
        if self.tail_lines:
            self.truncated = self.observed > self.limit
            return
        prefix = decoded[: self.remaining]
        if prefix:
            self.parts.append(prefix)
            self.remaining -= len(prefix)
        self.truncated |= len(decoded) > len(prefix)

    def finish(self) -> str:
        self.append(b"", final=True)
        if self.tail_lines:
            text = last_output_lines(self.tail, self.tail_lines, "\n")
            omitted = self.observed - len(text)
            self.truncated = omitted > 0
            if self.truncated:
                return "\n".join(filter(None, (f"... ({omitted} chars omitted) ...", text)))
            return text
        text = "".join(self.parts)
        if self.truncated:
            if self.excerpt:
                head = text[:self.limit - self.tail_limit]
                omitted = self.observed - self.limit
                marker = f"... ({omitted} chars omitted) ..."
                return "\n".join(part for part in (head, marker, self.tail) if part)
            return text + f"\n... (truncated at {self.limit} chars)"
        return text


class _SpillBuffer:
    """Serialize staged writes and pause both pipes while storage falls behind."""

    def __init__(self, write: _PipeChunk, limit: int, set_reading: Callable[[bool], None]) -> None:
        self.write = write
        self.limit = limit
        self.set_reading = set_reading
        self.pending: list[tuple[int, bytes]] = []
        self.buffered_bytes = 0
        self.writer: asyncio.Task[None] | None = None
        self.paused = False
        self.failure: Exception | None = None

    def append(self, fd: int, data: bytes) -> None:
        if self.failure is not None:
            return
        self.pending.append((fd, data))
        self.buffered_bytes += len(data)
        if self.buffered_bytes >= self.limit and not self.paused:
            self.paused = True
            self.set_reading(False)
        if self.writer is None:
            self.writer = asyncio.create_task(self._flush())

    def _write_batch(self, chunks: list[tuple[int, bytes]]) -> int:
        total = 0
        for fd, data in chunks:
            self.write(fd, data)
            total += len(data)
        return total

    def _resume_reading(self) -> None:
        if self.paused:
            self.paused = False
            self.set_reading(True)

    async def _flush(self) -> None:
        try:
            while self.pending:
                batch, self.pending = self.pending, []
                written = await asyncio.to_thread(self._write_batch, batch)
                self.buffered_bytes -= written
                if self.buffered_bytes < self.limit:
                    self._resume_reading()
        except Exception as exc:
            self.failure = exc
            self.pending.clear()
            self.buffered_bytes = 0
        finally:
            self.writer = None
            self._resume_reading()

    async def drain(self) -> None:
        if self.writer is not None:
            _, cancelled = await drain_write(self.writer)
            if cancelled is not None:
                raise cancelled
        if self.failure is not None:
            raise self.failure


class _CommandCapture(asyncio.SubprocessProtocol):
    def __init__(
        self, limit: int, *, excerpt: bool, tail_lines: int, spill_buffer_bytes: int,
        on_exit: Callable[[dict[str, Any]], Awaitable[None]] | None,
    ) -> None:
        self.stdout = _OutputPreview(limit, excerpt=excerpt, tail_lines=tail_lines)
        self.stderr = _OutputPreview(limit, excerpt=excerpt, tail_lines=tail_lines)
        self.sink = shell_output_sink.get()
        self.on_exit = on_exit
        self.closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.set_pipe_reading: Callable[[bool], None] | None = None
        self.output_closed = False
        split = split_shell_pipe_capture(self.sink)
        self.observe = split.observe if split else None
        self.spill = _SpillBuffer(split.write, spill_buffer_bytes, self._set_reading) if split else None

    def _set_reading(self, enabled: bool) -> None:
        if self.set_pipe_reading is not None:
            self.set_pipe_reading(enabled)

    def connection_made(self, transport: asyncio.SubprocessTransport) -> None:
        def set_reading(enabled: bool) -> None:
            for descriptor in (1, 2):
                if pipe := transport.get_pipe_transport(descriptor):
                    if enabled:
                        pipe.resume_reading()
                    else:
                        pipe.pause_reading()

        self.set_pipe_reading = set_reading

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        if self.output_closed:
            return
        if self.spill is not None:
            if self.observe is not None:
                self.observe(fd, data)
            self.spill.append(fd, data)
        elif self.sink is not None:
            self.sink.append(fd, data)
        (self.stdout if fd == 1 else self.stderr).append(data)

    async def drain_storage(self) -> None:
        if self.spill is not None:
            await self.spill.drain()

    async def close_storage(self) -> None:
        self.output_closed = True
        self.set_pipe_reading = None
        await self.drain_storage()

    async def result(self, returncode: int, *, timeout_diagnostic: str = "") -> dict[str, Any]:
        stdout, stderr = self.stdout.finish(), self.stderr.finish()
        result: dict[str, Any] = {
            "returncode": returncode,
            "stdout": stdout,
            "stderr": "\n".join(filter(None, (stderr, timeout_diagnostic))),
            "timed_out": bool(timeout_diagnostic),
        }

        async def settle() -> None:
            await self.drain_storage()
            if self.sink is not None:
                publication = self.sink.publish((self.stdout.truncated, self.stderr.truncated))
                outputs = await publication if isawaitable(publication) else publication
                if outputs:
                    result["output_artifacts"] = outputs
            if self.on_exit is not None:
                await self.on_exit(result)

        if self.sink is not None or self.on_exit is not None:
            # The process has already exited. Finish publishing its output and
            # record the known result before cancellation releases the capture.
            _, cancelled = await drain_write(settle())
            if cancelled is not None:
                raise cancelled
        return result

    def connection_lost(self, exc: Exception | None) -> None:
        if exc is None:
            self.closed.set_result(None)
        else:
            self.closed.set_exception(exc)


async def _terminate_command(
    transport: asyncio.SubprocessTransport, capture: _CommandCapture, *, grace: float = 0,
    windows_job: WindowsCommandJob | None = None,
) -> None:
    # POSIX shells and ordinary children share the private group created at spawn.
    # Close our read ends too: a detached descendant can retain a pipe descriptor.
    try:
        if os.name == "posix" and grace:
            with suppress(ProcessLookupError, TimeoutError):
                os.killpg(transport.get_pid(), signal.SIGTERM)
                await asyncio.wait_for(asyncio.shield(capture.closed), grace)
    finally:
        try:
            # An operator stop can interrupt the timeout's graceful wait.
            if windows_job is not None:
                windows_job.terminate()
            elif os.name == "posix":
                with suppress(ProcessLookupError):
                    os.killpg(transport.get_pid(), signal.SIGKILL)
        finally:
            transport.close()
            _, interrupted = await drain_write(capture.closed)
            if interrupted is not None:
                raise interrupted


async def _await_child_exit(pid: int) -> None:
    """Observe exit and leave the process waitable for wait4."""
    try:
        descriptor = os.pidfd_open(pid)
    except (AttributeError, OSError):
        # Older or restricted kernels can still check exit without blocking or reaping.
        while os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:  # noqa: ASYNC110, ASYNC222
            await asyncio.sleep(0.025)
        return

    loop = asyncio.get_running_loop()
    exited = loop.create_future()

    def ready():
        loop.remove_reader(descriptor)
        if not exited.done():
            exited.set_result(None)

    try:
        loop.add_reader(descriptor, ready)
        await exited
    finally:
        loop.remove_reader(descriptor)
        os.close(descriptor)


def _reap_with_usage(process):
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    return encode_resource_usage(usage)


async def _run_accounted_command(command, capture, options, timeout_seconds, on_usage, on_process_sample):
    # asyncio's subprocess watcher reaps with waitpid. Own the wait for this child
    # so concurrent children cannot either consume or inflate its measurements.
    process = subprocess.Popen(command, shell=isinstance(command, str), bufsize=0, **options)  # noqa: ASYNC220
    loop = asyncio.get_running_loop()
    pipes = ((1, process.stdout), (2, process.stderr))
    readers: dict[int, tuple[int, asyncio.Future[None]]] = {}
    timed_out = False
    settled = False

    def read_pipe(descriptor, fd, done):
        if done.done():
            return
        try:
            chunk = os.read(fd, 256 * 1024)
            if chunk:
                capture.pipe_data_received(descriptor, chunk)
                return
        except BlockingIOError:
            return
        except Exception as exc:
            done.set_exception(exc)
        else:
            done.set_result(None)
        loop.remove_reader(fd)

    def set_reading(enabled: bool) -> None:
        for fd, (descriptor, done) in readers.items():
            if not done.done():
                if enabled:
                    loop.add_reader(fd, read_pipe, descriptor, fd, done)
                else:
                    loop.remove_reader(fd)

    capture.set_pipe_reading = set_reading
    async with observe_local_process(process.pid, on_process_sample):
        try:
            async with asyncio.timeout(timeout_seconds):
                for descriptor, pipe in pipes:
                    fd = pipe.fileno()
                    os.set_blocking(fd, False)
                    done = loop.create_future()
                    readers[fd] = (descriptor, done)
                set_reading(True)
                await asyncio.gather(*(done for _, done in readers.values()))
                await _await_child_exit(process.pid)
            settled = True
        except TimeoutError:
            timed_out = True
        finally:
            if not settled:
                # Keep the leader waitable through kill to preserve the group identity
                # even when a descendant has held a stdout or stderr descriptor open.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            for fd, (_, done) in readers.items():
                loop.remove_reader(fd)
                done.cancel()
            for _, pipe in pipes:
                pipe.close()
            if settled:
                usage = _reap_with_usage(process)
            else:
                usage = await asyncio.shield(asyncio.to_thread(_reap_with_usage, process))

    if valid_resource_usage(usage):
        on_usage(usage)
    if timed_out:
        return await capture.result(-1, timeout_diagnostic=f"Command timed out after {timeout_seconds}s")
    return await capture.result(process.returncode)


async def _run_protocol_command(
    command, capture, options, *, timeout_seconds, stdin_data, termination_grace,
    on_started, on_process_sample, shell_executable,
):
    loop = asyncio.get_running_loop()
    job_scope: AbstractContextManager[WindowsCommandJob | None] = nullcontext()
    if sys.platform == "win32":
        from wairu.sessions.windows_command_job import WindowsCommandJob

        job_scope = closing(WindowsCommandJob())
    with job_scope as windows_job:
        if windows_job is not None:
            command = windows_job.wrap(command, shell_executable=shell_executable)
        if isinstance(command, str):
            pending = loop.subprocess_shell(lambda: capture, command, **options)
        else:
            pending = loop.subprocess_exec(lambda: capture, *command, **options)
        spawn = asyncio.create_task(pending)
        try:
            transport, _ = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            (transport, _), _ = await drain_write(spawn)
            await _terminate_command(transport, capture, grace=termination_grace, windows_job=windows_job)
            raise

        timed_out = False
        async with observe_local_process(transport.get_pid(), on_process_sample):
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
                await _terminate_command(transport, capture, grace=termination_grace, windows_job=windows_job)
                timed_out = True
            except asyncio.CancelledError:
                await _terminate_command(transport, capture, grace=termination_grace, windows_job=windows_job)
                raise
            else:
                if windows_job is not None and not windows_job.release_completed():
                    detail = capture.stderr.finish().strip()
                    raise OSError(detail or "Windows command failed to start in its job")
            finally:
                transport.close()
    if timed_out:
        return await capture.result(-1, timeout_diagnostic=f"Command timed out after {timeout_seconds}s")
    return await capture.result(transport.get_returncode())


async def run_local_command(
    command: str | list[str],
    *,
    timeout_seconds: float,
    output_limit: int,
    output_excerpt: bool = False,
    output_tail_lines: int = 0,
    spill_buffer_bytes: int = DEFAULT_SPILL_BUFFER_BYTES,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stdin_data: bytes | None = None,
    termination_grace: float = 0,
    on_started: Callable[[], None] | None = None,
    on_usage: Callable[[dict], None] | None = None,
    on_process_sample: Callable[[dict], None] | None = None,
    on_exit: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    shell_executable: str | None = None,
) -> dict[str, Any]:
    """Run a bounded command, then call on_exit with the retained exit result."""
    if not valid_spill_buffer_bytes(spill_buffer_bytes):
        raise ValueError(f"spill_buffer_bytes must be an integer from 1 through {MAX_SPILL_BUFFER_BYTES}.")
    capture = _CommandCapture(
        output_limit, excerpt=output_excerpt, tail_lines=output_tail_lines,
        spill_buffer_bytes=spill_buffer_bytes, on_exit=on_exit,
    )
    options = {
        "cwd": cwd, "env": env, "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE,
        "start_new_session": os.name == "posix",
        "stdin": asyncio.subprocess.DEVNULL if stdin_data is None else asyncio.subprocess.PIPE,
    }
    try:
        if (sys.platform == "linux" and on_usage is not None
                and stdin_data is None and on_started is None and not termination_grace):
            return await _run_accounted_command(command, capture, options, timeout_seconds, on_usage, on_process_sample)
        return await _run_protocol_command(
            command, capture, options, timeout_seconds=timeout_seconds, stdin_data=stdin_data,
            termination_grace=termination_grace, on_started=on_started,
            on_process_sample=on_process_sample, shell_executable=shell_executable,
        )
    finally:
        await capture.close_storage()
