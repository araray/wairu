"""Private terminal control for a supervised POSIX job."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
import os
import select
import signal
import socket
import sqlite3
import struct
import sys
import termios
import time
import tty
from contextlib import suppress
from pathlib import Path
from typing import Literal

from wairu.host.local_socket import is_owner, local_socket_path
from wairu.sessions.live_process_usage import observe_local_process
from wairu.sessions.process_jobs import (
    ACTIVE_JOB_STATES,
    PAGE_BYTES,
    TERMINAL_INPUT_BYTES,
    JobError,
    terminal_control_digest,
)

MAX_INPUT = TERMINAL_INPUT_BYTES
_SIZE = struct.Struct("!HH")
_READY_WAIT = 2
_REQUEST_WAIT = 2
_SIGNALS = {"interrupt": signal.SIGINT, "terminate": signal.SIGTERM}
_SIGNAL_NAMES = {number: name for name, number in _SIGNALS.items()}

# Acquire the controlling terminal in the child before replacing it with the
# requested command. The supervisor can spawn safely while its threads run.
_EXEC_ON_TERMINAL = """
import fcntl
import os
import sys
import termios

fcntl.ioctl(0, termios.TIOCSCTTY, 0)
try:
    os.execvpe(sys.argv[1], sys.argv[1:], os.environ)
except OSError as exc:
    print(f"{sys.argv[1]}: {exc.strerror}", file=sys.stderr)
    sys.exit(127 if isinstance(exc, FileNotFoundError) else 126)
"""


def _endpoints(jobs, job_id):
    journal = jobs.journal.path.resolve()
    key = hashlib.sha256(os.fsencode(journal) + b"\0" + job_id.encode()).hexdigest()[:32]
    legacy = Path("/tmp") / f"wairu-job-tty-{os.getuid()}" / key
    if sys.platform == "linux":
        return journal.parent / "terminals" / key, legacy
    return (legacy,)


def _resize(master, rows, columns):
    if not rows or not columns:
        raise ValueError("Terminal rows and columns must be positive")
    fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))


async def _write_bytes(fd, data):
    remaining = memoryview(data)
    while remaining:
        try:
            remaining = remaining[os.write(fd, remaining):]
        except BlockingIOError:
            await asyncio.sleep(0.01)


async def _handle_input(master, reader, lock, jobs, job_id):
    operation = await reader.readexactly(1)
    dispatch = None
    if operation == b"A":
        dispatch = (await reader.readexactly(16)).hex()
        operation = await reader.readexactly(1)
    first, second = _SIZE.unpack(await reader.readexactly(_SIZE.size))
    if dispatch is None and operation == b"V" and (first, second) == (0, 0):
        return
    if dispatch is None and operation == b"R":
        _resize(master, first, second)
        return
    if operation == b"I" and 0 < first <= MAX_INPUT and second == 0:
        data = await reader.readexactly(first)
        if dispatch:
            digest = terminal_control_digest("send_terminal", {"job_id": job_id, "text": data.decode("utf-8")})
    elif operation == b"S" and first in _SIGNAL_NAMES and second == 0:
        if dispatch:
            digest = terminal_control_digest("signal_terminal", {"job_id": job_id, "signal": _SIGNAL_NAMES[first]})
    else:
        raise ValueError("Invalid terminal request")
    async with lock:
        if dispatch and not await asyncio.to_thread(jobs.begin_terminal_dispatch, job_id, dispatch, digest):
            return
        if operation == b"I":
            await _write_bytes(master, data)
        else:
            group = os.tcgetpgrp(master)
            if group <= 1:
                raise ValueError("There is no terminal foreground group")
            os.killpg(group, first)
        if dispatch:
            await asyncio.to_thread(jobs.acknowledge_terminal_dispatch, job_id, dispatch, digest)


async def _stop_terminal(process, master, done):
    groups = {process.pid}
    with suppress(OSError):
        if (foreground := os.tcgetpgrp(master)) > 1:
            groups.add(foreground)
    for group in groups:
        with suppress(ProcessLookupError):
            os.killpg(group, signal.SIGTERM)
    ready, _ = await asyncio.wait((done,), timeout=0.5)
    if not ready or process.returncode is None:
        for group in groups:
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
        await process.wait()


async def run_terminal(jobs, job_id, argv, *, cwd, timeout_seconds, output, on_process_sample=None):
    master, slave = os.openpty()
    path = identity = server = done = None
    clients = set()
    loop = asyncio.get_running_loop()
    eof = loop.create_future()
    lock = asyncio.Lock()

    def drain():
        try:
            data = os.read(master, 65536)
        except BlockingIOError:
            return
        except OSError as exc:
            data = b""
            if exc.errno != errno.EIO:
                eof.set_exception(exc)
        if data:
            output.append(1, data)
        else:
            loop.remove_reader(master)
            if not eof.done():
                eof.set_result(None)

    async def control(reader, writer):
        if sys.platform == "linux" and not is_owner(writer.get_extra_info("socket")):
            writer.close()
            return
        client = asyncio.current_task()
        clients.add(client)
        try:
            try:
                async with asyncio.timeout(_REQUEST_WAIT):
                    await _handle_input(master, reader, lock, jobs, job_id)
            except (OSError, ValueError, TimeoutError, asyncio.IncompleteReadError, sqlite3.Error):
                writer.write(b"E")
            else:
                writer.write(b"K")
            await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()
            clients.discard(client)

    try:
        os.set_blocking(master, False)
        _resize(master, 24, 80)
        address = _endpoints(jobs, job_id)[0]
        address.parent.mkdir(mode=0o700, exist_ok=True)
        # Binding first makes ownership of the filesystem entry explicit.
        # A failed bind leaves any pre-existing entry untouched.
        listener = socket.socket(socket.AF_UNIX)
        try:
            with local_socket_path(address, listener=True) as endpoint:
                listener.bind(str(endpoint))
                path = address
                identity = endpoint.lstat()
                endpoint.chmod(0o600)
            listener.listen()
            server = await asyncio.start_unix_server(control, sock=listener)
        except BaseException:
            listener.close()
            raise
        env = {**os.environ, "TERM": "xterm-256color"}
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            sys.executable, "-I", "-c", _EXEC_ON_TERMINAL, *argv,
            stdin=slave, stdout=slave, stderr=slave, cwd=cwd, env=env, start_new_session=True,
        ))
        try:
            process = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            process = await spawn
            cancelled_during_spawn = True
        else:
            cancelled_during_spawn = False
        os.close(slave)
        slave = None
        loop.add_reader(master, drain)
        done = asyncio.gather(process.wait(), eof)
        async with observe_local_process(process.pid, on_process_sample):
            try:
                if cancelled_during_spawn:
                    raise asyncio.CancelledError
                code, _ = await asyncio.wait_for(asyncio.shield(done), timeout_seconds)
                return {"returncode": code, "timed_out": False}
            except TimeoutError:
                await _stop_terminal(process, master, done)
                return {"returncode": None, "timed_out": True}
            except BaseException:
                await _stop_terminal(process, master, done)
                raise
    finally:
        if server is not None:
            server.close()
        # A foreground signal can end the job before its acknowledgment is
        # committed. Let accepted control requests drain under their deadline.
        if clients:
            await asyncio.wait(tuple(clients), timeout=_REQUEST_WAIT)
        for client in clients:
            client.cancel()
        if clients:
            await asyncio.gather(*clients, return_exceptions=True)
        if server is not None:
            await server.wait_closed()
        if done is not None:
            done.cancel()
            await asyncio.gather(done, return_exceptions=True)
        loop.remove_reader(master)
        os.close(master)
        if slave is not None:
            os.close(slave)
        if identity is not None:
            with suppress(FileNotFoundError):
                if os.path.samestat(identity, path.lstat()):
                    path.unlink()
        output.flush()


def terminal_job(jobs, job_id):
    job = jobs.inspect(job_id)
    if job.get("terminal") != "pty":
        raise JobError("This job has no interactive terminal")
    return job


def _connect_terminal(client, endpoints):
    for position, path in enumerate(endpoints):
        try:
            with local_socket_path(path, listener=True) as endpoint:
                client.connect(str(endpoint))
        except (FileNotFoundError, ConnectionRefusedError):
            continue
        except (PermissionError, ValueError) as exc:
            if position:
                continue  # An unusable old directory must not block a new job that is starting.
            raise JobError("The job's terminal control directory is unavailable") from exc
        if sys.platform == "linux" and not is_owner(client):
            raise JobError("The terminal supervisor belongs to a different user")
        return True
    return False


def _request(jobs, job_id, data, *, probe=False):
    deadline = time.monotonic() + _READY_WAIT
    endpoints = _endpoints(jobs, job_id)
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(_REQUEST_WAIT + 1)
        while True:
            if terminal_job(jobs, job_id)["state"] not in {"queued", "running"}:
                raise JobError("The job's terminal is no longer running")
            if _connect_terminal(client, endpoints):
                break
            if time.monotonic() >= deadline:
                raise JobError("The job's terminal control is unavailable")
            time.sleep(0.05)
        try:
            client.sendall(data)
            reply = client.recv(1)
            if probe and reply == b"E":
                return False
            if reply == b"K":
                return True
        except OSError as exc:
            raise JobError("No confirmation from the job's terminal") from exc
        raise JobError("The job's terminal did not confirm the request")


def send_input(jobs, job_id, data):
    if not 0 < len(data) <= MAX_INPUT:
        raise JobError(f"Supply 1 to {MAX_INPUT} bytes of terminal input")
    _request(jobs, job_id, b"I" + _SIZE.pack(len(data), 0) + data)


def resize_terminal(jobs, job_id, rows, columns):
    if not (1 <= rows <= 65535 and 1 <= columns <= 65535):
        raise JobError("Terminal rows and columns must be between 1 and 65535")
    _request(jobs, job_id, b"R" + _SIZE.pack(rows, columns))


def signal_foreground(jobs, job_id, name):
    signum = _SIGNALS.get(name)
    if signum is None:
        raise JobError("Use interrupt or terminate for the terminal foreground")
    _request(jobs, job_id, b"S" + _SIZE.pack(signum, 0))


def supports_terminal_dispatch_receipt(jobs, job_id):
    try:
        return _request(jobs, job_id, b"V" + _SIZE.pack(0, 0), probe=True)
    except (JobError, OSError, sqlite3.Error):
        return False


def dispatch_recorded_terminal_control(jobs, call, proof):
    args = call["arguments"]
    if args["job_id"] != proof["job_id"] or terminal_control_digest(call["name"], args) != proof["request_sha256"]:
        raise JobError("The terminal request differs from its recorded dispatch")
    if call["name"] == "send_terminal":
        data = args["text"].encode("utf-8")
        frame = b"I" + _SIZE.pack(len(data), 0) + data
    else:
        frame = b"S" + _SIZE.pack(_SIGNALS[args["signal"]], 0)
    try:
        _request(jobs, proof["job_id"], b"A" + bytes.fromhex(proof["terminal_control"]) + frame)
    except JobError:
        # The acknowledgment can be lost after the supervisor commits it.
        if jobs.terminal_dispatch_acknowledged(proof):
            return
        raise
    if not jobs.terminal_dispatch_acknowledged(proof):
        raise JobError("The terminal did not save a matching dispatch receipt")


async def _read_keys(fd, *, wait):
    if not select.select([fd], [], [], 0)[0]:
        if not wait:
            return None
        loop = asyncio.get_running_loop()
        readable = asyncio.Event()
        loop.add_reader(fd, readable.set)
        try:
            async with asyncio.timeout(0.1):
                await readable.wait()
        except TimeoutError:
            return None
        finally:
            loop.remove_reader(fd)
    try:
        return os.read(fd, 4096)
    except BlockingIOError:
        return None


async def attach_terminal(jobs, job_id, offset=0) -> Literal["detached", "settled"]:
    """Bridge the operator's terminal and report how the attachment ended."""
    await asyncio.to_thread(terminal_job, jobs, job_id)
    input_fd, output_fd = sys.stdin.fileno(), sys.stdout.fileno()
    if not (os.isatty(input_fd) and os.isatty(output_fd)):
        raise JobError("Use a terminal for jobs attach")
    saved = termios.tcgetattr(input_fd)
    blocking = os.get_blocking(output_fd)
    size = None
    try:
        tty.setraw(input_fd)
        os.set_blocking(output_fd, False)
        await _write_bytes(output_fd, b"\r\n[Ctrl+] disconnects from this job]\r\n")
        while True:
            page, data = await asyncio.to_thread(jobs.read, job_id, "stdout", offset, PAGE_BYTES)
            offset = page["next_offset"]
            if gap := page["gap"]:
                await _write_bytes(output_fd, f"\r\n[Wairu output bytes {gap[0]} through {gap[1] - 1} expired]\r\n".encode())
            await _write_bytes(output_fd, data)
            more = offset < page["total_bytes"]
            state = page["job"]["state"]
            if state not in ACTIVE_JOB_STATES:
                if more:
                    continue
                return "settled"
            if state in {"queued", "running"}:
                dimensions = os.get_terminal_size(output_fd)
                if dimensions != size and dimensions.lines and dimensions.columns:
                    try:
                        await asyncio.to_thread(resize_terminal, jobs, job_id, dimensions.lines, dimensions.columns)
                    except JobError:
                        if (await asyncio.to_thread(terminal_job, jobs, job_id))["state"] in {"queued", "running"}:
                            raise
                        continue
                    size = dimensions
            keys = await _read_keys(input_fd, wait=not more)
            if keys is None:
                continue
            if not keys:
                return "detached"
            send, escape, _ = keys.partition(b"\x1d")
            if send and state in {"queued", "running"}:
                try:
                    await asyncio.to_thread(send_input, jobs, job_id, send)
                except JobError:
                    if (await asyncio.to_thread(terminal_job, jobs, job_id))["state"] in {"queued", "running"}:
                        raise
            if escape:
                return "detached"
    finally:
        # A detached full-screen program may have left display modes enabled.
        with suppress(OSError):
            os.write(output_fd, b"\x1b[?1049l\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?2004l\x1b[?25h\x1b[0m")
        with suppress(OSError):
            os.set_blocking(output_fd, blocking)
        with suppress(termios.error):
            termios.tcsetattr(input_fd, termios.TCSAFLUSH, saved)
