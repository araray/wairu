"""Private terminal control for a supervised POSIX job."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
import os
import signal
import socket
import stat
import struct
import sys
import termios
import time
from contextlib import suppress
from pathlib import Path

from wairu.sessions.process_jobs import JobError

MAX_INPUT = 16 * 1024
_SIZE = struct.Struct("!HH")
_READY_WAIT = 2
_REQUEST_WAIT = 2
_SIGNALS = {"interrupt": signal.SIGINT, "terminate": signal.SIGTERM}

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


def _endpoint(jobs, job_id, *, create=False):
    directory = Path("/tmp") / f"wairu-job-tty-{os.getuid()}"
    if create:
        directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise JobError("The local terminal control directory is unavailable")
    key = hashlib.sha256(os.fsencode(jobs.journal.path.resolve()) + b"\0" + job_id.encode()).hexdigest()
    return directory / key[:32]


def _resize(master, rows, columns):
    if not rows or not columns:
        raise ValueError("Terminal rows and columns must be positive")
    fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))


async def _write_input(master, data):
    remaining = memoryview(data)
    while remaining:
        try:
            remaining = remaining[os.write(master, remaining):]
        except BlockingIOError:
            await asyncio.sleep(0.01)


async def _handle_input(master, reader, lock):
    operation, size = await reader.readexactly(1), await reader.readexactly(_SIZE.size)
    first, second = _SIZE.unpack(size)
    if operation == b"I" and 0 < first <= MAX_INPUT and second == 0:
        data = await reader.readexactly(first)
        async with lock:
            await _write_input(master, data)
    elif operation == b"R":
        _resize(master, first, second)
    elif operation == b"S" and first in _SIGNALS.values() and second == 0:
        group = os.tcgetpgrp(master)
        if group <= 1:
            raise ValueError("There is no terminal foreground group")
        os.killpg(group, first)
    else:
        raise ValueError("Invalid terminal request")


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


async def run_terminal(jobs, job_id, argv, *, cwd, timeout_seconds, output):
    master, slave = os.openpty()
    path = server = done = None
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
        client = asyncio.current_task()
        clients.add(client)
        try:
            try:
                async with asyncio.timeout(_REQUEST_WAIT):
                    await _handle_input(master, reader, lock)
            except (OSError, ValueError, TimeoutError, asyncio.IncompleteReadError):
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
        address = _endpoint(jobs, job_id, create=True)
        # Binding first makes ownership of the filesystem entry explicit.
        # A failed bind leaves any pre-existing entry untouched.
        listener = socket.socket(socket.AF_UNIX)
        try:
            listener.bind(str(address))
            path = address
            path.chmod(0o600)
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
        if path is not None:
            path.unlink(missing_ok=True)
        output.flush()


def terminal_job(jobs, job_id):
    job = jobs.inspect(job_id)
    if job.get("terminal") != "pty":
        raise JobError("This job has no interactive terminal")
    return job


def _request(jobs, job_id, data):
    deadline = time.monotonic() + _READY_WAIT
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(_REQUEST_WAIT + 1)
        while True:
            if terminal_job(jobs, job_id)["state"] not in {"queued", "running"}:
                raise JobError("The job's terminal is no longer running")
            try:
                client.connect(str(_endpoint(jobs, job_id)))
            except (FileNotFoundError, ConnectionRefusedError) as exc:
                if time.monotonic() >= deadline:
                    raise JobError("The job's terminal control is unavailable") from exc
                time.sleep(0.05)
            else:
                break
        try:
            client.sendall(data)
            if client.recv(1) == b"K":
                return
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
