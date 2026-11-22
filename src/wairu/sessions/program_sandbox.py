"""A Linux process boundary for workflow programs and their bounded JSON broker."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import re
import stat
from pathlib import Path

from wairu.sessions.journal import contract_digest

MAX_PROGRAM_BYTES = 16 * 1024
MAX_FRAME_BYTES = 128 * 1024
_BWRAP = Path("/usr/bin/bwrap")
_PYTHON = Path("/usr/bin/python3")
_ABI = {
    "x86_64": ("x86_64-linux-gnu", "/lib64/ld-linux-x86-64.so.2"),
    "aarch64": ("aarch64-linux-gnu", "/lib/ld-linux-aarch64.so.1"),
}

# This code executes inside the namespace before receiving any program text.
_BOOTSTRAP = """\
import errno
import json
import os
import resource
import socket
import sys
import textwrap
from types import SimpleNamespace

for kind, cap in (
    (resource.RLIMIT_AS, 128 * 1024 * 1024),
    (resource.RLIMIT_CPU, 3),
    (resource.RLIMIT_FSIZE, 1024 * 1024),
    (resource.RLIMIT_NOFILE, 32),
    (resource.RLIMIT_CORE, 0),
    (resource.RLIMIT_NPROC, 0),
):
    resource.setrlimit(kind, (cap, cap))

protocol = sys.stdout

def send(frame):
    print(json.dumps(frame, allow_nan=False, ensure_ascii=True, separators=(",", ":")),
          file=protocol, flush=True)

def receive():
    return json.loads(sys.stdin.readline())

request = receive()
if request == {"probe": True}:
    if (
        os.getuid() == 0 or os.getcwd() != "/tmp"
        or any(os.path.exists(path) for path in ("/etc", "/proc", "/sys", "/dev", "/home", "/run"))
        or dict(os.environ) != {"LC_ALL": "C", "PWD": "/tmp"}
        or {name for _, name in socket.if_nameindex()} != {"lo"}
    ):
        sys.exit(70)
    try:
        child = os.fork()
    except OSError as error:
        if error.errno != errno.EAGAIN:
            sys.exit(70)
    else:
        if child == 0:
            os._exit(70)
        sys.exit(70)
    send({"ready": True})
    sys.exit(0)

def binding(tool):
    def call(**arguments):
        send({"call": tool, "arguments": arguments})
        return receive()["value"]
    return call

namespace = {}
tools = SimpleNamespace(**{tool.split(".")[-1]: binding(tool) for tool in request["tools"]})
sys.stdout = sys.stderr
try:
    # Use a function body so callers can return an ordinary JSON value.
    source = "def program(inputs, tools):\\n" + textwrap.indent(request["source"], "    ")
    exec(compile(source, "<workflow program>", "exec"), namespace)
    send({"result": namespace["program"](request["inputs"], tools)})
except Exception as error:
    send({"error": type(error).__name__})
"""


class ProgramFailure(ValueError):
    """A program stopped before producing a valid final value."""


def _trusted(path: Path) -> Path:
    path = path.resolve(strict=True)
    for entry in (path, *path.parents):
        info = entry.stat()
        if info.st_uid != 0 or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise ProgramFailure("The local program runtime needs root-owned system files")
    return path


def _runtime() -> tuple[list[str], dict]:
    if platform.system() != "Linux" or os.geteuid() == 0 or platform.machine() not in _ABI:
        raise ProgramFailure("Local program isolation is unavailable on this platform")
    multiarch, loader = _ABI[platform.machine()]
    try:
        bwrap, python = _trusted(_BWRAP), _trusted(_PYTHON)
        if not re.fullmatch(r"python3\.\d+", python.name):
            raise ProgramFailure("The local program profile requires the distribution CPython binary")
        stdlib = _trusted(Path("/usr/lib") / python.name)
        libs = _trusted(Path("/usr/lib") / multiarch)
        dynamic_loader = _trusted(Path(loader))
        if not stdlib.is_dir() or not libs.is_dir():
            raise ProgramFailure("The local program runtime directories are unavailable")
        mounts = [
            (python, "/usr/bin/python3"), (stdlib, str(stdlib)), (libs, str(libs)),
        ]
        # On merged-/usr systems /lib is a symlink to /usr/lib. On ARM the
        # loader expects an extra symlink at /usr/lib rather than /lib64.
        loader_target = loader.replace("/lib/", "/usr/lib/")
        mounts.append((dynamic_loader, loader_target))
        command = [
            str(bwrap), "--unshare-all", "--unshare-user", "--disable-userns", "--assert-userns-disabled",
            "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv", "--setenv", "LC_ALL", "C",
            "--symlink", "usr/lib", "/lib",
        ]
        for source, target in mounts:
            command.extend(("--ro-bind", str(source), target))
        command.extend((
            "--size", str(32 * 1024 * 1024), "--tmpfs", "/tmp", "--chdir", "/tmp", "--remount-ro", "/",
            "--", "/usr/bin/python3", "-IS", "-Xutf8", "-c", _BOOTSTRAP,
        ))
        pin = {
            "profile": "linux-bwrap-cpython-v1",
            "policy_sha256": contract_digest(command),
            "launcher_sha256": hashlib.sha256(bwrap.read_bytes()).hexdigest(),
            "interpreter_sha256": hashlib.sha256(python.read_bytes()).hexdigest(),
            "loader_sha256": hashlib.sha256(dynamic_loader.read_bytes()).hexdigest(),
        }
    except OSError as exc:
        raise ProgramFailure("The local Bubblewrap and distribution Python profile is unavailable") from exc
    return command, pin


def _object(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ProgramFailure("A program frame has duplicate fields")
        fields[key] = value
    return fields


def _nonfinite(_value):
    raise ProgramFailure("A program frame contains a nonfinite number")


def frame_bytes(value) -> bytes:
    try:
        encoded = json.dumps(
            value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"),
        ).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise ProgramFailure("Program data must be bounded JSON") from exc
    if len(encoded) > MAX_FRAME_BYTES:
        raise ProgramFailure("Program frame exceeds 128 KiB")
    return encoded


class _Worker:
    def __init__(self, process, seconds):
        self.process = process
        self.seconds = seconds

    async def exchange(self, data=None):
        loop = asyncio.get_running_loop()
        start = loop.time()
        if self.seconds <= 0:
            raise ProgramFailure("Program exceeded its elapsed execution limit")
        try:
            async with asyncio.timeout(self.seconds):
                if data is not None:
                    self.process.stdin.write(frame_bytes(data) + b"\n")
                    await self.process.stdin.drain()
                line = await self.process.stdout.readline()
            if not line or not line.endswith(b"\n") or len(line) > MAX_FRAME_BYTES + 1:
                raise ProgramFailure("Program exited or exceeded the frame limit")
            result = json.loads(line, object_pairs_hook=_object, parse_constant=_nonfinite)
            if not isinstance(result, dict):
                raise ProgramFailure("Expected a program frame object")
            return result
        except TimeoutError as exc:
            raise ProgramFailure("Program exceeded its elapsed execution limit") from exc
        except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ProgramFailure("Program worker did not return a complete JSON frame") from exc
        except ValueError as exc:
            if isinstance(exc, ProgramFailure):
                raise
            raise ProgramFailure("Program frame is invalid or exceeds 128 KiB") from exc
        finally:
            self.seconds -= loop.time() - start

    async def close(self):
        self.process.stdin.close()
        if self.process.returncode is None:
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
        # Drain buffered bytes after the kill so a paused reader cannot keep
        # the subprocess transport open.
        while await self.process.stdout.read(MAX_FRAME_BYTES):
            pass
        await self.process.wait()


async def _spawn(command, seconds):
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, cwd="/", env={}, close_fds=True, limit=MAX_FRAME_BYTES,
        )
    except OSError as exc:
        raise ProgramFailure("Could not start the isolated program worker") from exc
    return _Worker(process, seconds)


async def program_runtime() -> dict:
    command, pin = await asyncio.to_thread(_runtime)
    worker = await _spawn(command, 5)
    try:
        if await worker.exchange({"probe": True}) != {"ready": True}:
            raise ProgramFailure("Program worker failed its isolation probe")
    except ProgramFailure as exc:
        raise ProgramFailure("Bubblewrap could not establish the local program isolation profile") from exc
    finally:
        await worker.close()
    return pin


async def run_program(pin, request, call):
    command, current = await asyncio.to_thread(_runtime)
    if current != pin:
        raise ProgramFailure("The enrolled program runtime changed")
    worker = await _spawn(command, request["timeout_seconds"])
    payload = {key: request[key] for key in ("source", "inputs", "tools")}
    try:
        while True:
            response = await worker.exchange(payload)
            if set(response) == {"result"}:
                return response["result"]
            if set(response) == {"error"} and type(response["error"]) is str:
                name = response["error"][:80]
                raise ProgramFailure(f"Program raised {name}" if name.isidentifier() else "Program execution failed")
            if set(response) != {"call", "arguments"} or type(response["arguments"]) is not dict:
                raise ProgramFailure("Invalid program binding call")
            payload = {"value": await call(response["call"], response["arguments"])}
    finally:
        await worker.close()
