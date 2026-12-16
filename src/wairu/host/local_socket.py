"""Shared owner-private Unix socket for the companion protocol."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import stat
import struct
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from uuid import uuid4

from wairu.host.protocol import MAX_FRAME, HostConnection, invalid_length_reply

_PEER = struct.Struct("iII")
_LOCK_MARKER = b"wairu-host-v1\n"
_MAX_CONNECTIONS = 32
_READ_TIMEOUT = 120
_WRITE_TIMEOUT = 10
_MAX_PATH_BYTES = 107  # Linux sockaddr_un.sun_path includes the terminating NUL.
_FD_DIRECTORY = Path("/proc/self/fd")


def require_peer_credentials() -> None:
    if not hasattr(socket, "SO_PEERCRED") or not hasattr(os, "geteuid"):
        raise ValueError("Local sockets require Linux peer credentials. Use stdio on this platform.")


def is_owner(peer) -> bool:
    if peer is None:
        return False
    try:
        raw = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _PEER.size)
        _, uid, _ = _PEER.unpack(raw)
    except (OSError, struct.error):
        return False
    return uid == os.geteuid()


def _private(info) -> bool:
    return info.st_uid == os.geteuid() and not info.st_mode & 0o077


def _require_private_directory(info) -> None:
    if not stat.S_ISDIR(info.st_mode) or not _private(info):
        raise ValueError("The socket directory must be owned by this user and private")


@contextmanager
def local_socket_path(path: Path, *, listener: bool = False) -> Iterator[Path]:
    """Shorten a long Linux address through its open parent directory."""
    encoded = os.fsencode(path)
    if not path.name or path.name == ".." or b"\0" in encoded:
        raise ValueError("Choose a valid Unix socket filename.")
    if len(encoded) <= _MAX_PATH_BYTES:
        if listener:
            _require_private_directory(path.parent.lstat())
        yield path
        return

    if not hasattr(os, "O_PATH"):
        raise ValueError("This platform requires a shorter Unix socket path.")
    flags = os.O_PATH | os.O_DIRECTORY
    try:
        fd = os.open(path.parent, flags | (os.O_NOFOLLOW if listener else 0))
    except NotADirectoryError as exc:
        if listener:
            raise ValueError("The socket directory must be owned by this user and private") from exc
        raise
    try:
        parent = os.fstat(fd)
        if listener:
            _require_private_directory(parent)
        anchor = _FD_DIRECTORY / str(fd)
        try:
            reachable = os.path.samestat(parent, anchor.stat())
        except OSError:
            reachable = False
        if not reachable:
            raise ValueError("This Unix socket path requires /proc/self/fd. Choose a shorter socket path.")
        address = anchor / path.name
        if len(os.fsencode(address)) > _MAX_PATH_BYTES:
            raise ValueError("The Unix socket filename is too long. Choose a shorter filename.")
        yield address
    finally:
        os.close(fd)


@contextmanager
def _lock_socket(path: Path):
    import fcntl

    lock = path.with_name(path.name + ".lock")
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(lock, flags | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        fd = os.open(lock, flags)
        created = False
    else:
        created = True

    with os.fdopen(fd, "r+b") as receipt:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not _private(info) or info.st_nlink != 1:
            raise ValueError("The socket ownership record must be a private regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("A host already owns this socket") from exc
        saved = receipt.read(128)
        if not created and not saved.startswith(_LOCK_MARKER):
            raise ValueError("The socket ownership record belongs to another program")
        if created:
            receipt.write(_LOCK_MARKER)
            receipt.flush()
        yield receipt, saved.removeprefix(_LOCK_MARKER)


def _identity(info) -> bytes:
    return f"{info.st_dev}:{info.st_ino}\n".encode("ascii")


def _retire_socket(path: Path, previous: bytes) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(info.st_mode) or not _private(info) or _identity(info) != previous:
        raise ValueError("The socket path is already occupied by an unrecognized file")
    with socket.socket(socket.AF_UNIX) as probe:
        probe.settimeout(0.25)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            if _identity(path.lstat()) != previous:
                raise ValueError("The socket path changed during recovery") from None
            path.unlink()
        else:
            raise ValueError("A server is already accepting connections on this socket")


@contextmanager
def _listener(path: Path):
    with (
        local_socket_path(path.absolute(), listener=True) as endpoint,
        _lock_socket(endpoint) as (receipt, previous),
        socket.socket(socket.AF_UNIX) as sock,
    ):
        _retire_socket(endpoint, previous)
        sock.bind(str(endpoint))
        identity = _identity(endpoint.lstat())
        try:
            endpoint.chmod(0o600)
            receipt.seek(0)
            receipt.write(_LOCK_MARKER + identity)
            receipt.truncate()
            receipt.flush()
            os.fsync(receipt.fileno())
            sock.listen(_MAX_CONNECTIONS)
            sock.setblocking(False)
            yield sock
        finally:
            with suppress(FileNotFoundError):
                if _identity(endpoint.lstat()) == identity:
                    endpoint.unlink()


async def _serve_client(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    connection: HostConnection,
    stopped: asyncio.Event,
    awaiting_frames: set[asyncio.StreamWriter],
) -> None:
    while not stopped.is_set():
        awaiting_frames.add(writer)
        try:
            async with asyncio.timeout(_READ_TIMEOUT):
                frame = await reader.readuntil(b"\n")
        except asyncio.IncompleteReadError as exc:
            if not exc.partial:
                return
            frame = b""
        except asyncio.LimitOverrunError:
            frame = b""
        finally:
            awaiting_frames.discard(writer)
        if stopped.is_set():
            return
        invalid = not frame or len(frame) > MAX_FRAME
        reply = invalid_length_reply() if invalid else await asyncio.to_thread(connection.reply, frame)
        writer.write(reply)
        async with asyncio.timeout(_WRITE_TIMEOUT):
            await writer.drain()
        if invalid:
            # Deliver the error before closing a socket with unread input.
            writer.write_eof()
            with suppress(OSError):
                async with asyncio.timeout(0.25):
                    remaining = 4 * MAX_FRAME
                    while remaining and (chunk := await reader.read(min(remaining, 65_536))):
                        remaining -= len(chunk)
            return


async def serve_local(path: Path, service) -> None:
    """Serve independent connections with one instance identity and workspace."""
    require_peer_credentials()
    instance = uuid4().hex
    stopped = asyncio.Event()
    connections: set[asyncio.Task] = set()
    awaiting_frames: set[asyncio.StreamWriter] = set()

    async def accept(reader, writer):
        if stopped.is_set() or len(connections) >= _MAX_CONNECTIONS or not is_owner(writer.get_extra_info("socket")):
            writer.close()
            return
        task = asyncio.current_task()
        connections.add(task)
        try:
            await _serve_client(reader, writer, HostConnection(service, instance), stopped, awaiting_frames)
        except (OSError, TimeoutError):
            pass
        finally:
            writer.close()
            with suppress(OSError, TimeoutError):
                async with asyncio.timeout(_WRITE_TIMEOUT):
                    await writer.wait_closed()
            connections.remove(task)

    loop = asyncio.get_running_loop()
    with _listener(path) as sock:
        server = await asyncio.start_unix_server(accept, sock=sock, limit=MAX_FRAME - 1)
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(signum, stopped.set)
        try:
            await stopped.wait()
        finally:
            stopped.set()
            server.close()
            for signum in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(signum)
            active = tuple(connections)
            # Unblock idle reads. A dispatched request still gets its reply.
            for writer in tuple(awaiting_frames):
                writer.close()
            await asyncio.gather(*active, return_exceptions=True)
            await server.wait_closed()
