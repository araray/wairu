"""Private, bounded spill files for settled shell results."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from uuid import UUID, uuid4

STREAM_LIMIT = 64 * 1024 * 1024
TURN_LIMIT = 128 * 1024 * 1024
RANGE_LIMIT = 16 * 1024
MODEL_RANGE_LIMIT = 4 * 1024
MODEL_SPILL_MINIMUM = 4 * 1024
RETENTION_SECONDS = 24 * 60 * 60
_PREVIEW_BYTES = 256


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _private_directory(path: Path, *, create: bool = False) -> None:
    if create:
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
        else:
            _sync_directory(path.parent)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077 or (
        hasattr(os, "getuid") and info.st_uid != os.getuid()
    ):
        raise OSError("Tool output directory is not private")


def artifact_directory(journal_path: Path, turn_id: str) -> Path:
    return journal_path.parent / "tool-output" / UUID(turn_id).hex


class _SpillStream:
    def __init__(self) -> None:
        self.observed = 0
        self.retained = 0
        self.digest = hashlib.sha256()
        self.file = None
        self.stage: Path | None = None
        self.failure: str | None = None
        self.head = bytearray()
        self.tail = bytearray()

    def append(self, data: bytes, budget: int) -> int:
        self.observed += len(data)
        self.head.extend(data[:max(0, _PREVIEW_BYTES - len(self.head))])
        self.tail[:] = (self.tail + data[-_PREVIEW_BYTES:])[-_PREVIEW_BYTES:]
        kept = data[:max(0, min(budget, STREAM_LIMIT - self.retained))]
        if not kept or self.file is None or self.failure:
            return 0
        try:
            if self.file.write(kept) != len(kept):
                raise OSError("Short tool output write")
        except OSError:
            self.failure = "storage_error"
            return 0
        self.digest.update(kept)
        self.retained += len(kept)
        return len(kept)

    def publish(self, directory: Path, expires: int) -> dict:
        record = {
            "observed_bytes": self.observed,
            "retained_bytes": 0,
            "head": self.head.decode("utf-8", errors="replace"),
            "tail": self.tail.decode("utf-8", errors="replace"),
        }
        if self.failure or not self.retained:
            return {**record, "gap": self.failure or "quota"}
        artifact_id = uuid4().hex
        final = directory / f"{artifact_id}.bin"
        try:
            self.file.flush()
            published = expires - RETENTION_SECONDS
            os.utime(self.stage, (published, published))
            os.fsync(self.file.fileno())
            os.replace(self.stage, final)
            _sync_directory(directory)
        except OSError:
            with suppress(OSError):
                final.unlink()
            return {**record, "gap": "storage_error"}
        record.update(
            artifact_id=artifact_id,
            retained_bytes=self.retained,
            sha256=self.digest.hexdigest(),
            expires_at=expires,
        )
        if self.retained < self.observed:
            record["gap"] = "quota"
        return record

    def close(self) -> None:
        if self.file is not None:
            with suppress(OSError):
                self.file.close()
        if self.stage is not None:
            with suppress(OSError):
                self.stage.unlink()


class ShellOutputSpill:
    """One command's two sinks. The recorded turn lease serializes publishers."""

    def __init__(self, directory: Path, *, minimum: int | None = None) -> None:
        self.directory = directory
        self.minimum = minimum
        self.streams = {1: _SpillStream(), 2: _SpillStream()}
        self.remaining = 0

    def __enter__(self) -> ShellOutputSpill:
        try:
            _private_directory(self.directory.parent, create=True)
            _private_directory(self.directory, create=True)
            used = 0
            now = time.time()
            for path in self.directory.iterdir():
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise OSError("Unexpected tool output directory entry")
                # No publisher for an earlier command can still be active under this lease.
                if path.suffix == ".part" or now >= int(info.st_mtime) + RETENTION_SECONDS:
                    path.unlink()
                else:
                    used += info.st_size
            self.remaining = max(0, TURN_LIMIT - used)
            if self.remaining:
                for stream in self.streams.values():
                    stream.file = tempfile.NamedTemporaryFile(
                        mode="wb", dir=self.directory, suffix=".part", delete=False,
                    )
                    stream.stage = Path(stream.file.name)
        except OSError:
            for stream in self.streams.values():
                stream.failure = "storage_error"
                stream.close()
        return self

    def append(self, descriptor: int, data: bytes) -> None:
        self.remaining -= self.streams[descriptor].append(data, self.remaining)

    def publish(self, truncated: tuple[bool, bool]) -> dict:
        return {
            name: self.streams[descriptor].publish(self.directory, int(time.time()) + RETENTION_SECONDS)
            for descriptor, name in ((1, "stdout"), (2, "stderr"))
            if truncated[descriptor - 1] or (
                self.minimum is not None and self.streams[descriptor].observed >= self.minimum
            )
        }

    def __exit__(self, *_exc) -> None:
        for stream in self.streams.values():
            stream.close()


def read_artifact(directory: Path, record: dict, offset: int, limit: int) -> bytes:
    """Verify and extract a range from one receipt-bound byte stream."""
    size = record["retained_bytes"]
    if not 0 <= offset < size or not 1 <= limit <= RANGE_LIMIT:
        raise ValueError("Tool output byte range is outside the retained stream or read limit")
    if time.time() >= record["expires_at"]:
        raise ValueError("Tool output expired")
    for parent in (directory.parent, directory):
        _private_directory(parent)
    path = directory / f"{UUID(record['artifact_id']).hex}.bin"
    digest = hashlib.sha256()
    selected = bytearray()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size != size:
            raise ValueError("Tool output size, permissions or type differs from its receipt")
        cursor = 0
        end = min(size, offset + limit)
        while cursor < size:
            block = stream.read(min(65536, size - cursor))
            if not block:
                break
            digest.update(block)
            if cursor < end and cursor + len(block) > offset:
                selected.extend(block[max(0, offset - cursor):end - cursor])
            cursor += len(block)
        if cursor != size or stream.read(1) or digest.hexdigest() != record["sha256"]:
            raise ValueError("Tool output bytes differ from their receipt")
    return bytes(selected)
