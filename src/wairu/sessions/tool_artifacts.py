"""Private, bounded byte storage for tool and workflow results."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import sqlite3
import stat
import tempfile
import time
from contextlib import ExitStack, asynccontextmanager, contextmanager, suppress
from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4

from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal, drain_write
from wairu.sessions.local_process import ShellPipeCapture

logger = logging.getLogger(__name__)

STREAM_LIMIT = 64 * 1024 * 1024
TURN_LIMIT = 128 * 1024 * 1024
WORKSPACE_LIMIT = 512 * 1024 * 1024
RANGE_LIMIT = 16 * 1024
TRANSFER_CHUNK = 128 * 1024
MODEL_RANGE_LIMIT = 4 * 1024
MODEL_SPILL_MINIMUM = 4 * 1024
RETENTION_SECONDS = 24 * 60 * 60
_PREVIEW_BYTES = 256
_TURN_DIRECTORY = re.compile(r"[a-f0-9]{32}")
PRODUCED_KINDS = ("decision", "media", "research")
OUTPUT_CATEGORIES = ("coding", "workflow", *PRODUCED_KINDS)
_OUTPUT_CATEGORY_PARAMETERS = ", ".join("?" for _ in OUTPUT_CATEGORIES)


def _retained_stream_ids(directory: Path | int) -> list[str]:
    return [name for name in os.listdir(directory) if _TURN_DIRECTORY.fullmatch(name)]


def _retained_stream_scopes(
    db: sqlite3.Connection, stream_ids: list[str], *, workspace: str | None = None, has_allocations: bool = True,
) -> list[sqlite3.Row]:
    if not stream_ids:
        return []
    if has_allocations:
        allocation_fields = "a.base_bytes, a.reserved_bytes"
        allocation_join = "LEFT JOIN tool_output_allocations AS a ON a.turn=s.id"
    else:
        allocation_fields = "NULL AS base_bytes, NULL AS reserved_bytes"
        allocation_join = ""
    workspace_filter = "AND s.workspace=?" if workspace is not None else ""
    parameters = (json.dumps(stream_ids), *OUTPUT_CATEGORIES)
    if workspace is not None:
        parameters += (workspace,)
    # Drive indexed lookups from the retained directories, preserving their scan order.
    return db.execute(
        f"""SELECT s.id, s.workspace, s.category, {allocation_fields}
            FROM json_each(?) AS directory CROSS JOIN streams AS s ON s.id=directory.value
            {allocation_join}
            WHERE s.category IN ({_OUTPUT_CATEGORY_PARAMETERS}) {workspace_filter}
            ORDER BY directory.key""",
        parameters,
    ).fetchall()


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _private_directory(path: Path, *, create: bool = False) -> None:
    if os.name == "nt":
        from wairu.sessions.windows_output import private_directory

        with private_directory(path, create=create):
            return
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


def _stage_output(directory: Path):
    if os.name == "nt":
        from wairu.sessions.windows_output import stage_output

        return stage_output(directory)
    stream = tempfile.NamedTemporaryFile(mode="wb", dir=directory, suffix=".part", delete=False)
    return stream, Path(stream.name)


def _stamp_output(stream, stage: Path | None, expires: int) -> None:
    published = expires - RETENTION_SECONDS
    if os.name == "nt":
        from wairu.sessions.windows_output import stamp_output

        stamp_output(stream.fileno(), published)
    else:
        os.utime(stage if stage is not None else stream.fileno(), (published, published))
    os.fsync(stream.fileno())


def artifact_directory(journal_path: Path, turn_id: str) -> Path:
    return journal_path.parent / "tool-output" / UUID(turn_id).hex


def image_output_type(payload: bytes) -> str | None:
    """Recognize supported image signatures independently of filenames."""
    if payload.startswith(b"RIFF") and payload[8:12] == b"WEBP":
        return "image/webp"
    for header, mime in (
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
    ):
        if payload.startswith(header):
            return mime
    return None


def speech_output_type(data: bytes, codec: str | None) -> str:
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "audio/wav"
    if data.startswith(b"OggS"):
        return "audio/ogg"
    if data.startswith(b"fLaC"):
        return "audio/flac"
    mp3_frame = len(data) >= 2 and data[0] == 0xFF and data[1] & 0xE6 == 0xE2
    if codec == "mp3" and (data.startswith(b"ID3") or mp3_frame):
        return "audio/mpeg"
    return "application/octet-stream"


def _output_files(directory: Path) -> list[tuple[Path, os.stat_result]]:
    _private_directory(directory)
    files = []
    for path in directory.iterdir():
        try:
            info = path.lstat()
        except FileNotFoundError:
            # A live publisher can have just renamed its staging file.
            continue
        if (
            not stat.S_ISREG(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            or path.suffix not in {".bin", ".part"}
        ):
            raise OSError("Unexpected tool output directory entry")
        files.append((path, info))
    return files


def output_expiry(name: str, info: os.stat_result) -> int:
    return 0 if name.endswith(".part") else int(info.st_mtime) + RETENTION_SECONDS


def _reclaimable(path: Path, info: os.stat_result, now: float) -> bool:
    return now >= output_expiry(path.name, info)


def ensure_output_reaper(root: Path) -> None:
    if os.name != "posix":
        return
    from wairu.sessions.retention_reaper import ensure_reaper

    try:
        ensure_reaper(root, "output")
    except (OSError, ValueError):
        logger.debug("Could not start the retained output reaper", exc_info=True)


class WorkspaceOutputQuota:
    """Reserve capture space under the journal writer lock and reclaim idle streams."""

    def __init__(self, journal: SessionJournal, workspace: str) -> None:
        self.journal = journal
        self.workspace = workspace
        self.root = journal.path.parent / "tool-output"

    @staticmethod
    def _prepare(db: sqlite3.Connection) -> None:
        db.execute("""CREATE TABLE IF NOT EXISTS tool_output_allocations (
            turn TEXT PRIMARY KEY REFERENCES streams(id), base_bytes INTEGER NOT NULL, reserved_bytes INTEGER NOT NULL
        )""")

    def reserve(self, directory: Path) -> int:
        _private_directory(self.root, create=True)
        _private_directory(directory, create=True)
        ensure_output_reaper(self.root)
        with self.journal.write_receipts() as db:
            used, current, _, _ = self._inventory(db, owner=directory)
            granted = max(0, min(TURN_LIMIT - current, WORKSPACE_LIMIT - used))
            if granted:
                db.execute("INSERT INTO tool_output_allocations VALUES (?, ?, ?)", (directory.name, current, granted))
        return granted

    def release(self, directory: Path) -> None:
        with self.journal.write_receipts() as db:
            db.execute("DELETE FROM tool_output_allocations WHERE turn=?", (directory.name,))

    def reclaim(self) -> dict[str, int]:
        used = removed_files = removed_bytes = 0
        if self.root.exists():
            _private_directory(self.root)
            with self.journal.transaction(write=True) as db:
                used, _, removed_files, removed_bytes = self._inventory(db)
        return {
            "workspace_limit_bytes": WORKSPACE_LIMIT, "used_or_reserved_bytes": used,
            "removed_files": removed_files, "removed_bytes": removed_bytes,
        }

    def _inventory(self, db: sqlite3.Connection, *, owner: Path | None = None) -> tuple[int, int, int, int]:
        self._prepare(db)
        now = time.time()
        used = current = removed_files = removed_bytes = 0
        scopes = _retained_stream_scopes(db, _retained_stream_ids(self.root), workspace=self.workspace)
        for scoped in scopes:
            directory = self.root / scoped["id"]
            reservation = scoped["reserved_bytes"]
            files = _output_files(directory)
            total = sum(info.st_size for _, info in files)
            if directory == owner:
                total, removed, reclaimed = self._reclaim_turn(db, directory, now, keep_directory=True)
                current = total
            elif reservation or any(_reclaimable(path, info, now) for path, info in files) or not files:
                lease = JournalWriter(self.journal, self.workspace, "", scoped["category"], directory.name)
                try:
                    with lease.claim(shared=True):
                        total, removed, reclaimed = self._reclaim_turn(db, directory, now)
                except CoordinatorBusy:
                    removed = reclaimed = 0
                    if reservation:
                        total = scoped["base_bytes"] + reservation
            else:
                removed = reclaimed = 0
            used += total
            removed_files += removed
            removed_bytes += reclaimed
        return used, current, removed_files, removed_bytes

    @staticmethod
    def _reclaim_turn(
        db: sqlite3.Connection, directory: Path, now: float, *, keep_directory: bool = False,
    ) -> tuple[int, int, int]:
        removed = reclaimed = remaining = remaining_bytes = 0
        for path, info in _output_files(directory):
            if _reclaimable(path, info, now):
                path.unlink()
                removed += 1
                reclaimed += info.st_size
            else:
                remaining += 1
                remaining_bytes += info.st_size
        if not keep_directory and not remaining:
            directory.rmdir()
        db.execute("DELETE FROM tool_output_allocations WHERE turn=?", (directory.name,))
        return remaining_bytes, removed, reclaimed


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
            # A failed write may still have consumed part of the reservation.
            return len(kept)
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
        moved = False
        try:
            self.file.flush()
            _stamp_output(self.file, self.stage, expires)
            self.file.close()
            os.replace(self.stage, final)
            moved = True
            _sync_directory(directory)
        except OSError:
            if moved:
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
            self.file = None
        if self.stage is not None:
            with suppress(OSError):
                self.stage.unlink()


class ShellOutputSpill:
    """One command's two sinks. The recorded turn lease serializes publishers."""

    def __init__(
        self, directory: Path, *, minimum: int | None = None, quota: WorkspaceOutputQuota | None = None,
    ) -> None:
        self.directory = directory
        self.minimum = minimum
        self.quota = quota
        self.reserved = False
        self.streams = {1: _SpillStream(), 2: _SpillStream()}
        self.remaining = 0
        self.observe = None
        self._pending: list[tuple[int, bytes]] | None = None
        self._pending_bytes = {1: 0, 2: 0}

    def __enter__(self) -> ShellOutputSpill:
        try:
            if self.quota:
                self.remaining = self.quota.reserve(self.directory)
                self.reserved = bool(self.remaining)
            else:
                _private_directory(self.directory.parent, create=True)
                _private_directory(self.directory, create=True)
                used = 0
                now = time.time()
                for path, info in _output_files(self.directory):
                    if _reclaimable(path, info, now):
                        path.unlink()
                    else:
                        used += info.st_size
                self.remaining = max(0, TURN_LIMIT - used)
            if self.remaining:
                for stream in self.streams.values():
                    stream.file, stream.stage = _stage_output(self.directory)
        except (OSError, sqlite3.Error):
            for stream in self.streams.values():
                stream.failure = "storage_error"
                stream.close()
        return self

    def append(self, descriptor: int, data: bytes) -> None:
        if self.observe is not None:
            self.observe(descriptor, data)
        self._append(descriptor, data)

    def split_capture(self) -> ShellPipeCapture | None:
        if self._pending is not None or self.remaining:
            return ShellPipeCapture(self.observe, self._append)
        return None

    def _start_staging(self) -> None:
        pending, self._pending = self._pending, None
        self.__enter__()
        for descriptor, data in pending or ():
            self._store(descriptor, data)

    def _append(self, descriptor: int, data: bytes) -> None:
        if self._pending is not None:
            if sum(self._pending_bytes.values()) + len(data) <= MODEL_SPILL_MINIMUM:
                self._pending.append((descriptor, data))
                self._pending_bytes[descriptor] += len(data)
                return
            self._start_staging()
        self._store(descriptor, data)

    def _store(self, descriptor: int, data: bytes) -> None:
        self.remaining -= self.streams[descriptor].append(data, self.remaining)

    async def publish(self, truncated: tuple[bool, bool]) -> dict:
        """Flush and sync the staged files outside the host's event loop."""
        if self._pending is not None and not self._publication_streams(truncated):
            return {}
        return await asyncio.to_thread(self._publish, truncated)

    def _publication_streams(self, truncated: tuple[bool, bool]) -> list[tuple[int, str]]:
        observed = self._pending_bytes if self._pending is not None else {
            descriptor: stream.observed for descriptor, stream in self.streams.items()
        }
        return [
            (descriptor, name)
            for descriptor, name in ((1, "stdout"), (2, "stderr"))
            if truncated[descriptor - 1] or (
                self.minimum is not None and observed[descriptor] >= self.minimum
            )
        ]

    def _publish(self, truncated: tuple[bool, bool]) -> dict:
        streams = self._publication_streams(truncated)
        if streams and self._pending is not None:
            self._start_staging()
        return {
            name: self.streams[descriptor].publish(self.directory, int(time.time()) + RETENTION_SECONDS)
            for descriptor, name in streams
        }

    def __exit__(self, *_exc) -> None:
        for stream in self.streams.values():
            stream.close()
        if self.quota and self.reserved:
            # If the database is temporarily unavailable the next scan can reclaim the allocation.
            with suppress(OSError, sqlite3.Error):
                self.quota.release(self.directory)

    @asynccontextmanager
    async def open(self):
        """Buffer short output before reserving disk space for a staged capture."""
        self._pending = []
        self._pending_bytes = {1: 0, 2: 0}
        try:
            yield self
        finally:
            if self._pending is None:
                _, cancelled = await drain_write(asyncio.to_thread(self.__exit__))
                if cancelled is not None:
                    raise cancelled
            else:
                self._pending = None


class ArtifactExpired(ValueError):
    """The original retention interval has ended."""


def shell_snapshot_record(artifact_id: str, data: bytes | bytearray, observed: int, source_offset: int, expires: int):
    return {
        "artifact_id": artifact_id, "observed_bytes": observed, "retained_bytes": len(data),
        "head": data[:_PREVIEW_BYTES].decode("utf-8", errors="replace"),
        "tail": data[-_PREVIEW_BYTES:].decode("utf-8", errors="replace"),
        "sha256": hashlib.sha256(data).hexdigest(), "expires_at": expires,
        **({"source_offset": source_offset, "gap": "supervisor_retention"} if source_offset else {}),
    }


def publish_snapshot(
    directory: Path, record: dict, payload: bytes | bytearray, quota: WorkspaceOutputQuota,
) -> None:
    """Publish one exact, caller-identified snapshot under the owning stream lease."""
    if (
        len(payload) != record["retained_bytes"]
        or hashlib.sha256(payload).hexdigest() != record["sha256"]
    ):
        raise ValueError("Snapshot bytes differ from their approved revision")
    final = directory / f"{UUID(record['artifact_id']).hex}.bin"
    expires = record["expires_at"]
    if time.time() >= expires:
        raise ArtifactExpired("Tool output expired")
    granted = quota.reserve(directory)
    try:
        if not granted or len(payload) > granted:
            raise ValueError("The artifact exceeds the available output quota")
        sink, stage = _stage_output(directory)
        try:
            with sink:
                if sink.write(payload) != len(payload):
                    raise OSError("Short artifact write")
                sink.flush()
                _stamp_output(sink, stage, expires)
            # A deterministic ID may already have a snapshot after process loss.
            if os.name == "nt":
                stage.rename(final)
            else:
                os.link(stage, final)
            _sync_directory(directory)
        finally:
            stage.unlink(missing_ok=True)
    finally:
        if granted:
            with suppress(OSError, sqlite3.Error):
                quota.release(directory)


@contextmanager
def _open_retained_artifact(directory: Path, record: dict, *, writable=False):
    size = record["retained_bytes"]
    if time.time() >= record["expires_at"]:
        raise ArtifactExpired("Tool output expired")
    path = directory / f"{UUID(record['artifact_id']).hex}.bin"
    if os.name == "nt":
        from wairu.sessions.windows_output import open_output

        with open_output(directory, path, writable=writable) as stream:
            if os.fstat(stream.fileno()).st_size != size:
                raise ValueError("Tool output size differs from its receipt")
            yield stream
        return
    for parent in (directory.parent, directory):
        _private_directory(parent)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_size != size:
            raise ValueError("Tool output size, permissions or type differs from its receipt")
        yield stream


def _verify_artifact(directory: Path, record: dict, consume, *, block_size: int = 65_536, fallback=None) -> None:
    digest = hashlib.sha256()
    size = record["retained_bytes"]
    with ExitStack() as access:
        try:
            stream = access.enter_context(_open_retained_artifact(directory, record))
        except FileNotFoundError:
            if fallback is None:
                raise
            stream = access.enter_context(BytesIO(fallback()))
        for cursor in range(0, size, block_size):
            length = min(block_size, size - cursor)
            block = stream.read(length)
            if len(block) != length:
                raise ValueError("Tool output length differs from its receipt")
            digest.update(block)
            consume(cursor, block)
        if stream.read(1) or digest.hexdigest() != record["sha256"]:
            raise ValueError("Tool output bytes differ from their receipt")


def read_artifact(directory: Path, record: dict, offset: int, limit: int, *, fallback=None) -> bytes:
    """Verify and extract a range from one receipt-bound byte stream."""
    size = record["retained_bytes"]
    if time.time() >= record["expires_at"]:
        raise ArtifactExpired("Tool output expired")
    if not (0 <= offset < size or offset == size == 0) or not 1 <= limit <= RANGE_LIMIT:
        raise ValueError("Tool output byte range is outside the retained stream or read limit")
    selected = bytearray()
    end = min(size, offset + limit)

    def select(cursor, block):
        if cursor < end and cursor + len(block) > offset:
            selected.extend(block[max(0, offset - cursor):end - cursor])

    _verify_artifact(directory, record, select, fallback=fallback)
    return bytes(selected)


def fingerprint_artifact_tail(directory: Path, record: dict, limit: int, rewrite):
    """Hash a verified artifact with a bounded normalization of its tail."""
    prefix_size = max(0, record["retained_bytes"] - limit)
    digest = hashlib.sha256()
    tail = bytearray()

    def collect(offset, block):
        split = max(0, prefix_size - offset)
        digest.update(block[:split])
        tail.extend(block[split:])

    _verify_artifact(directory, record, collect)
    if (normalized := rewrite(bytes(tail))) is None:
        return None
    digest.update(normalized)
    return {"sha256": digest.hexdigest(), "bytes": prefix_size + len(normalized)}


def artifact_search_needle(literal: str, limit: int) -> bytes:
    if not isinstance(literal, str) or not 1 <= len(literal) <= 256:
        raise ValueError("Find expects 1 to 256 UTF-8 bytes that fit in the page")
    try:
        needle = literal.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("Find expects valid UTF-8 text") from None
    if len(needle) > min(256, limit):
        raise ValueError("Find expects 1 to 256 UTF-8 bytes that fit in the page")
    return needle


def find_artifact(
    directory: Path, record: dict, offset: int, limit: int, literal: str, *, fallback=None,
) -> tuple[tuple[int, int] | None, int, bytes]:
    """Find the first exact UTF-8 match and verify the complete retained stream."""
    size = record["retained_bytes"]
    if type(offset) is not int or type(limit) is not int or not 0 <= offset <= size or not 1 <= limit <= RANGE_LIMIT:
        raise ValueError("Tool output search is outside the retained stream or read limit")
    needle = artifact_search_needle(literal, limit)

    before = min(256, limit - len(needle), limit // 4)
    overlap = before + len(needle) - 1
    carry, selected = b"", bytearray()
    match, start, end = None, offset, offset

    def select(cursor, block):
        nonlocal carry, match, start, end
        if match is None:
            cursor -= len(carry)
            block = carry + block
            hit = block.find(needle, max(0, offset - cursor))
            if hit < 0:
                carry = block[-overlap:] if overlap else b""
                return
            match = cursor + hit
            start = max(offset, match - before)
            end = min(size, start + limit)
        if cursor < end and cursor + len(block) > start:
            selected.extend(block[max(0, start - cursor):end - cursor])

    _verify_artifact(directory, record, select, fallback=fallback)
    bounds = (match, match + len(needle)) if match is not None else None
    return bounds, start, bytes(selected)


def output_match_fields(match: tuple[int, int] | None, size: int) -> dict[str, int | None]:
    start, end = match if match is not None else (None, None)
    return {"match_start": start, "match_end": end, "next_match_offset": end if end is not None and end < size else None}


def verify_artifact_chunks(directory: Path, record: dict) -> tuple[bytes, ...]:
    """Return chunk digests calculated during verification of the original receipt."""
    if not 0 <= record["retained_bytes"] <= TURN_LIMIT:
        raise ValueError("Tool output exceeds the transfer byte limit")
    digests = []

    def remember(_offset, chunk):
        digests.append(hashlib.sha256(chunk).digest())

    _verify_artifact(directory, record, remember, block_size=TRANSFER_CHUNK)
    return tuple(digests)


def read_artifact_chunk(directory: Path, record: dict, offset: int, expected: bytes) -> bytes:
    """Serve one chunk from an already verified transfer, even across file replacements."""
    length = min(TRANSFER_CHUNK, record["retained_bytes"] - offset)
    with _open_retained_artifact(directory, record) as stream:
        stream.seek(offset)
        data = stream.read(length)
    if len(data) != length or hashlib.sha256(data).digest() != expected:
        raise ValueError("Tool output changed during transfer")
    return data


def recover_snapshot(directory: Path, record: dict, *, renew_expiry: bool = False) -> bool:
    """Adopt an intact snapshot whose publication acknowledgement was lost."""
    if time.time() >= record["expires_at"]:
        raise ArtifactExpired("Tool output expired")
    try:
        # A missing snapshot needs a new publication. The publisher can
        # provision an empty legacy Windows store before opening any bytes.
        (directory / f"{UUID(record['artifact_id']).hex}.bin").lstat()
        read_artifact(directory, record, 0, 1)
    except FileNotFoundError:
        return False
    if renew_expiry:
        with _open_retained_artifact(directory, record, writable=True) as stream:
            _stamp_output(stream, None, record["expires_at"])
    _sync_directory(directory)
    return True
