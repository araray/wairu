"""Follow complete records from one append-only native capture."""

from __future__ import annotations

import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from wairu.sessions.trace import _RECORD_LIMIT, TracePrefix, TraceProjection
from wairu.sessions.trace_export import _PREFIXES
from wairu.sessions.trace_liveness import writer_lock_held
from wairu.sessions.trace_timing import TraceTiming

_RECORDS_PER_POLL = 256


class TraceSourceChanged(ValueError):
    """The path no longer contains the same append-only capture."""


@dataclass(frozen=True)
class TraceBinding:
    run_id: str
    turn_id: str | None
    device: int
    inode: int

    def verify(self, stream, info):
        if (info.st_dev, info.st_ino) != (self.device, self.inode):
            raise TraceSourceChanged("Recorded trace file was replaced")
        if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise TraceSourceChanged("Recorded trace file is no longer private")
        header = TraceProjection()
        header.accept_line(stream.readline(_RECORD_LIMIT + 1))
        if (header.run_id, header.turn_id, header.worker) != (self.run_id, self.turn_id, None):
            raise TraceSourceChanged("Recorded trace header does not match the saved capture")
        stream.seek(0)


@contextmanager
def open_capture(path, *, binding: TraceBinding | None = None):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if binding is not None:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Choose a regular trace file")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            if binding is not None:
                binding.verify(stream, info)
            yield stream, info
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class TraceFollowUpdate:
    report: dict | None
    state: str
    checkpoint: tuple[int, str] | None = None

    @property
    def terminal(self) -> bool:
        return self.state in ("closed", "interrupted")


class TraceFollower:
    """Keep one projection and byte cursor, with only a short-lived read descriptor."""

    def __init__(self, path: Path, *, binding: TraceBinding | None = None):
        try:
            self.path = path.expanduser().absolute()
        except RuntimeError as exc:
            raise ValueError("Could not expand the trace path") from exc
        self.projection = TraceProjection(include_context=True)
        self.prefix = TracePrefix()
        self.timing = TraceTiming()
        self.binding = binding
        self.identity: tuple[int, int] | None = None
        self.header = b""
        self.tail: tuple[int, bytes] | None = None
        self.offset = 0
        self.extent = 0
        self.backlog = False
        self.published_sequence: int | None = None
        self.published_timing = False

    def poll(self, *, include_timing=False) -> TraceFollowUpdate:
        with open_capture(self.path, binding=self.binding) as (stream, info):
            identity = (info.st_dev, info.st_ino)
            if self.identity is None:
                self.identity = identity
            elif self.identity != identity or info.st_size < self.extent:
                raise TraceSourceChanged("Trace source was replaced or truncated")
            if self.header and stream.read(len(self.header)) != self.header:
                raise TraceSourceChanged("Trace header changed while following")
            if self.tail:
                offset, last = self.tail
                stream.seek(offset)
                if stream.read(len(last)) != last:
                    raise TraceSourceChanged("Previously read trace boundary changed")
            if info.st_size != self.extent or self.backlog:
                self.backlog = self._consume(stream, info.st_size)
                self.extent = info.st_size
            state = self._state(stream)
        report = None
        timed = include_timing or state in ("closed", "interrupted")
        if self.published_sequence != self.projection.seq or (timed and not self.published_timing):
            report = self.projection.snapshot()
            if timed:
                self.timing.augment(report)
            self.published_sequence = self.projection.seq
            self.published_timing = timed
        return TraceFollowUpdate(report, state, self.prefix.checkpoint() if report is not None else None)

    def _consume(self, stream, extent):
        stream.seek(self.offset)
        for _ in range(_RECORDS_PER_POLL):
            if self.offset == extent:
                return False
            raw = stream.readline(min(_RECORD_LIMIT + 1, extent - self.offset))
            if not raw:
                raise TraceSourceChanged("Trace source was truncated while reading")
            if not self.header and raw.startswith(_PREFIXES):
                raise ValueError("Use /trace browse for a shareable report")
            row = self.projection.accept_line(raw)
            if row is None:
                return False
            self.prefix.add(raw)
            self.timing.observe(row)
            if not self.header:
                self.header = raw
            self.tail = self.offset, raw
            self.offset += len(raw)
        return self.offset < extent

    def _state(self, stream):
        if self.backlog:
            return "catching up"
        if self.projection.closed:
            return "closed"
        if not self.header:
            return "waiting for header"
        if not self.projection.has_writer_lock:
            return "writer status unknown"
        held = writer_lock_held(stream)
        if held is False and os.fstat(stream.fileno()).st_size == self.extent:
            return "interrupted"
        return "writer status unknown" if held is None else "following"


def start_trace_follow(path: Path, *, binding: TraceBinding | None = None) -> tuple[TraceFollower, TraceFollowUpdate]:
    follower = TraceFollower(path, binding=binding)
    return follower, follower.poll()
