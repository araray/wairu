"""Volatile previews of admitted model streams, served by the producing process."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import socket
import sys
from contextlib import asynccontextmanager
from contextvars import ContextVar
from time import monotonic

from wairu.host.local_socket import is_owner
from wairu.sessions import signals

MAX_LIVE_TEXT = 32 * 1024
LIVE_BOUNDARY = """
    SELECT seq,kind,json_extract(body,'$.completion.stream') AS streaming,
           json_extract(body,'$.worker_generation') AS worker_generation
    FROM events
    WHERE stream=? AND kind IN (
        'attempt.started','attempt.settled','attempt.reconciled','attempt.not_sent',
        'attempt.input_changed','attempt.feedback_input_changed','attempt.context_rejected','attempt.owner_retry',
        'recovery.blocked','turn.closed','turn.cancelled','archive.requested','turn.archived'
    ) ORDER BY seq DESC LIMIT 1
"""
_LOCAL_FRAME = 2 * MAX_LIVE_TEXT + 1024
_READ_TIME = 0.25
_TAGS = ("<think>", "<thinking>", "</think>", "</thinking>")
_SIGNALS = (signals.GOAL_COMPLETE.lower(), signals.NEEDS_ESCALATION.lower(), signals.NEEDS_CLARIFICATION.lower())
_MARKERS = re.compile("|".join(map(re.escape, (*_TAGS, *_SIGNALS))), re.IGNORECASE | re.ASCII)
_PREFIXES = frozenset(
    prefix[:length]
    for prefix in (*_TAGS, *(signal + " " for signal in _SIGNALS))
    for length in range(1, len(prefix))
)
_PREFIX_MAX = max(map(len, _PREFIXES))
_WORD = re.compile("[A-Za-z0-9_]")
_CONTROLS = {n: None for n in (*range(32), *range(127, 160)) if n not in (9, 10)}


def live_response_supported():
    return sys.platform == "linux" and hasattr(socket, "SO_PEERCRED")


class VisibleResponse:
    """Keep partial delimiters private while filtering streaming display text."""

    def __init__(self):
        self._pending = ""
        self._before = ""
        self._depth = 0

    def feed(self, fragment):
        text = self._pending + fragment
        # A marker at the right edge needs its following boundary before it
        # can be distinguished from a literal identifier.
        end = len(text)
        for length in range(min(end, _PREFIX_MAX), 0, -1):
            if text[-length:].lower() in _PREFIXES:
                end -= length
                break
        pos = 0
        visible = []
        for match in _MARKERS.finditer(text, 0, end):
            if not self._depth:
                visible.append(text[pos:match.start()])
            marker = match[0]
            if marker.startswith("</"):
                self._depth = max(0, self._depth - 1)
            elif marker.startswith("<"):
                self._depth += 1
            elif not self._depth:
                before = text[match.start() - 1] if match.start() else self._before
                after = text[match.end():match.end() + 1]
                if _WORD.fullmatch(before) or _WORD.fullmatch(after):
                    visible.append(marker)
            pos = match.end()
        if not self._depth:
            visible.append(text[pos:end])
        if end:
            self._before = text[end - 1]
        self._pending = text[end:]
        return "".join(visible).translate(_CONTROLS)


def _address(journal_path, turn_id, attempt_seq):
    namespace = os.fsencode(journal_path.resolve())
    name = f"{os.geteuid()}/{turn_id}/{attempt_seq}".encode("ascii")
    digest = hashlib.sha256(namespace + b"\x00" + name).hexdigest()
    return f"\x00wairu-live-{digest}"


class _Publisher:
    def __init__(self):
        self.filter = VisibleResponse()
        self.text = b""
        self.offset = 0

    def add(self, fragment):
        extra = self.filter.feed(fragment)
        if extra:
            combined = self.text + extra.encode("utf-8", errors="replace")
            suffix = combined[-MAX_LIVE_TEXT:].decode("utf-8", errors="ignore").encode("utf-8")
            self.offset += len(combined) - len(suffix)
            self.text = suffix

    def reply(self, _reader, writer):
        try:
            if is_owner(writer.get_extra_info("socket")):
                data = json.dumps(
                    {"text": self.text.decode("utf-8"), "offset": self.offset},
                    ensure_ascii=False, separators=(",", ":"),
                ).encode()
                writer.write(data)
        finally:
            writer.close()


_active: ContextVar[_Publisher | None] = ContextVar("wairu_live_response", default=None)


@asynccontextmanager
async def publish_live_response(journal_path, turn_id, attempt_seq):
    """Offer a bounded in-memory snapshot to same-UID companion hosts."""
    publisher = _Publisher()
    try:
        server = await asyncio.start_unix_server(
            publisher.reply, path=_address(journal_path, turn_id, attempt_seq), backlog=8,
        )
    except OSError:
        # A preview failure cannot change provider dispatch or settlement.
        yield
        return
    async with server:
        token = _active.set(publisher)
        try:
            yield
        finally:
            _active.reset(token)


def record_live_text(fragment):
    if publisher := _active.get():
        publisher.add(fragment)


def read_live_snapshot(journal_path, turn_id, attempt_seq):
    """Return a snapshot, or None when the admitted producer cannot be reached."""
    deadline = monotonic() + _READ_TIME
    data = bytearray()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.settimeout(_READ_TIME)
            peer.connect(_address(journal_path, turn_id, attempt_seq))
            if not is_owner(peer):
                return None
            while len(data) <= _LOCAL_FRAME:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return None
                peer.settimeout(remaining)
                chunk = peer.recv(min(8192, _LOCAL_FRAME + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
        if len(data) > _LOCAL_FRAME:
            return None
        snapshot = json.loads(data)
        if (
            isinstance(snapshot, dict) and snapshot.keys() == {"text", "offset"}
            and isinstance(snapshot["text"], str) and len(snapshot["text"].encode()) <= MAX_LIVE_TEXT
            and type(snapshot["offset"]) is int and 0 <= snapshot["offset"] <= 2**63 - 1
        ):
            return snapshot
    except (OSError, ValueError, RecursionError):
        pass
    return None
