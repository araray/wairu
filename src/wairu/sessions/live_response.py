"""Volatile previews of admitted model streams and tool effects."""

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
    SELECT seq,kind,at,json_extract(body,'$.step') AS step,
           CASE WHEN json_type(body,'$.completion')='object'
                THEN coalesce(json_extract(body,'$.completion.stream'),0) END AS streaming,
           json_extract(body,'$.worker_generation') AS worker_generation,
           json_extract(body,'$.context_retry_sequence') AS context_retry_sequence,
           CASE WHEN kind='attempt.started' THEN json_extract(body,'$.darwin_repair_of') END AS darwin_repair_of,
           CASE WHEN kind='turn.closed' THEN json_extract(body,'$.tool_stop') END AS tool_stop,
           CASE WHEN kind='recovery.blocked' THEN json_extract(body,'$.state') END AS recovery_state
    FROM events
    WHERE stream=? AND kind IN (
        'attempt.started','attempt.settled','attempt.reconciled','attempt.not_sent',
        'attempt.input_changed','attempt.feedback_input_changed','attempt.context_rejected','attempt.owner_retry',
        'context.retry.stopped',
        'recovery.blocked','turn.closed','turn.cancelled','turn.paused','turn.resumed','archive.requested','turn.archived'
    ) ORDER BY seq DESC LIMIT 1
"""
LIVE_MCP_EFFECT = """
    SELECT started.seq FROM events AS started
    WHERE started.stream=? AND started.seq>? AND started.kind='effect.started'
      AND json_type(started.body,'$.proof.mcp_contract')='text'
      AND NOT EXISTS (
          SELECT 1 FROM events AS settled
          WHERE settled.stream=started.stream AND settled.seq>started.seq AND settled.kind='tool.result'
            AND json_extract(settled.body,'$.step') IS json_extract(started.body,'$.step')
            AND json_extract(settled.body,'$.result.call_id')=json_extract(started.body,'$.call_id')
      )
    ORDER BY started.seq DESC LIMIT 1
"""
_LOCAL_FRAME = 2 * MAX_LIVE_TEXT + 1024
_TOOL_FRAME = 1024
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


def _address(journal_path, turn_id, sequence, *, label="live"):
    namespace = os.fsencode(journal_path.resolve())
    name = f"{os.geteuid()}/{turn_id}/{sequence}".encode("ascii")
    digest = hashlib.sha256(namespace + b"\x00" + name).hexdigest()
    return f"\x00wairu-{label}-{digest}"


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

    def snapshot(self):
        return {"text": self.text.decode("utf-8"), "offset": self.offset}


@asynccontextmanager
async def _serve_snapshot(address, read):
    def reply(_reader, writer):
        try:
            if is_owner(writer.get_extra_info("socket")):
                writer.write(json.dumps(read(), ensure_ascii=False, separators=(",", ":")).encode())
        finally:
            writer.close()

    try:
        server = await asyncio.start_unix_server(reply, path=address, backlog=8)
    except OSError:
        # A preview failure cannot change dispatch or settlement.
        yield False
        return
    async with server:
        yield True


_active: ContextVar[_Publisher | None] = ContextVar("wairu_live_response", default=None)


@asynccontextmanager
async def publish_live_response(journal_path, turn_id, attempt_seq):
    """Offer a bounded in-memory snapshot to same-UID companion hosts."""
    publisher = _Publisher()
    async with _serve_snapshot(_address(journal_path, turn_id, attempt_seq), publisher.snapshot) as serving:
        if not serving:
            yield
            return
        token = _active.set(publisher)
        try:
            yield
        finally:
            _active.reset(token)


def record_live_text(fragment):
    if publisher := _active.get():
        publisher.add(fragment)


@asynccontextmanager
async def publish_darwin_progress(journal_path, turn_id, attempt_seq):
    """Publish liveness and validated frame counts for the native phase."""
    snapshot = {"frames": 0}

    def advance():
        snapshot["frames"] += 1

    address = _address(journal_path, turn_id, attempt_seq, label="darwin")
    async with _serve_snapshot(address, snapshot.copy) as serving:
        yield advance if serving else None


@asynccontextmanager
async def publish_mcp_progress(journal_path, turn_id, effect_at, name):
    """Expose only the latest numeric update during the exact admitted effect."""
    snapshot = {}

    def update(progress, total):
        snapshot.update(name=name, progress=progress, total=total)

    address = _address(journal_path, turn_id, effect_at, label="mcp")
    async with _serve_snapshot(address, snapshot.copy) as serving:
        yield update if serving else None


def valid_mcp_progress(snapshot):
    if not isinstance(snapshot, dict) or snapshot.keys() != {"name", "progress", "total"}:
        return False
    name, progress, total = snapshot["name"], snapshot["progress"], snapshot["total"]
    return (
        isinstance(name, str) and 0 < len(name) <= 128 and name.isprintable()
        and type(progress) in (int, float) and 0 <= progress <= sys.float_info.max
        and (total is None or (type(total) in (int, float) and 0 < total <= sys.float_info.max and progress <= total))
    )


def _read_snapshot(address, limit):
    deadline = monotonic() + _READ_TIME
    data = bytearray()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.settimeout(_READ_TIME)
            peer.connect(address)
            if not is_owner(peer):
                return None
            while len(data) <= limit:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return None
                peer.settimeout(remaining)
                chunk = peer.recv(min(8192, limit + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
        return json.loads(data) if len(data) <= limit else None
    except (OSError, ValueError, RecursionError):
        return None


def read_live_snapshot(journal_path, turn_id, attempt_seq):
    """Return a snapshot, or None when the admitted producer cannot be reached."""
    snapshot = _read_snapshot(_address(journal_path, turn_id, attempt_seq), _LOCAL_FRAME)
    try:
        if (
            isinstance(snapshot, dict) and snapshot.keys() == {"text", "offset"}
            and isinstance(snapshot["text"], str) and len(snapshot["text"].encode()) <= MAX_LIVE_TEXT
            and type(snapshot["offset"]) is int and 0 <= snapshot["offset"] <= 2**63 - 1
        ):
            return snapshot
    except UnicodeError:
        pass
    return None


def read_mcp_progress(journal_path, turn_id, effect_at):
    snapshot = _read_snapshot(_address(journal_path, turn_id, effect_at, label="mcp"), _TOOL_FRAME)
    return snapshot if valid_mcp_progress(snapshot) else None


def read_darwin_progress(journal_path, turn_id, attempt_seq):
    address = _address(journal_path, turn_id, attempt_seq, label="darwin")
    snapshot = _read_snapshot(address, _TOOL_FRAME)
    if (isinstance(snapshot, dict) and snapshot.keys() == {"frames"}
            and type(snapshot["frames"]) is int and 0 <= snapshot["frames"] < 2**63):
        return snapshot
    return None
