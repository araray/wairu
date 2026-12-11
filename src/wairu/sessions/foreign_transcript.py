"""Read settled, human-visible conversation text from another harness."""

from __future__ import annotations

import io
import json
import os
import stat
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from wairu.sessions.portable import (
    _SESSION_ID,
    MAX_BYTES,
    _encode,
    _unique_keys,
    _validate_messages,
)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SETTLED_KIMI = ("stop", "end_turn")


@dataclass(frozen=True)
class ForeignTranscript:
    harness: str
    format: str
    source: str
    title: str | None
    rows: list[dict]
    unsettled: int

    def describe(self) -> dict:
        return {
            "source_harness": self.harness, "source_format": self.format,
            "source_session": self.source, "title": self.title, "messages": len(self.rows),
            "unsettled_messages_omitted": self.unsettled, "historical_effects": "unverified",
        }


def _read_file(path: Path, limit: int = MAX_BYTES) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Session source must be a regular file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Session source exceeds {limit:,} bytes")
    return data


def _object(data: bytes, label: str) -> dict:
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError(f"Invalid JSON in {label}") from None
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {label}")
    return value


def _jsonl(data: bytes, label: str):
    lines = data.split(b"\n")
    # An append in flight is outside the durable log.
    for index, line in enumerate(lines[:-1], 1):
        if line.strip():
            yield _object(line, f"{label} line {index}")


def _fields(value) -> dict:
    return value if isinstance(value, dict) else {}


def _text(parts) -> str:
    if not isinstance(parts, list):
        return ""
    return "\n\n".join(
        part["text"] for part in parts
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
    )


def _title(value) -> str | None:
    if not isinstance(value, str):
        return None
    return " ".join("".join(c for c in value if c.isprintable() or c.isspace()).split())[:200] or None


def _message(role: str, content: str, time) -> dict:
    instant = _EPOCH
    if type(time) is int and 0 <= time < 253402300800000:
        instant += timedelta(milliseconds=time)
    return {"role": role, "content": content, "timestamp": instant.isoformat().replace("+00:00", "Z")}


def _transcript(harness, source_format, source, title, rows, unsettled):
    if not isinstance(source, str) or not _SESSION_ID.fullmatch(source):
        raise ValueError("The source session ID is invalid")
    if not rows:
        raise ValueError("The session contains no settled text exchanges")
    previous = rows[0]["timestamp"]
    previous_time = datetime.fromisoformat(previous)
    for row in rows:
        # The log order is authoritative if the source clock went backward.
        current_time = datetime.fromisoformat(row["timestamp"])
        if current_time < previous_time:
            row["timestamp"] = previous
        else:
            previous, previous_time = row["timestamp"], current_time
    _validate_messages(rows)
    if len(_encode({"messages": rows})) > MAX_BYTES:
        raise ValueError("The projected transcript exceeds 16 MiB")
    return ForeignTranscript(harness, source_format, source, _title(title), rows, unsettled)


def read_kimi_session(directory: Path) -> ForeignTranscript:
    """Project the protocol 1.5 main-agent wire, keeping source headings and settled text."""
    state = _object(_read_file(directory / "state.json", 256 * 1024), "Kimi state.json")
    events = _jsonl(_read_file(directory / "agents" / "main" / "wire.jsonl"), "Kimi wire.jsonl")
    header = next(events, {})
    if header.get("type") != "metadata" or header.get("protocol_version") != "1.5":
        raise ValueError("Kimi import requires a main-agent wire with protocol 1.5")
    rows, prompts, parts = [], [], []
    turn = step = final = None
    unsettled = 0
    for row in events:
        if row.get("agentId", "main") != "main":
            continue
        kind, time = row.get("type"), row.get("time")
        if kind == "context.clear":
            rows.clear()
            prompts, parts, final, turn, step = [], [], None, None, None
            unsettled = 0
        elif kind == "turn.prompt":
            unsettled += len(prompts)
            prompts, parts, final, step = [], [], None, None
            turn = row.get("turnId")
            if type(turn) is not int:
                turn = None
            if turn is not None and _fields(row.get("origin")).get("kind") == "user":
                if (text := _text(row.get("input"))).strip():
                    prompts.append(_message("user", text, time))
        elif turn is not None and prompts:
            if kind == "turn.steer" and row.get("turnId") == turn:
                if _fields(row.get("origin")).get("kind") == "user" and (text := _text(row.get("input"))).strip():
                    prompts.append(_message("user", text, time))
                    final = None
            elif kind == "context.append_loop_event":
                event = _fields(row.get("event"))
                if event.get("turnId") != str(turn):
                    continue
                if event.get("type") == "step.begin":
                    step = event.get("uuid")
                    parts, final = [], None
                elif step and event.get("type") == "content.part" and event.get("stepUuid") == step:
                    if text := _text([event.get("part")]):
                        parts.append(text)
                elif step and event.get("type") == "step.end" and event.get("uuid") == step:
                    text = "\n\n".join(parts)
                    if event.get("finishReason") in _SETTLED_KIMI and text.strip():
                        final = _message("assistant", text, time)
                    step = None
            elif kind == "turn.ended" and row.get("turnId") == turn:
                if row.get("reason") == "completed" and final:
                    rows.extend([*prompts, final])
                else:
                    unsettled += len(prompts)
                prompts, final, turn, step = [], None, None, None
    return _transcript("Kimi Code", "wire 1.5", state.get("id"), state.get("title", state.get("customTitle")),
                       rows, unsettled + len(prompts))


def _deepseek_log(path: Path) -> bytes:
    if path.suffix.casefold() != ".zip":
        return _read_file(path)

    try:
        with ZipFile(io.BytesIO(_read_file(path, MAX_BYTES * 4))) as archive:
            candidates = [entry for entry in archive.infolist() if entry.filename == "session.v4.jsonl"]
            if len(candidates) != 1:
                raise ValueError("Expected one root session.v4.jsonl in the DeepSeek Harness export")
            entry = candidates[0]
            if entry.file_size > MAX_BYTES:
                raise ValueError("DeepSeek session log exceeds 16 MiB")
            with archive.open(entry) as stream:
                data = stream.read(MAX_BYTES + 1)
    except (BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError("Could not read the DeepSeek Harness export") from exc
    if len(data) > MAX_BYTES:
        raise ValueError("DeepSeek session log exceeds 16 MiB")
    return data


def read_deepseek_session(path: Path) -> ForeignTranscript:
    """Project a version 4 root session without materializing archive attachments."""
    events = _jsonl(_deepseek_log(path), "DeepSeek session log")
    header = next(events, {})
    if (header.get("type") != "session" or header.get("version") != 4
            or header.get("origin") == "subagent"):
        raise ValueError("DeepSeek import requires a version 4 root session log")
    rows, prompts = [], []
    turn = title = final = None
    unsettled = 0
    for seq, row in enumerate(events):
        if type(row.get("seq")) is not int or row["seq"] != seq:
            raise ValueError("DeepSeek session log contains a sequence gap")
        kind, data = row.get("type"), _fields(row.get("data"))
        if kind == "session/title" and isinstance(data.get("title"), str):
            title = data["title"]
        elif kind == "turn/start":
            unsettled += len(prompts)
            turn = data.get("turn")
            prompts, final = [], None
        elif turn is not None:
            if kind == "user/message" and row.get("surfaceOp") == "append":
                if _fields(data.get("source")).get("kind") == "user":
                    if (text := _text(data.get("content"))).strip():
                        prompts.append(_message("user", text, row.get("time")))
                    final = None
            elif kind == "assistant/message" and data.get("turn") == turn and row.get("surfaceOp") == "append":
                message = _fields(data.get("message"))
                parts = message.get("content")
                final = None
                if (message.get("role") == "assistant" and _fields(message.get("source")).get("kind") == "model"
                        and isinstance(parts, list) and not any(_fields(p).get("type") == "tool-call" for p in parts)
                        and (text := _text(parts)).strip()):
                    final = _message("assistant", text, row.get("time"))
            elif kind in ("assistant/attempt", "tool/call"):
                final = None
            elif kind == "turn/end" and data.get("turn") == turn:
                if _fields(data.get("reason")).get("kind") == "completed" and prompts and final:
                    rows.extend([*prompts, final])
                else:
                    unsettled += len(prompts)
                prompts, final, turn = [], None, None
    return _transcript("DeepSeek Harness", "session v4", header.get("id"), title, rows, unsettled + len(prompts))


def read_foreign_session(source: str, path: Path) -> ForeignTranscript:
    readers = {"kimi": read_kimi_session, "deepseek": read_deepseek_session}
    if source not in readers:
        raise ValueError("Choose kimi or deepseek as the source harness")
    return readers[source](path)
