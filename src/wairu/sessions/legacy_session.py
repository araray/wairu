"""Adopt a legacy transcript into the local recorded conversation catalog."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from uuid import NAMESPACE_URL, UUID, uuid5

from wairu.sessions.coding_archive import storage_binding
from wairu.sessions.journal import JournalWriter, UninitializedJournal, contract_digest
from wairu.sessions.portable import (
    _SESSION_ID,
    MAX_BYTES,
    _encode,
    _project_message,
    _require_producer,
    _validate_messages,
)

LEGACY_CATEGORY = "legacy-session"
_EVENT = "legacy.imported"
_MARKER = "wairu_legacy_import"
_BINDING_FIELDS = {"version", "scope", "messages", "prefix", "source_session", "legacy_counters",
                   "unsettled_messages_omitted", "historical_effects"}


def _checkpoint(journal, source):
    path = journal.path.parent.parent / "sessions" / f"{source}.json"
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
                return source, {}
            data = json.loads(stream.read(65537))
    except (OSError, UnicodeError, ValueError, RecursionError):
        return source, {}
    if not isinstance(data, dict) or data.get("session_id", source) != source:
        return source, {}
    native = data.get("llmcore_session_id", source)
    if not isinstance(native, str) or _SESSION_ID.fullmatch(native) is None:
        raise ValueError("The legacy checkpoint has an invalid session ID")
    return native, {
        key: data[key] for key in ("turn_count", "turn_sequence", "tokens_used")
        if type(data.get(key)) is int and data[key] >= 0
    }


def read_legacy_import(journal, workspace, ident):
    try:
        stream = UUID(ident).hex
    except (ValueError, TypeError, AttributeError):
        return None
    try:
        with journal.transaction() as db:
            owner = db.execute("SELECT workspace,parent FROM streams WHERE id=? AND category=?",
                               (stream, LEGACY_CATEGORY)).fetchone()
            if owner is None:
                return None
            if owner["workspace"] != workspace or owner["parent"] != ident:
                raise ValueError("Open this migrated conversation from its recorded workspace")
            events = list(journal.replay_in(db, workspace, LEGACY_CATEGORY, stream))
    except (FileNotFoundError, UninitializedJournal):
        return None
    if len(events) != 1 or events[0]["kind"] != _EVENT or events[0]["body"].get("session_id") != ident:
        raise ValueError("Invalid legacy conversation receipt")
    return events[0]["body"]


def _prefix(session, count):
    messages = [message for message in session.messages if message.role != "system"]
    return [_project_message(message.model_dump(mode="json")) for message in messages[:count]]


def _verified_copy(child, scope):
    marker = child.metadata.get(_MARKER)
    if (not isinstance(marker, dict) or marker.keys() != _BINDING_FIELDS or marker["scope"] != scope or marker["version"] != 1
            or type(count := marker.get("messages")) is not int or count <= 0):
        raise ValueError("The reserved destination is not this legacy conversation")
    rows = _prefix(child, count)
    if len(rows) != count or contract_digest(rows) != marker.get("prefix"):
        raise ValueError("The migrated history prefix has changed")
    return marker, rows


def _display(rows):
    from llmcore.models import Message

    from wairu.integrations.grimoire_runtime import bundled_runtime
    from wairu.repl.transcript import project_transcript

    continuation = bundled_runtime().render("wairu/turn/continuation_direct_answer").strip()
    return project_transcript([Message(**row) for row in rows], (), storage=None, continuations={continuation})


async def _publish_history(writer, child, scope, *, source_title=None):
    marker, rows = await asyncio.to_thread(_verified_copy, child, scope)
    history = rows if "harness" in scope else await asyncio.to_thread(_display, rows)
    title = source_title or next((row["content"][:500] for row in history if row["role"] == "user"),
                                "Migrated conversation")
    preview = next((row["content"][:900] for row in reversed(history) if row["role"] == "assistant"), "")
    await writer.record("import", _EVENT, {
        **marker, "session_id": child.id, "history": history, "title": title, "preview": preview,
    })
    return marker


async def validate_legacy_session(client, journal, workspace, ident):
    from llmcore.exceptions import SessionNotFoundError

    receipt = await asyncio.to_thread(read_legacy_import, journal, workspace, ident)
    if receipt is None or client is None:
        return receipt
    if receipt["scope"]["store"] != storage_binding(client):
        raise ValueError("Open this migrated conversation with its original llmcore session store")
    try:
        child = await client.get_session(ident)
    except SessionNotFoundError as exc:
        raise ValueError("The migrated history is missing from its original llmcore session store") from exc
    marker, _ = await asyncio.to_thread(_verified_copy, child, receipt["scope"])
    if marker != {key: receipt.get(key) for key in _BINDING_FIELDS}:
        raise ValueError("The imported conversation does not match its migration receipt")
    return receipt


async def migrate_legacy_session(client, journal, workspace, source):
    """Publish one import receipt, including when the model store saved just before an exit."""
    from llmcore.exceptions import SessionNotFoundError

    if not _SESSION_ID.fullmatch(source):
        raise ValueError("Invalid legacy session ID")
    _require_producer(client)
    scope = {"source": source, "workspace": workspace, "journal": str(journal.path.resolve()),
             "store": storage_binding(client)}
    ident = str(uuid5(NAMESPACE_URL, contract_digest({"kind": LEGACY_CATEGORY, **scope})))
    writer = JournalWriter(journal, workspace, ident, LEGACY_CATEGORY, ident)
    with writer.claim(wait_seconds=5):
        existing = await validate_legacy_session(client, journal, workspace, ident)
        if existing is not None:
            marker = existing
            reused = True
        else:
            try:
                child = await client.get_session(ident)
            except SessionNotFoundError:
                child = None
            reused = child is not None
            if child is None:
                native, counters = await asyncio.to_thread(_checkpoint, journal, source)
                chat = await client.export_session(native, format="dict", include_metadata=False,
                                                   include_context_items=False)
                messages = [row for row in chat["messages"] if row["role"] != "system"]
                stop = next((i for i in range(len(messages), 0, -1)
                             if messages[i - 1]["role"] == "assistant" and not messages[i - 1].get("tool_calls")), 0)
                if not stop:
                    raise ValueError("The legacy session has no settled assistant reply")
                rows = [_project_message(row) for row in messages[:stop]]
                _validate_messages(rows)
                if len(_encode({"messages": rows})) > MAX_BYTES:
                    raise ValueError("Legacy conversation exceeds 16 MiB")
                marker = {"version": 1, "scope": scope, "messages": len(rows), "prefix": contract_digest(rows),
                          "source_session": native, "legacy_counters": counters,
                          "unsettled_messages_omitted": len(messages) - stop, "historical_effects": "unverified"}
                await client.import_session(
                    {"llmcore_export_version": chat["llmcore_export_version"], "messages": rows},
                    format="dict", destination_id=ident, destination_metadata={_MARKER: marker},
                    new_name="Migrated Wairu conversation",
                )
                child = await client.get_session(ident)
            marker = await _publish_history(writer, child, scope)
    return {"session_id": ident, "reused": reused, **{
        key: marker[key] for key in ("source_session", "messages", "legacy_counters", "unsettled_messages_omitted",
                                     "historical_effects")
    }}


async def import_foreign_history(client, journal, workspace, transcript):
    """Admit a projected transcript using the same workspace and prefix fence as a legacy copy."""
    from llmcore.exceptions import SessionNotFoundError

    _require_producer(client)
    scope = {
        "source": transcript.source, "harness": transcript.harness, "format": transcript.format,
        "snapshot": contract_digest({
            "rows": transcript.rows, "title": transcript.title,
            "unsettled_messages_omitted": transcript.unsettled,
        }),
        "workspace": workspace, "journal": str(journal.path.resolve()), "store": storage_binding(client),
    }
    ident = str(uuid5(NAMESPACE_URL, contract_digest({"kind": LEGACY_CATEGORY, **scope})))
    writer = JournalWriter(journal, workspace, ident, LEGACY_CATEGORY, ident)
    with writer.claim(wait_seconds=5):
        receipt = await validate_legacy_session(client, journal, workspace, ident)
        if receipt is None:
            try:
                child = await client.get_session(ident)
            except SessionNotFoundError:
                child = None
            reused = child is not None
            if child is None:
                marker = {
                    "version": 1, "scope": scope, "messages": len(transcript.rows),
                    "prefix": contract_digest(transcript.rows), "source_session": transcript.source,
                    "legacy_counters": {}, "unsettled_messages_omitted": transcript.unsettled,
                    "historical_effects": "unverified",
                }
                await client.import_session(
                    {"llmcore_export_version": "1.0", "messages": transcript.rows}, format="dict",
                    destination_id=ident, destination_metadata={_MARKER: marker},
                    new_name=transcript.title or f"Imported {transcript.harness} conversation",
                )
                child = await client.get_session(ident)
            await _publish_history(writer, child, scope, source_title=transcript.title)
        else:
            reused = True
    return {"session_id": ident, "reused": reused, **transcript.describe()}
