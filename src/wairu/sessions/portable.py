"""Transfer a settled conversation into a fresh local session."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import stat
from base64 import b64encode
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from wairu.plugins.workspace import write_new_private_file
from wairu.sessions.coding_archive import storage_binding
from wairu.sessions.journal import (
    JournalWriter,
    UninitializedJournal,
    contract_digest,
    default_journal,
)

SCHEMA = "wairu.session.archive.v1"
IMAGE_SCHEMA = "wairu.session.archive.v2"
MIXED_SCHEMA = "wairu.session.archive.v3"
DIALOGUE_IMAGE_SCHEMA = "wairu.session.archive.v4"
REDACTED_SCHEMA = "wairu.session.archive.redacted.v1"
_DIALOGUE_SCHEMAS = (MIXED_SCHEMA, DIALOGUE_IMAGE_SCHEMA)
ARCHIVE_CATEGORY = "session-import"
ARCHIVE_IMPORTED = "archive.imported"
_REDACTED_TIMESTAMP = "2000-01-01T00:00:00Z"
MAX_BYTES = 16 * 1024 * 1024
MAX_MESSAGES = 10_000
_SESSION_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_DIALOGUE_FIELDS = {"engine", "prompt", "response", "asked_at", "answered_at"}


def _encode(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _checksum(value: dict) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def _unique_keys(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate archive field")
    return fields


def _fields(value, required: set[str]) -> bool:
    return isinstance(value, dict) and value.keys() == required


def _function_call(call) -> dict:
    if not isinstance(call, dict) or call.get("type") != "function" or not isinstance(call.get("id"), str):
        raise ValueError("Invalid native request in session archive")
    function = call.get("function")
    if (not isinstance(function, dict) or not isinstance(function.get("name"), str)
            or not function["name"] or not call["id"] or not isinstance(function.get("arguments"), str)):
        raise ValueError("Invalid native function in session archive")
    return {"type": "function", "id": call["id"],
            "function": {key: function[key] for key in ("name", "arguments")}}


def _validate_inline_images(images):
    from wairu.sessions.handoff_images import MAX_IMAGES, decode_saved_image, draft_image_type

    if not isinstance(images, list) or not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError("Unsupported inline image list in session archive")
    for image in images:
        raw = decode_saved_image(image)
        if draft_image_type(raw) != image["media_type"] or b64encode(raw).decode("ascii") != image["data"]:
            raise ValueError("Archived images must use a matching media type and canonical base64")


def _project_message(row: dict, *, include_images=False) -> dict:
    if not isinstance(row, dict) or any(not isinstance(row.get(key), str) for key in ("role", "content", "timestamp")):
        raise ValueError("Invalid message in session archive")
    role = row["role"]
    if role not in {"user", "assistant", "tool"}:
        raise ValueError("Unsupported message role in session archive")
    projected = {key: row[key] for key in ("role", "content", "timestamp")}
    calls, reply = row.get("tool_calls"), row.get("tool_call_id")
    if calls:
        if role != "assistant" or not isinstance(calls, list):
            raise ValueError("Only an assistant message can own native requests")
        projected["tool_calls"] = [_function_call(call) for call in calls]
    if role == "tool":
        if not isinstance(reply, str) or not reply:
            raise ValueError("A tool result requires a native request ID")
        projected["tool_call_id"] = reply
    elif reply is not None:
        raise ValueError("Unexpected tool result ID in session archive")
    metadata = row.get("metadata")
    if include_images and isinstance(metadata, dict) and "inline_images" in metadata:
        if role != "user":
            raise ValueError("Only a user message can carry archived images")
        projected["metadata"] = {"inline_images": metadata["inline_images"]}
    return projected


def _validate_messages(rows, *, include_images=False, allow_empty=False):
    from llmcore.context.messages import sanitize_tool_message_pairs
    from llmcore.models import Message

    minimum = 0 if allow_empty else 1
    if not isinstance(rows, list) or not minimum <= len(rows) <= MAX_MESSAGES:
        raise ValueError(f"Session archive must contain between 1 and {MAX_MESSAGES:,} messages")
    for row in rows:
        if _project_message(row, include_images=include_images) != row:
            raise ValueError("Session archive messages contain unsupported fields")
        if "metadata" in row:
            _validate_inline_images(row["metadata"]["inline_images"])
    try:
        messages = [Message(**row) for row in rows]
    except ValueError as exc:
        raise ValueError("Invalid message timestamp in session archive") from exc
    if any(message.model_dump(mode="json", include={"timestamp"})["timestamp"] != row["timestamp"]
           for row, message in zip(rows, messages, strict=True)):
        raise ValueError("Session archive timestamps must use the canonical UTC representation")
    if any(a.timestamp > b.timestamp for a, b in pairwise(messages)):
        raise ValueError("Session archive messages are out of order")
    if messages != sanitize_tool_message_pairs(messages):
        raise ValueError("Session archive contains an incomplete native tool exchange")
    if messages and (messages[-1].role != "assistant" or messages[-1].tool_calls):
        raise ValueError("Session archive requires a settled assistant reply")


def _dialogue_time(value):
    if not isinstance(value, str):
        raise ValueError("Invalid dialogue timestamp in session archive")
    stamped = datetime.fromisoformat(value)
    if stamped.tzinfo is None:
        raise ValueError("Session archive dialogue timestamps require a UTC offset")
    return stamped.astimezone(UTC).isoformat()


def _validate_dialogue_rows(rows, *, include_images=False, verify_images=True):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_MESSAGES // 2:
        raise ValueError("Invalid settled dialogue in mixed session archive")
    for row in rows:
        has_images = include_images and isinstance(row, dict) and "images" in row
        required = _DIALOGUE_FIELDS | ({"images"} if has_images else set())
        if (not _fields(row, required) or row["engine"] not in ("lite", "darwin")
                or any(not isinstance(row[key], str) or not row[key].strip() for key in ("prompt", "response"))
                or any(_dialogue_time(row[key]) != row[key] for key in ("asked_at", "answered_at"))):
            raise ValueError("Invalid settled exchange in mixed session archive")
        if has_images:
            if row["engine"] != "darwin" or not isinstance(row["images"], list) or not row["images"]:
                raise ValueError("Only a Darwin exchange can carry saved dialogue images")
            if verify_images:
                _validate_inline_images(row["images"])
    if not any(row["engine"] == "darwin" for row in rows):
        raise ValueError("A mixed session archive requires settled Darwin dialogue")


def _validate(payload: dict) -> dict:
    schema = payload.get("schema") if isinstance(payload, dict) else None
    keys = {"schema", "chat", "sha256"}
    if schema in (SCHEMA, IMAGE_SCHEMA, *_DIALOGUE_SCHEMAS) and _fields(
        payload, keys | {"source"} | ({"dialogue"} if schema in _DIALOGUE_SCHEMAS else set())
    ):
        source = payload["source"]
        if (not _fields(source, {"session", "workspace_sha256"})
                or not isinstance(source["session"], str) or not _SESSION_ID.fullmatch(source["session"])
                or not isinstance(source["workspace_sha256"], str) or not _SHA256.fullmatch(source["workspace_sha256"])):
            raise ValueError("Invalid session archive provenance")
    elif schema != REDACTED_SCHEMA or not _fields(payload, keys):
        raise ValueError("Unsupported Wairu session archive")
    chat = payload["chat"]
    if not _fields(chat, {"llmcore_export_version", "messages"}) or chat["llmcore_export_version"] != "1.0":
        raise ValueError("Unsupported session archive chat payload")
    if payload["sha256"] != _checksum({key: value for key, value in payload.items() if key != "sha256"}):
        raise ValueError("Session archive checksum mismatch")
    _validate_messages(chat["messages"], include_images=schema in (IMAGE_SCHEMA, *_DIALOGUE_SCHEMAS),
                       allow_empty=schema in _DIALOGUE_SCHEMAS)
    if schema in _DIALOGUE_SCHEMAS:
        _validate_dialogue_rows(payload["dialogue"], include_images=schema == DIALOGUE_IMAGE_SCHEMA)
        if len(chat["messages"]) + 2 * len(payload["dialogue"]) > MAX_MESSAGES:
            raise ValueError(f"Session archive must contain at most {MAX_MESSAGES:,} native and dialogue messages")
        if schema == DIALOGUE_IMAGE_SCHEMA and not any("images" in row for row in payload["dialogue"]):
            raise ValueError("This session archive requires saved Darwin images")
    if schema == IMAGE_SCHEMA and not any("metadata" in row for row in chat["messages"]):
        raise ValueError("An image archive requires at least one inline image")
    if schema == REDACTED_SCHEMA and any(
        not _fields(row, {"role", "content", "timestamp"}) or row["timestamp"] != _REDACTED_TIMESTAMP
        or row["role"] not in {"user", "assistant"} for row in chat["messages"]
    ):
        raise ValueError("Redacted archives must contain only transcript text and synthetic timestamps")
    return payload


def read_archive(path: Path) -> dict:
    """Check the archive before opening any store or reading local settings."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Session archive must be a regular file")
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Session archive exceeds 16 MiB")
    try:
        return _validate(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid session archive JSON") from exc


def describe_archive(payload: dict) -> dict:
    rows = payload["chat"]["messages"]
    dialogue = payload.get("dialogue")
    return {"schema": payload["schema"], "sha256": payload["sha256"],
            **({"source": payload["source"]} if "source" in payload else {}),
            **({"inline_images": sum(len(row["metadata"]["inline_images"]) for row in rows if "metadata" in row)}
               if payload["schema"] in (IMAGE_SCHEMA, *_DIALOGUE_SCHEMAS) else {}),
            **({"dialogue_turns": len(dialogue), "dialogue_sha256": _checksum({"dialogue": dialogue})}
               if dialogue is not None else {}),
            **({"dialogue_images": sum(len(row.get("images", ())) for row in dialogue)}
               if payload["schema"] == DIALOGUE_IMAGE_SCHEMA else {}),
            "messages": len(rows), "tool_results": sum(row["role"] == "tool" for row in rows)}


def _write_archive(path: Path, payload: dict) -> None:
    raw = _encode(payload) + b"\n"
    if len(raw) > MAX_BYTES:
        raise ValueError("Session archive exceeds 16 MiB")
    write_new_private_file(path, raw)


def _require_producer(client):
    if getattr(client, "supports_portable_session_imports", False) is not True:
        raise ValueError("This llmcore build lacks portable session imports")


async def export_archive(client, session_id: str, workspace: Path, output: Path, *, include_images=False,
                         parent: str | None = None) -> dict:
    from llmcore.exceptions import SessionNotFoundError

    from wairu.sessions.coding_archive import verify_archive_binding
    from wairu.sessions.coding_receipts import archived_binding
    from wairu.sessions.darwin_dialogue import read_dialogue
    from wairu.sessions.session_forks import validate_session_fork

    _require_producer(client)
    parent = parent or session_id
    if not _SESSION_ID.fullmatch(parent) or not _SESSION_ID.fullmatch(session_id):
        raise ValueError("Invalid source session ID")

    journal, root = default_journal(), str(workspace)
    if archive := await asyncio.to_thread(archived_binding, journal, root, parent, session_id, fallback=True):
        await verify_archive_binding(client, archive)
        session_id = archive["destination_session"]
    await validate_session_fork(journal, root, parent, client)
    await validate_portable_session(client, journal, root, parent)

    async def snapshot():
        return await asyncio.to_thread(read_dialogue, journal, root, parent, lite_session=session_id,
                                       limit=MAX_MESSAGES // 2 + 1, include_forks=True, require_idle=True,
                                       include_image_counts=include_images)

    settled = await snapshot()
    dialogue = None
    if any(row["engine"] == "darwin" for row in settled):
        images = {}
        if include_images and any(row["image_count"] for row in settled):
            from wairu.sessions.saved_dialogue_images import load_dialogue_images

            # Base64 alone needs four output bytes for every three source bytes.
            images = await asyncio.to_thread(load_dialogue_images, journal, root, settled, byte_limit=MAX_BYTES * 3 // 4)
        dialogue = _portable_dialogue(settled, images)
    try:
        chat = await client.export_session(session_id, format="dict", include_metadata=include_images,
                                           include_context_items=False)
    except SessionNotFoundError:
        if dialogue is None or any(row["engine"] == "lite" for row in dialogue):
            raise
        chat = {"llmcore_export_version": "1.0", "messages": []}
    if await snapshot() != settled:
        raise ValueError("The conversation changed during export. Retry once its turns settle.")
    return await asyncio.to_thread(_export_chat, chat, parent, workspace, output, include_images=include_images,
                                   dialogue=dialogue)


def _portable_dialogue(settled, images):
    return [
        {**{key: row[key] for key in ("engine", "prompt", "response")},
         **{key: _dialogue_time(row[key]) for key in ("asked_at", "answered_at")},
         **({"images": images[row["turn_id"]]} if row["turn_id"] in images else {})}
        for row in reversed(settled)
    ]


def _export_chat(chat, session_id, workspace, output, *, include_images, dialogue=None):
    rows = [_project_message(row, include_images=include_images) for row in chat["messages"] if row["role"] != "system"]
    if dialogue is not None:
        schema = DIALOGUE_IMAGE_SCHEMA if any("images" in row for row in dialogue) else MIXED_SCHEMA
    else:
        schema = IMAGE_SCHEMA if any("metadata" in row for row in rows) else SCHEMA
    payload = {
        "schema": schema,
        "source": {"session": session_id, "workspace_sha256": contract_digest({"workspace": str(workspace)})},
        "chat": {"llmcore_export_version": chat["llmcore_export_version"], "messages": rows},
    }
    if dialogue is not None:
        payload["dialogue"] = dialogue
    payload["sha256"] = _checksum(payload)
    _validate(payload)
    _write_archive(output, payload)
    return describe_archive(payload)


def export_redacted_archive(journal, workspace: str, parent: str, output: Path, *, redact_file: Path | None = None) -> dict:
    from wairu.repl.transcript import recorded_darwin_rows, recorded_turn_rows
    from wairu.sessions.darwin_dialogue import read_dialogue
    from wairu.sessions.session_history import recorded_display_turns
    from wairu.sessions.session_redaction import transcript_redactor

    if not _SESSION_ID.fullmatch(parent):
        raise ValueError("Invalid recorded conversation ID")
    clean = transcript_redactor(Path(workspace), redact_file)
    max_turns = MAX_MESSAGES // 2
    turns = recorded_display_turns(journal, workspace, parent, None, include_tool_texts=False, limit=max_turns + 1)
    own = {turn["turn_id"] for turn in turns}
    inherited = read_dialogue(journal, workspace, parent, limit=max_turns + 1, all_native_sessions=True,
                              include_darwin_diagnostics=True, include_forks=True)
    groups = [(turn["asked_at"], recorded_turn_rows(turn)) for turn in turns]
    groups.extend((turn["asked_at"], recorded_darwin_rows((turn,))) for turn in reversed(inherited)
                  if turn["turn_id"] not in own)
    if not groups:
        raise ValueError("No settled recorded transcript for this conversation in the current workspace")
    if len(groups) > max_turns or len(inherited) > max_turns:
        raise ValueError(f"Session archive must contain at most {MAX_MESSAGES:,} messages")
    groups.sort(key=lambda group: _dialogue_time(group[0]))
    rows = [
        {"role": row["role"], "content": clean(row["content"], assistant=row["role"] == "assistant"),
         "timestamp": _REDACTED_TIMESTAMP}
        for _, group in groups for row in group
    ]
    _validate_messages(rows)
    payload = {"schema": REDACTED_SCHEMA, "chat": {"llmcore_export_version": "1.0", "messages": rows}}
    payload["sha256"] = _checksum(payload)
    _write_archive(output, payload)
    return describe_archive(payload)


def _import_scope(client, journal, workspace):
    return {"workspace": str(workspace), "local_store": str(journal.path.resolve()), "llmcore_store": storage_binding(client)}


def _verify_imported_prefix(session, archive, dialogue=None):
    count = archive["messages"]
    prefix = [message for message in session.messages if message.role != "system"][:count]
    rows = [_project_message(message.model_dump(mode="json"),
                             include_images=archive["schema"] in (IMAGE_SCHEMA, *_DIALOGUE_SCHEMAS))
            for message in prefix]
    expected = {
        "schema": archive["schema"],
        "chat": {"llmcore_export_version": "1.0", "messages": rows},
        **({"source": archive["source"]} if "source" in archive else {}),
        **({"dialogue": dialogue} if archive["schema"] in _DIALOGUE_SCHEMAS else {}),
    }
    if session.metadata.get("wairu_imported_archive") != archive["sha256"] or _checksum(expected) != archive["sha256"]:
        raise ValueError("Reserved session no longer matches the imported history")


def read_portable_import_in(db, workspace, ident, *, through=None):
    try:
        stream = UUID(ident).hex
    except (ValueError, TypeError, AttributeError):
        return None
    owner = db.execute("SELECT workspace,parent FROM streams WHERE id=? AND category=?",
                       (stream, ARCHIVE_CATEGORY)).fetchone()
    if owner is None:
        return None
    if owner["workspace"] != workspace or owner["parent"] != ident:
        raise ValueError("Open this imported conversation from its recorded workspace")
    events = db.execute("SELECT kind,body FROM events WHERE stream=? AND (? IS NULL OR rowid<=?) LIMIT 2",
                        (stream, through, through)).fetchall()
    if not events and through is not None:
        return None
    if len(events) != 1 or events[0]["kind"] != ARCHIVE_IMPORTED:
        raise ValueError("Invalid portable conversation receipt")
    receipt = json.loads(events[0]["body"])
    required = {"session_id", "scope", "archive", "history", "title", "preview"}
    if not isinstance(receipt, dict) or not isinstance(archive := receipt.get("archive"), dict):
        raise ValueError("Invalid portable conversation receipt")
    mixed = archive.get("schema") in _DIALOGUE_SCHEMAS
    if mixed:
        required.add("dialogue")
    if not _fields(receipt, required) or receipt["session_id"] != ident:
        raise ValueError("Invalid portable conversation receipt")
    if mixed:
        dialogue = receipt["dialogue"]
        _validate_dialogue_rows(dialogue, include_images=archive["schema"] == DIALOGUE_IMAGE_SCHEMA, verify_images=False)
        if (archive.get("dialogue_turns") != len(dialogue)
                or archive.get("dialogue_sha256") != _checksum({"dialogue": dialogue})):
            raise ValueError("The imported dialogue differs from the portable archive receipt")
    return receipt


def read_portable_import(journal, workspace, ident):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            return read_portable_import_in(db, workspace, ident)
    except (FileNotFoundError, UninitializedJournal):
        return None


async def validate_portable_session(client, journal, workspace, ident):
    receipt = await asyncio.to_thread(read_portable_import, journal, workspace, ident)
    if receipt is None or client is None:
        return receipt
    from llmcore.exceptions import SessionNotFoundError

    if receipt["scope"] != _import_scope(client, journal, workspace):
        raise ValueError("Open this imported conversation with its original llmcore session store")
    try:
        session = await client.get_session(ident)
    except SessionNotFoundError as exc:
        raise ValueError("The imported history is missing from its original llmcore session store") from exc
    await asyncio.to_thread(_verify_imported_prefix, session, receipt["archive"], receipt.get("dialogue"))
    return receipt


def _import_display(payload):
    from wairu.repl.transcript import imported_history_rows

    history = imported_history_rows(payload["chat"]["messages"])
    dialogue = payload.get("dialogue", ())
    if dialogue:
        for exchange in dialogue:
            if exchange["engine"] == "darwin":
                history.extend((
                    {"role": "user", "content": exchange["prompt"], "timestamp": exchange["asked_at"]},
                    {"role": "assistant", "content": exchange["response"], "timestamp": exchange["answered_at"]},
                ))
        history.sort(key=lambda row: _dialogue_time(row["timestamp"]))
    title = next((row["content"][:500] for row in history if row["role"] == "user" and row["content"].strip()),
                 "Imported Wairu conversation")
    preview = next((row["content"][:900] for row in reversed(history) if row["role"] == "assistant"), "")
    return {"history": history, "title": title, "preview": preview}


async def import_archive(client, payload: dict, workspace: Path) -> dict:
    from llmcore.exceptions import SessionNotFoundError

    await asyncio.to_thread(_validate, payload)
    _require_producer(client)
    journal = default_journal()
    scope = _import_scope(client, journal, workspace)
    ident = str(uuid5(NAMESPACE_URL, _checksum({"schema": payload["schema"], "scope": scope, "archive": payload["sha256"]})))
    marker = {"wairu_imported_archive": payload["sha256"]}
    archive = describe_archive(payload)
    writer = JournalWriter(journal, str(workspace), ident, ARCHIVE_CATEGORY, ident)
    with writer.claim(wait_seconds=5):
        receipt = await asyncio.to_thread(read_portable_import, journal, str(workspace), ident)
        try:
            existing = await client.get_session(ident)
        except SessionNotFoundError:
            existing = None
        reused = existing is not None
        if existing is None:
            if receipt is not None:
                raise ValueError("The imported history is missing from its original llmcore session store")
            await client.import_session(payload["chat"], format="dict", destination_id=ident,
                                        destination_metadata=marker, new_name="Imported Wairu conversation")
            existing = await client.get_session(ident)
        dialogue = payload.get("dialogue")
        await asyncio.to_thread(_verify_imported_prefix, existing, archive, dialogue)
        if receipt is None:
            display = await asyncio.to_thread(_import_display, payload)
            await writer.record("import", ARCHIVE_IMPORTED, {
                "session_id": ident, "scope": scope, "archive": archive, **display,
                **({"dialogue": dialogue} if dialogue is not None else {}),
            })
        elif receipt["scope"] != scope or receipt["archive"] != archive or receipt.get("dialogue") != dialogue:
            raise ValueError("The archive does not match its imported conversation receipt")
    return {"session_id": ident, "reused": reused, **archive}
