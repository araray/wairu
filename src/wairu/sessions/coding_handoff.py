"""Owner-reviewed, preparation-only handoffs for recorded interactive turns."""

from __future__ import annotations

import asyncio
import inspect
import json
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.coding_archive import storage_binding, verified_prefix
from wairu.sessions.coding_receipts import _archive_binding, _pending_interactive
from wairu.sessions.journal import JournalConflict, JournalWriter, contract_digest

CATEGORY = "coding-context"
KIND = "context.compacted"
POLICY = 1
DEFAULT_KEEP_RECENT = 8


def supports_handoff(client):
    methods = (getattr(client, "chat", None), getattr(client, "chat_with_usage", None))
    try:
        return all(
            "history_handoff" in inspect.signature(method).parameters
            for method in methods if method is not None
        ) and methods[0] is not None
    except (TypeError, ValueError):
        return False


def handoff_stream(workspace, parent, session_id):
    scope = json.dumps([CATEGORY, workspace, parent, session_id], ensure_ascii=False)
    return uuid5(NAMESPACE_URL, scope).hex


def _event(db, workspace, parent, session_id, *, sequence=None, proposal=None):
    stream = handoff_stream(workspace, parent, session_id)
    statement = """
        SELECT e.seq, e.body FROM streams s JOIN events e ON s.id=e.stream
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
    """
    params = [stream, workspace, parent, CATEGORY, KIND]
    if sequence is not None:
        statement += " AND e.seq=?"
        params.append(sequence)
    if proposal is not None:
        statement += " AND e.command=?"
        params.append(f"handoff/{proposal}")
    row = db.execute(statement + " ORDER BY e.seq DESC LIMIT 1", params).fetchone()
    return (row["seq"], json.loads(row["body"])) if row else (0, None)


def handoff_pin(db, workspace, parent, session_id):
    seq, body = _event(db, workspace, parent, session_id)
    return {"sequence": seq, "proposal": contract_digest(body)} if body is not None else None


def _review_state(db, turn):
    source_session = turn.opened["llmcore_session_id"]
    if pending := _pending_interactive(db, turn.workspace, turn.parent):
        raise JournalConflict(f"Settle or archive the pending turn {pending} before preparing a handoff")
    archive = _archive_binding(db, turn.workspace, turn.parent, source_session)
    if archive and archive["destination_session"] != source_session:
        raise JournalConflict("The conversation was archived. Use a closed turn in the current conversation.")
    closed = db.execute(
        """SELECT s.id, s.tail FROM streams s JOIN events e ON s.id=e.stream
           WHERE s.workspace=? AND s.parent=? AND s.category='coding' AND e.kind='turn.closed'
           ORDER BY e.rowid DESC LIMIT 1""",
        (turn.workspace, turn.parent),
    ).fetchone()
    if closed is None or (closed["id"], closed["tail"]) != (turn.id, turn.tail):
        raise JournalConflict("Use the latest closed turn in the recorded conversation")
    return _event(db, turn.workspace, turn.parent, source_session)


def _literal_extract(sources, byte_limit):
    lines = [
        "Handoff from settled conversation history.",
        "Each JSON line quotes a saved message by occurrence. Some assistant and tool text is abbreviated.",
    ]
    remaining = byte_limit - len("\n".join(lines).encode())
    for message in sources:
        content = message.content
        if message.role == "user" and len(content) > remaining:
            raise ValueError("The extract exceeds the handoff limit. Keep more recent messages.")
        quote = {"source": message.id, "role": message.role}
        if message.role != "user" and len(content) > 768:
            quote.update(head=content[:256], tail=content[-512:], omitted_chars=len(content) - 768)
        else:
            quote["text"] = content
        line = json.dumps(quote, ensure_ascii=False, separators=(",", ":"))
        remaining -= 1 + len(line.encode())
        if remaining < 0:
            raise ValueError("The extract exceeds the handoff limit. Keep more recent messages.")
        lines.append(line)
    return "\n".join(lines)


def _select_sources(messages, keep_recent):
    from llmcore.context.messages import tool_exchange_spans

    # Skip initial authority. Stop once the cut reaches any later authority or
    # media, including media attached to a member of a native tool exchange.
    text_roles = {"user", "assistant", "tool"}
    start = next((i for i, message in enumerate(messages) if message.role in text_roles), len(messages))
    end = start
    for first, last in tool_exchange_spans(messages):
        if first < start:
            continue
        if last > len(messages) - keep_recent or any(
            message.role not in text_roles or any(
                key.startswith("inline_") or key in {"content_parts", "attachments"}
                for key in message.metadata
            )
            for message in messages[first:last]
        ):
            break
        end = last
    return messages[start:end], len(messages) - end


async def _propose(client, turn, keep_recent, head, previous):
    from llmcore.context import HistoryHandoff, history_handoff_digest
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff
    from llmcore.context.messages import sanitize_tool_message_pairs
    from llmcore.models import Message, Role
    from llmcore.tokens import LocalMessageCounter

    source = turn.opened["llmcore_session_id"]
    session = await client.get_session(source)
    messages = session.messages
    if (
        not messages or sanitize_tool_message_pairs(messages) != messages
        or (turn.steps and (
            messages[-1].role != Role.ASSISTANT
            or messages[-1].content != turn.steps[max(turn.steps)]["text"]
        ))
    ):
        raise ValueError("The saved history does not end at the reviewed settled turn")
    # Verify the historical prefix against the receipt rather than relying on
    # a matching session ID in the configured store.
    verified_prefix(messages, turn.opened)
    covered, retained = _select_sources(messages, keep_recent)
    if not covered:
        raise ValueError("No settled text precedes the retained history")
    ids = tuple(message.id for message in covered)
    if previous is not None:
        old = previous["source_ids"]
        if len(ids) <= len(old) or list(ids[:len(old)]) != old:
            raise ValueError("A new handoff must extend the previously reviewed cut")
        resolve_history_handoff(session, _handoff(previous))
    handoff = HistoryHandoff(ids, history_handoff_digest(covered), _literal_extract(covered, MAX_HANDOFF_BYTES))
    resolve_history_handoff(session, handoff)
    counter = LocalMessageCounter()
    original = await counter.count_message_tokens(covered)
    replacement = await counter.count_message_tokens([Message(role=Role.ASSISTANT, content=handoff.text)])
    if replacement >= original:
        raise ValueError("This handoff would not reduce the local token estimate")
    return {
        "policy": POLICY, "source_turn": turn.id, "through_seq": turn.tail, "source_session": source,
        "storage": storage_binding(client), "previous": contract_digest(previous) if previous else None,
        "previous_sequence": head, "reviewed_history": history_handoff_digest(messages),
        "source_ids": list(ids), "source_digest": handoff.source_digest, "text": handoff.text,
        "keep_recent": keep_recent, "retained_messages": retained,
        "estimate": {"method": "local", "source_tokens": original, "handoff_tokens": replacement},
    }


def _handoff(body):
    from llmcore.context import HistoryHandoff

    return HistoryHandoff(tuple(body["source_ids"]), body["source_digest"], body["text"])


async def _review(client, turn, keep_recent, commit):
    if not supports_handoff(client):
        raise ValueError("Update llmcore to a build that accepts a verified history handoff")
    journal, workspace, parent = turn.journal, turn.workspace, turn.parent
    session_id = turn.opened["llmcore_session_id"]
    with journal.transaction() as db:
        db.execute("BEGIN")
        if commit:
            seq, existing = _event(db, workspace, parent, session_id, proposal=commit)
            if existing is not None and existing["source_turn"] == turn.id and existing["keep_recent"] == keep_recent:
                if existing["storage"] != storage_binding(client):
                    raise JournalConflict("The reviewed llmcore session store changed")
                return {"sequence": seq, "proposal": commit, **existing}
        head, previous = _review_state(db, turn)
    body = await _propose(client, turn, keep_recent, head, previous)
    proposal = contract_digest(body)
    if not commit:
        return {"proposal": proposal, **body}
    if commit != proposal:
        raise JournalConflict("Stale handoff preview. Review the current conversation again.")
    if body["storage"] != storage_binding(client):
        raise JournalConflict("The reviewed llmcore session store changed")

    def check(db):
        if _review_state(db, turn)[0] != head:
            raise JournalConflict("Stale handoff preview. Review the current conversation again.")

    writer = JournalWriter(journal, workspace, parent, CATEGORY, handoff_stream(workspace, parent, session_id))
    writer.tail = head
    await writer.record(f"handoff/{proposal}", KIND, body, before_insert=check)
    return {"sequence": writer.tail, "proposal": proposal, **body}


async def review_handoff(turn, keep_recent, commit, config_path):
    from llmcore.api import LLMCore
    from llmcore.exceptions import LLMCoreError

    await asyncio.to_thread(turn.load)
    if (
        not turn.interactive or turn.parent != turn.opened["parent_session"]
        or not turn.closed or turn.archived or turn.inflight is not None
        or turn.closed.get("session_id") != turn.opened["llmcore_session_id"]
    ):
        raise ValueError("Select a closed recorded interactive turn in the named parent session")
    try:
        client = await LLMCore.create(
            config_file_path=str(config_path) if config_path else None,
            config_overrides={
                f"llmcore.default_{key}": turn.opened[key]
                for key in ("provider", "model") if turn.opened.get(key)
            } or None,
        )
        try:
            return await _review(client, turn, keep_recent, commit)
        finally:
            await client.close()
    except LLMCoreError as exc:
        raise ValueError("Could not verify the handoff in the configured llmcore store") from exc
