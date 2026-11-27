"""Create and recover a local branch at a verified settled conversation boundary."""

from __future__ import annotations

import asyncio
import inspect
import json
from uuid import NAMESPACE_URL, UUID, uuid5

from wairu.sessions.coding_archive import storage_binding, verified_prefix
from wairu.sessions.coding_receipts import CodingReceipts, history_receipt
from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.journal import JournalWriter, UninitializedJournal, contract_digest
from wairu.sessions.swarm_history import content_digest
from wairu.sessions.tool_outcomes import TOOL_SYNTHESIS_EMPTY

FORK_CATEGORY = "session-fork"


def _require_local_instructions(client):
    if getattr(client, "supports_portable_session_imports", False) is not True:
        raise ValueError("This llmcore build cannot open history with new local system instructions")


def _check_answer(messages, minimum, text, assistant_id=None):
    from llmcore.context.messages import sanitize_tool_message_pairs

    if len(messages) <= minimum:
        raise ValueError("The saved fork boundary has no settled reply")
    answer = messages[-1]
    if (
        answer.role != "assistant" or answer.tool_calls or answer.content != text
        or (assistant_id is not None and assistant_id != answer.id)
        or sanitize_tool_message_pairs(messages) != messages
        or any(a.timestamp > b.timestamp for a, b in zip(messages, messages[1:]))
    ):
        raise ValueError("The saved fork boundary does not match a complete native reply")


async def capture_fork_boundary(client, opened, session_id, assistant_id, text, *, session=None) -> dict | None:
    """Pin the call-local final assistant while it still heads the session."""
    from llmcore.exceptions import LLMCoreError

    if (not isinstance(assistant_id, str) or not 1 <= len(assistant_id) <= 160 or not assistant_id.isprintable()
            or not callable(getattr(client, "get_runtime_config", None))
            or not callable(getattr(client, "get_session", None))):
        return None
    try:
        session = session if session is not None else await client.get_session(session_id)
        storage = storage_binding(client)
        _check_answer(session.messages, opened["history"]["count"], text, assistant_id)
        verified_prefix(session.messages, opened)
    except (LLMCoreError, OSError, ValueError):
        return None
    return {**history_receipt(session.messages, exclude_tokens=True), "assistant_id": assistant_id, "storage": storage}


def _following_opening(turn):
    with turn.journal.transaction() as db:
        row = db.execute(f"""
            SELECT opening.body FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
              AND opening.rowid>(SELECT e.rowid FROM events e WHERE e.stream=? AND e.kind='turn.closed')
            ORDER BY opening.rowid LIMIT 1
        """, (turn.workspace, turn.opened["parent_session"], turn.id)).fetchone()
    return json.loads(row["body"]) if row else None


async def _legacy_boundary(client, turn, session, step):
    from llmcore.exceptions import LLMCoreError

    messages = session.messages
    minimum = turn.opened["history"]["count"]
    completion = (turn.provider_attempt or {}).get("completion")
    following = await asyncio.to_thread(_following_opening, turn)
    if following is not None and following.get("llmcore_session_id") == session.id:
        prefix = verified_prefix(messages, following)
        _check_answer(prefix, minimum, step["text"], step.get("assistant_id"))
        if completion is not None:
            # The next admission verifies the whole prefix. The original native
            # completion key identifies its final reply even if text is repeated.
            marker = prefix[-1].metadata.get("llmcore_saved_completion")
            if (not isinstance(marker, dict) or marker.get("key") != completion["key"]
                    or marker.get("input_digest") != completion["session"].get("digest")):
                raise ValueError("The next admission does not end at this turn's saved reply")
        elif not step.get("assistant_id") and any(
            message.role == "assistant" and message.content == step["text"] for message in prefix[minimum:-1]
        ):
            raise ValueError("This older turn has more than one matching reply")
        return prefix

    lookup = getattr(client, "get_saved_chat_completion", None)
    if completion is not None and callable(lookup):
        from llmcore.sessions import SessionInputPin

        try:
            pin = SessionInputPin(**completion["session"])
            saved = await lookup(pin, completion["key"])
        except (LLMCoreError, ValueError):
            saved = None
        if saved and saved.output_pin == SessionInputPin.from_session(session.id, session):
            _check_answer(messages, minimum, step["text"], saved.assistant.id)
            return messages
    raise ValueError("This older turn has no verifiable settled history boundary")


async def _source_prefix(client, turn, storage):
    if not turn.steps:
        raise ValueError("This turn has no saved model reply to fork")
    step = turn.steps[max(turn.steps)]
    if step["calls"] or step.get("tool_round_rejected") or (turn.closed or {}).get("tool_stop") == TOOL_SYNTHESIS_EMPTY:
        raise ValueError("The recorded turn did not settle a complete assistant reply")
    boundary = step.get("fork_boundary")
    attempt = (turn.provider_attempt or {}).get("completion") or turn.initial_input or {}
    if any(known and known != storage for known in (attempt.get("store"), (boundary or {}).get("storage"))):
        raise ValueError("Open the source turn with its original llmcore session store")
    session = await client.get_session(turn.opened["llmcore_session_id"])
    verified_prefix(session.messages, turn.opened)
    if boundary is None:
        return await _legacy_boundary(client, turn, session, step)
    prefix = session.messages[:boundary["count"]]
    if history_receipt(prefix, exclude_tokens=True) != {"count": boundary["count"], "digest": boundary["digest"]}:
        raise ValueError("The recorded fork boundary has changed")
    _check_answer(prefix, turn.opened["history"]["count"], step["text"], boundary["assistant_id"])
    return prefix


def _read_branch(journal, workspace, ident):
    try:
        stream = UUID(ident).hex
    except (ValueError, TypeError, AttributeError):
        return None, False
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            owner = db.execute("SELECT workspace,parent FROM streams WHERE id=? AND category=?",
                               (stream, FORK_CATEGORY)).fetchone()
            if owner is None:
                return None, False
            if owner["workspace"] != workspace or owner["parent"] != ident:
                raise ValueError("Open this fork from its recorded workspace")
            events = list(journal.replay_in(db, workspace, FORK_CATEGORY, stream))
    except (FileNotFoundError, UninitializedJournal):
        return None, False
    if [row["kind"] for row in events] not in (["fork.reserved"], ["fork.reserved", "fork.completed"]):
        raise ValueError("Invalid recorded session fork")
    binding = events[0]["body"]
    if binding.get("session_id") != ident or (len(events) == 2 and events[1]["body"] != binding):
        raise ValueError("Invalid recorded session fork binding")
    return binding, len(events) == 2


async def _verify_child(client, binding, *, allow_appended):
    from llmcore.exceptions import LLMCoreError

    if client is None:
        raise ValueError("The configured llmcore session store is unavailable")
    if storage_binding(client) != binding["storage"]:
        raise ValueError("Open this fork with its original llmcore session store")
    _require_local_instructions(client)
    try:
        child = await client.get_session(binding["session_id"])
    except LLMCoreError as exc:
        raise ValueError("The saved fork is unavailable in its original session store") from exc
    history = [message for message in child.messages if message.role != "system"]
    count = binding["messages"]
    if (
        child.metadata.get("wairu_conversation_fork") != contract_digest(binding)
        or child.metadata.get("forked_from") != binding["source_session"]
        or len(history) < count or content_digest(history[:count]) != binding["digest"]
        or (not allow_appended and (len(child.messages) != count or child.context_items))
    ):
        raise ValueError("The saved fork does not match its recorded history")


async def validate_session_fork(journal, workspace, session_id, client):
    binding, completed = await asyncio.to_thread(_read_branch, journal, workspace, session_id)
    if binding is None:
        return False
    if not completed:
        raise ValueError("The fork is still reserved. Repeat the original fork command.")
    await _verify_child(client, binding, allow_appended=True)
    return True


def read_rewind_guard(journal, workspace, session_id):
    binding, _ = _read_branch(journal, workspace, session_id)
    guard = (binding or {}).get("rewind_guard")
    if guard is not None and (
        not isinstance(guard, dict) or set(guard) != {"budget", "pool"}
        or not isinstance(guard["budget"], str) or not guard["budget"]
        or (guard["pool"] is not None and (not isinstance(guard["pool"], str) or not guard["pool"]))
    ):
        raise ValueError("Invalid recorded spending guard")
    return guard


async def fork_conversation(client, journal, workspace, turn_id, name=None, *,
                            source_parent=None, rewind_id: UUID | None = None, rewind_guard=None) -> dict:
    """Reuse one durable reservation for the source turn and chosen fork name."""
    from llmcore.exceptions import SessionNotFoundError

    turn = CodingReceipts(journal, workspace, turn_id)
    await asyncio.to_thread(turn.load)
    if not turn.interactive or not turn.closed or turn.archived:
        raise ValueError("Choose a settled interactive turn in this workspace")
    parent = turn.opened["parent_session"]
    if source_parent is not None and parent != source_parent:
        raise ValueError("Choose a settled turn from the current conversation")
    name = f"Fork of {parent} · {turn.id[:8]}" if name is None else name.strip()
    if not 1 <= len(name) <= 160 or not name.isprintable():
        raise ValueError("Fork names must contain 1 to 160 printable characters")
    fork = getattr(client, "fork_session", None)
    if fork is None or "destination_id" not in inspect.signature(fork).parameters:
        raise ValueError("This llmcore build lacks reserved conversation forks")
    _require_local_instructions(client)
    storage = storage_binding(client)
    identity = {
        "kind": FORK_CATEGORY, "journal": str(journal.path.resolve()), "workspace": workspace,
        "turn": turn.id, "name": name,
    }
    if rewind_id is not None:
        identity["rewind"] = str(rewind_id)
    ident = str(uuid5(NAMESPACE_URL, contract_digest(identity)))
    writer = JournalWriter(journal, workspace, ident, FORK_CATEGORY, ident)
    with writer.claim(wait_seconds=2):
        binding, published = await asyncio.to_thread(_read_branch, journal, workspace, ident)
        if binding is not None and binding["storage"] != storage:
            raise ValueError("Repeat the fork with its original llmcore session store")
        if binding is not None and binding.get("rewind_guard") != rewind_guard:
            raise ValueError("Repeat the rewind under its original spending guard")
        if published:
            await _verify_child(client, binding, allow_appended=rewind_id is None)
            return {**binding, "reused": True}

        prefix = None
        if binding is None:
            prefix = await _source_prefix(client, turn, storage)
            copied = [message for message in prefix if message.role != "system"]
            binding = {
                "version": 1, "session_id": ident, "name": name, "source_parent": parent,
                "source_turn": turn.id, "source_session": turn.opened["llmcore_session_id"], "storage": storage,
                "source": history_receipt(prefix, exclude_tokens=True),
                "messages": len(copied), "digest": content_digest(copied),
            }
            if rewind_guard is not None:
                binding["rewind_guard"] = rewind_guard
            await writer.record("reserve", "fork.reserved", binding)
        else:
            writer.tail = 1
        try:
            await client.get_session(ident)
        except SessionNotFoundError:
            if prefix is None:
                prefix = await _source_prefix(client, turn, storage)
                if history_receipt(prefix, exclude_tokens=True) != binding["source"]:
                    raise ValueError("The reserved source history has changed")
            copy = asyncio.create_task(fork(
                binding["source_session"], destination_id=ident, new_name=name,
                message_ids=[message.id for message in prefix], include_context_items=False, system_message="",
                metadata={"wairu_conversation_fork": contract_digest(binding)},
            ))
            # The driver's atomic save can still be running in a thread.
            # Keep the destination lease until that save has finished.
            cancelled = False
            while not copy.done():
                try:
                    await asyncio.shield(copy)
                except asyncio.CancelledError:
                    cancelled = True
            copy.result()
            if cancelled:
                raise asyncio.CancelledError
        await _verify_child(client, binding, allow_appended=False)
        await writer.record("publish", "fork.completed", binding)
        return {**binding, "reused": False}
