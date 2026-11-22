"""Continue an interrupted local session from its verified pre-turn history."""

from __future__ import annotations

import asyncio
import inspect
from uuid import uuid4

from wairu.sessions.coding_receipts import history_receipt
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_history import content_digest


def storage_binding(client):
    settings = client.get_runtime_config("storage.session")
    if settings.get("path") == ":memory:":
        raise ValueError("Recorded history requires persistent llmcore session storage")
    return contract_digest(settings)


async def _history(client, session_id):
    from llmcore.exceptions import SessionNotFoundError

    try:
        return await client.get_session(session_id)
    except SessionNotFoundError:
        return None


async def _prefix(client, opening):
    source = await _history(client, opening["llmcore_session_id"])
    return verified_prefix(source.messages if source else [], opening)


def verified_prefix(messages, opening):
    from llmcore.context.messages import sanitize_tool_message_pairs

    expected = opening["history"]
    prefix = messages[:expected["count"]]
    archive_digest = opening.get("archive_history_digest")
    if archive_digest is not None:
        verified = history_receipt(prefix, exclude_tokens=True) == {
            "count": expected["count"], "digest": archive_digest,
        }
    else:
        verified = _legacy_prefix_matches(prefix, expected)
    if not verified:
        raise ValueError("The recorded pre-turn history is unavailable or has changed")
    if sanitize_tool_message_pairs(prefix) != prefix:
        raise ValueError("The recorded pre-turn history contains incomplete tool pairs")
    if sorted(prefix, key=lambda message: message.timestamp) != prefix:
        raise ValueError("The recorded pre-turn history is out of order")
    return prefix


def _legacy_prefix_matches(prefix, expected):
    if history_receipt(prefix) == expected:
        return True
    # Older recordings hash the token cache. A saved reply and its preceding
    # input often acquire counts on the next send. Verify the original bytes
    # with these counts unset as they were when the receipt could have been made.
    for count in {1, 2, len(prefix)}:
        if 0 < count <= len(prefix):
            candidate = [
                *prefix[:-count],
                *(m.model_copy(update={"tokens": None}) for m in prefix[-count:]),
            ]
            if history_receipt(candidate) == expected:
                return True
    return False


def _unconfirmed(turn):
    model_step = turn.inflight
    if pending := turn.pending_provider_retry:
        model_step = pending["step"]
    return {
        "model_step": model_step,
        "effects": [
            {"step": effect["step"], "call_id": effect["call_id"], "digest": contract_digest(effect)}
            for key, effect in turn.effects.items() if key not in turn.results
        ],
        "session_hook": turn.session_hook == "session_hook.started",
    }


async def verify_archive_binding(client, archive, *, before_binding=False):
    """Check a reserved copy before publishing it, or its prefix when attaching later."""
    from llmcore.exceptions import LLMCoreError

    try:
        if client is None or storage_binding(client) != archive["storage"]:
            raise ValueError("Open the archived conversation with the original llmcore session store")
        child = await _history(client, archive["destination_session"])
    except LLMCoreError as exc:
        raise ValueError("Could not read the archived conversation in the original llmcore store") from exc
    count = archive["message_count"]
    if not count and child is None:
        return
    if before_binding and not count:
        raise ValueError("Reserved fresh session already exists")
    if (
        child is None
        or len(child.messages) < count
        or content_digest(child.messages[:count]) != archive["prefix_digest"]
        or (count and (
            child.metadata.get("wairu_archived_turn") != archive["turn_id"]
            or child.metadata.get("forked_from") != archive["source_session"]
        ))
        or (before_binding and (len(child.messages) != count or child.context_items))
    ):
        raise ValueError("The reserved conversation does not match the verified prefix")


async def _archive(turn, cursor, client):
    store = storage_binding(client)
    if (turn.opened["history"]["count"]
            and "destination_id" not in inspect.signature(client.fork_session).parameters):
        raise ValueError("This llmcore build lacks recovery forks with a reserved destination")
    prefix = None
    if turn.archive_request is None:
        prefix = await _prefix(client, turn.opened)
        await turn.add(
            "archive.requested", "",
            turn_id=turn.id, parent_session=turn.parent, reviewed_at=cursor,
            source_session=turn.opened["llmcore_session_id"], destination_session=str(uuid4()),
            message_count=len(prefix), prefix_digest=content_digest(prefix), storage=store,
            unconfirmed=_unconfirmed(turn),
        )
    archive = turn.archive_request
    if archive["storage"] != store:
        raise ValueError("Retry the archive with the original llmcore session store")
    if archive["message_count"] and await _history(client, archive["destination_session"]) is None:
        if prefix is None:
            prefix = await _prefix(client, turn.opened)
        await client.fork_session(
            archive["source_session"],
            destination_id=archive["destination_session"],
            new_name=f"Wairu recovery {turn.id}",
            message_ids=[message.id for message in prefix],
            include_context_items=False,
            metadata={"wairu_archived_turn": turn.id},
        )
    await verify_archive_binding(client, archive, before_binding=True)
    await turn.add("turn.archived", "", **archive)
    return turn.archived


async def complete_archive(turn, cursor, client):
    """Finish the storage operation while its caller holds the recorded turn lease."""
    operation = asyncio.create_task(_archive(turn, cursor, client))
    try:
        return await asyncio.shield(operation)
    except asyncio.CancelledError:
        await operation
        raise


async def archive_turn(turn, cursor, config_path):
    from llmcore.api import LLMCore
    from llmcore.exceptions import LLMCoreError

    with turn.claim():
        await asyncio.to_thread(turn.load)
        if not turn.interactive or turn.opened["parent_session"] != turn.parent:
            raise ValueError("This turn belongs to a different interactive session")
        if turn.closed is not None:
            raise JournalConflict("This turn already settled")
        reviewed = turn.archive_request["reviewed_at"] if turn.archive_request else turn.tail
        if cursor != reviewed:
            raise JournalConflict(f"Stale archive cursor. Expected {reviewed}.")
        if turn.archived is not None:
            return turn.archived

        try:
            client = await LLMCore.create(
                config_file_path=str(config_path) if config_path else None,
                config_overrides={
                    f"llmcore.default_{key}": turn.opened[key]
                    for key in ("provider", "model") if turn.opened.get(key)
                } or None,
            )
            try:
                return await complete_archive(turn, cursor, client)
            finally:
                await client.close()
        except LLMCoreError as exc:
            raise ValueError("Could not complete the archive in the configured llmcore store") from exc
