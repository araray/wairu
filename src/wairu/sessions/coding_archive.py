"""Continue an interrupted local session from its verified pre-turn history."""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
from contextlib import asynccontextmanager
from uuid import uuid4

from wairu.sessions.coding_receipts import PROVIDER_NO_SEND_SOURCES, UnsettledTurn, history_receipt
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.process_jobs import TERMINAL_CONTROL_TOOLS
from wairu.sessions.swarm_history import content_digest
from wairu.sessions.trace_context import PUBLIC_TOOLS
from wairu.sessions.turn_cancellation import cancellation_requested_in

_EFFECT_PREVIEW = 12
_PROVED_PROVIDER_OUTCOMES = (*PROVIDER_NO_SEND_SOURCES, "rate_limit")


@asynccontextmanager
async def session_store_client(config_path, *, route=None, session_keys=None, grimoire_runtime=None):
    """Open the same session store as the live harness without starting model providers."""
    from llmcore.api import LLMCore

    from wairu.config import llmcore_config_path
    from wairu.credentials import llmcore_credential_options

    route = route or {}
    overrides = {
        **{f"llmcore.default_{key}": route[key] for key in ("provider", "model") if route.get(key)},
        "llmcore.provider_warm_up_enabled": False,
        "llmcore.embedding_warm_up_enabled": False,
    }
    startup = {}
    if getattr(LLMCore, "supports_optional_default_provider", False) is True:
        startup["require_default_provider"] = False
        if getattr(LLMCore, "supports_scoped_provider_startup", False) is True:
            startup["startup_providers"] = ()
    client = await LLMCore.create(
        config_file_path=llmcore_config_path(config_path),
        config_overrides=overrides,
        **llmcore_credential_options(LLMCore.create, session_keys=session_keys),
        **(grimoire_runtime.llmcore_options() if grimoire_runtime is not None else {}),
        **startup,
    )
    try:
        yield client
    finally:
        await client.close()


def storage_binding(client):
    settings = client.get_runtime_config("storage.session")
    if settings.get("path") == ":memory:":
        raise ValueError("Recorded history requires persistent llmcore session storage")
    return contract_digest(settings)


async def read_bound_saved_completion(client, binding, session_id):
    """Verify a saved reply against the request's pinned history and store."""
    from llmcore.exceptions import LLMCoreError, SessionInputChanged
    from llmcore.sessions import SessionInputPin

    lookup = getattr(client, "get_saved_chat_completion", None)
    if not callable(lookup):
        raise UnsettledTurn("contract_changed", "The unanswered step requires llmcore saved completion support")
    if binding.get("stream") and getattr(client, "supports_saved_text_streams", False) is not True:
        raise UnsettledTurn("contract_changed", "The unanswered step requires llmcore stream completion support")
    if binding.get("tool_stream") and not callable(getattr(client, "can_record_tool_stream", None)):
        raise UnsettledTurn("contract_changed", "The unanswered step requires llmcore native tool streaming")
    try:
        pin = SessionInputPin(**binding["session"])
        if session_id != pin.session_id or storage_binding(client) != binding["store"]:
            raise UnsettledTurn("history_changed", "The saved model reply belongs to a different session or store")
        reply = await lookup(pin, binding["key"])
        if reply is not None and bool(getattr(reply, "stream_finish_reason", None)) != bool(binding.get("stream")):
            raise UnsettledTurn("history_changed", "The saved model reply belongs to a different request mode")
        return reply
    except SessionInputChanged as exc:
        raise UnsettledTurn("history_changed", "The saved session differs from the input and the recorded attempt") from exc
    except UnsettledTurn:
        raise
    except (ValueError, LLMCoreError) as exc:
        raise UnsettledTurn("history_unavailable", "The saved model reply could not be checked") from exc


async def confirm_saved_completion_session(client, session_id, reply):
    """Read the same session head before committing its model step."""
    from llmcore.exceptions import LLMCoreError
    from llmcore.sessions import SessionInputPin

    try:
        session = await client.get_session(session_id)
    except LLMCoreError as exc:
        raise UnsettledTurn("history_unavailable", "The saved completion disappeared during recovery") from exc
    if reply.output_pin != SessionInputPin.from_session(session_id, session):
        raise UnsettledTurn("history_changed", "The saved model reply changed during recovery")
    return session


async def recover_bound_card_completion(client, turn, binding, guard, *, pool, verify_reply, adopt_if=None, settled_only=False):
    """Recover only the original card-priced charge for a pinned native request."""
    from llmcore.exceptions import LLMCoreError, SessionInputChanged
    from llmcore.sessions import SessionInputPin

    recover = getattr(client, "recover_card_native_completion", None)
    options = {}
    if adopt_if is not None:
        options["adopt_if"] = adopt_if
    if settled_only:
        options["settled_only"] = True
    if not callable(recover) or (options and not options.keys() <= inspect.signature(recover).parameters.keys()):
        return None
    key = binding["key"]
    attempts = pool.attempt_ids(key) if pool else [key]
    try:
        owner = turn.spend_owner_for_completion(key)
        if owner != guard.owner:
            guard = guard.ledger.bind(guard.budget, owner)
        return await recover(
            SessionInputPin(**binding["session"]), key, spend_guard=guard, attempts=attempts, verify_reply=verify_reply,
            **options,
        )
    except SessionInputChanged as exc:
        raise UnsettledTurn("history_changed", "The pending reply no longer matches the saved session") from exc
    except UnsettledTurn:
        raise
    except (OSError, ValueError, sqlite3.Error, LLMCoreError) as exc:
        raise UnsettledTurn("budget_unconfirmed", "The original native reply is awaiting a verified settlement") from exc


async def recover_settled_openrouter_completion(client, binding, route, guard, *, adopt_if, verify_reply):
    """Recover the original managed reply from an existing accounting receipt."""
    from llmcore.exceptions import LLMCoreError, SessionInputChanged
    from llmcore.providers.openrouter_spending import OpenRouterTextQuote
    from llmcore.sessions import SessionInputPin

    recover = getattr(client, "recover_openrouter_native_completion", None)
    if not callable(recover) or not {"settled_only", "adopt_if"} <= inspect.signature(recover).parameters.keys():
        return None

    def adopt_verified(reply):
        if not adopt_if(reply):
            return False
        verify_reply(reply)
        return True

    try:
        return await recover(
            SessionInputPin(**binding["session"]), binding["key"], spend_guard=guard,
            quote=OpenRouterTextQuote.from_record(route.openrouter_quote), destination_revision=route.destination_revision,
            settled_only=True, adopt_if=adopt_verified,
        )
    except SessionInputChanged as exc:
        raise UnsettledTurn("history_changed", "The pending reply no longer matches the saved session") from exc
    except UnsettledTurn:
        raise
    except (OSError, ValueError, sqlite3.Error, LLMCoreError) as exc:
        raise UnsettledTurn("budget_unconfirmed", "The original OpenRouter reply is awaiting a verified settlement") from exc


def saved_completion_spend(reply, key, turn, *, pool, route):
    """Bind a saved completion to the exact charge and admitted destination."""
    if reply is None:
        raise UnsettledTurn("budget_unconfirmed", "The saved reply lacks its expected spending and route proof")
    usage = reply.usage
    spend = {
        "attempt": reply.spend_attempt_id, "model": usage.reported_model,
        "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
    }
    if route and route.openrouter_quote:
        from llmcore.providers.openrouter_spending import OPENROUTER_MANAGED_BILLING

        proof = getattr(usage, "openrouter_spend", None) or {}
        billed = route.openrouter_quote.get("canonical_model")
        if (
            reply.spend_attempt_id != key or proof.get("attempt") != key
            or proof.get("charge_basis") != OPENROUTER_MANAGED_BILLING
            or proof.get("billed_model") != billed or usage.reported_model not in (route.model, billed or route.model)
            or (usage.adapter_provider, usage.configured_instance, usage.model, usage.destination_revision) != (
                route.provider, route.instance, route.model, route.destination_revision,
            )
            or not proof.get("openrouter_generation_sha256") or "reported_fee_usd" not in proof
        ):
            raise UnsettledTurn("budget_unconfirmed", "The saved reply lacks its managed OpenRouter charge")
        spend.update(model=route.model, generation_sha256=proof["openrouter_generation_sha256"],
                     reported_fee_usd=proof["reported_fee_usd"])
    elif pool:
        spend.update(provider=usage.adapter_provider, instance=usage.configured_instance)
        try:
            if reply.pool != pool.name:
                raise ValueError("The saved reply names a different pool")
            pool.require_spend(spend, key)
            if turn.reactive_context:
                turn.require_context_retry_member(spend, turn.provider_attempt["step"])
            if (revision := pool.offer(spend).get("destination_revision")) is not None and (
                getattr(usage, "destination_revision", None) != revision
            ):
                raise ValueError("The saved reply belongs to a different pool destination")
        except ValueError as exc:
            raise UnsettledTurn("budget_unconfirmed", str(exc)) from exc
    elif (
        route is None or reply.spend_attempt_id != key
        or (usage.adapter_provider, usage.configured_instance, usage.reported_model) != (
            route.provider, route.instance, route.model,
        )
        or (route.destination_revision is not None
            and getattr(usage, "destination_revision", None) != route.destination_revision)
    ):
        raise UnsettledTurn("budget_unconfirmed", "The saved reply lacks its expected spending and route proof")
    return spend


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


def _archive_outcomes(turn, db=None):
    pending = turn.pending_provider_retry
    step = pending["step"] if pending else turn.inflight
    source = None
    if pending:
        source = pending.get("source")
    elif step is not None:
        source = turn.provider_no_send_source(db)
    model_step = step
    # A newer request can stop before dispatch while an earlier one at the
    # same step still lacks an outcome.
    if source in _PROVED_PROVIDER_OUTCOMES and not any(
        retry["step"] == step and retry.get("source") not in _PROVED_PROVIDER_OUTCOMES
        for retry in turn.provider_retries.values()
    ):
        model_step = None
    not_sent = None
    if source in PROVIDER_NO_SEND_SOURCES:
        sequence = pending["attempt_sequence"] if pending else turn.provider_attempt["sequence"]
        not_sent = {"step": step, "attempt_sequence": sequence, "source": source}
    return {
        "unconfirmed": {
            "model_step": model_step,
            "effects": [
                {"step": effect["step"], "call_id": effect["call_id"], "digest": contract_digest(effect)}
                for key, effect in turn.effects.items() if key not in turn.results
            ],
            "session_hook": turn.session_hook == "session_hook.started",
        },
        **({"provider_not_sent": not_sent} if not_sent is not None else {}),
    }


def inspect_archive(turn):
    """Project archive coordinates and a bounded preview of unconfirmed effects."""
    if not turn.interactive or turn.closed is not None:
        return None
    reservation = turn.archive_request
    outcomes = reservation or _archive_outcomes(turn)
    unknown = outcomes["unconfirmed"]
    effects = []
    for effect in unknown["effects"][:_EFFECT_PREVIEW]:
        step, call_id = effect["step"], effect["call_id"]
        name = next((call["name"] for call in turn.steps.get(step, {}).get("calls", ()) if call["id"] == call_id), None)
        effects.append({"step": step, "sequence": turn.effect_sequences[turn.call_key(step, call_id)],
                        "tool": name if name in PUBLIC_TOOLS else "other"})
    return {
        "turn_id": turn.id, "through_seq": turn.tail,
        "reviewed_at": reservation["reviewed_at"] if reservation else turn.tail,
        "state": "archived" if turn.archived else "reserved" if reservation else "review",
        "message_count": reservation["message_count"] if reservation else turn.opened["history"]["count"],
        "unconfirmed": {"model_step": unknown["model_step"], "session_hook": unknown["session_hook"],
                        "effect_count": len(unknown["effects"]), "effects": effects},
        **({"provider_not_sent": outcomes["provider_not_sent"]} if "provider_not_sent" in outcomes else {}),
    }


def archive_provider_lines(proof, unconfirmed_step):
    if proof:
        boundary = {"capacity_queue": "waiting for capacity", "spend_ledger": "before spending admission",
                    "buffered_unsent": "connection setup or pool acquisition"}[proof["source"]]
        yield f"Model step {proof['step'] + 1} · request #{proof['attempt_sequence']} · unsent · {boundary}"
    if unconfirmed_step is not None:
        if proof and proof["step"] == unconfirmed_step:
            yield f"An earlier request for model step {unconfirmed_step + 1} remains unconfirmed."
        else:
            yield f"Unconfirmed model step {unconfirmed_step + 1}."


def describe_archive(review):
    count = review["message_count"]
    if review["state"] == "archived":
        lines = [f"Turn archived. The next prompt uses {count} verified pre-turn messages. Workspace effects stay in place."]
    elif review["state"] == "reserved":
        lines = [f"Archive reserved with {count} verified pre-turn messages. Finish it at the original review cursor."]
    else:
        lines = [f"Archive review · {count} recorded pre-turn messages. Workspace effects stay in place."]
    unknown = review["unconfirmed"]
    lines.extend(archive_provider_lines(review.get("provider_not_sent"), unknown["model_step"]))
    if unknown["session_hook"]:
        lines.append("Unconfirmed session hook.")
    for effect in unknown["effects"]:
        lines.append(f"Unconfirmed {effect['tool']} · step {effect['step'] + 1} · journal #{effect['sequence']}.")
    if any(effect["tool"] in TERMINAL_CONTROL_TOOLS for effect in unknown["effects"]):
        lines.append("Terminal input or signal may already have been delivered. Inspect the job before continuing.")
    if remaining := unknown["effect_count"] - len(unknown["effects"]):
        lines.append(f"{remaining} more unconfirmed effects remain in the turn journal.")
    return "\n".join(lines)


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
        # The producer records the store on supported attempts, even when the
        # pre-turn history is empty and the prefix alone proves no store identity.
        expected_store = (turn.initial_input or {}).get("store") or (
            (turn.provider_attempt or {}).get("completion") or {}
        ).get("store")
        if expected_store is not None and store != expected_store:
            raise ValueError("Archive this turn with its original llmcore session store")
        prefix = await _prefix(client, turn.opened)
        outcomes = await asyncio.to_thread(_archive_outcomes, turn)

        def check_archive(db):
            if not turn.cancelled and cancellation_requested_in(db, turn.workspace, turn.id):
                raise JournalConflict("A stop is queued. Resume the turn to complete cancellation.")
            if _archive_outcomes(turn, db) != outcomes:
                raise JournalConflict("Provider admission changed. Inspect the turn before archiving.")

        await turn.add(
            "archive.requested", "",
            before_insert=check_archive,
            turn_id=turn.id, parent_session=turn.parent, reviewed_at=cursor,
            source_session=turn.opened["llmcore_session_id"], destination_session=str(uuid4()),
            message_count=len(prefix), prefix_digest=content_digest(prefix), storage=store,
            **outcomes,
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


async def archive_turn(turn, cursor, config_path, *, client=None, session_keys=None):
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
            if client is not None:
                return await complete_archive(turn, cursor, client)
            async with session_store_client(config_path, route=turn.opened, session_keys=session_keys) as store:
                return await complete_archive(turn, cursor, store)
        except LLMCoreError as exc:
            raise ValueError("Could not complete the archive in the configured llmcore store") from exc
