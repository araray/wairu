"""Compact settled headless history before a subsequent native request."""

import asyncio
import re

HEADLESS_COMPACTION_EVENT = "context.headless_compacted"
_DIGEST = re.compile(r"[0-9a-f]{64}")


def headless_compaction_policy(settings):
    if not isinstance(settings, dict) or "headless_threshold_tokens" not in settings:
        return None
    from wairu.sessions.coding_handoff import DEFAULT_KEEP_RECENT

    policy = {"threshold_tokens": settings["headless_threshold_tokens"],
              "keep_recent": settings.get("keep_recent", DEFAULT_KEEP_RECENT)}
    if not valid_headless_compaction_policy(policy):
        raise ValueError("Headless compaction needs a positive token threshold and a positive keep_recent")
    return policy


def valid_headless_compaction_policy(policy):
    return (isinstance(policy, dict) and policy.keys() == {"threshold_tokens", "keep_recent"}
            and all(type(value) is int and 0 < value < 2**53 for value in policy.values()))


def valid_headless_cut(body, policy, previous):
    fields = {"step", "store", "source_ids", "source_digest", "text", "outcome", "watermark_tokens",
              "before_tokens", "after_tokens"}
    if body.keys() != fields or body["outcome"] != "compacted":
        return False
    before, after, watermark = (body[key] for key in ("before_tokens", "after_tokens", "watermark_tokens"))
    ids, digest, text, store = (body[key] for key in ("source_ids", "source_digest", "text", "store"))
    old = previous["source_ids"] if previous else []
    return (
        all(type(value) is int for value in (before, after, watermark))
        and watermark == policy["threshold_tokens"] <= before < 2**53 and 0 < after < before
        and isinstance(ids, list) and len(old) < len(ids)
        and all(isinstance(ident, str) and ident for ident in ids) and len(set(ids)) == len(ids)
        and ids[:len(old)] == old
        and isinstance(digest, str) and digest.startswith("sha256:") and _DIGEST.fullmatch(digest[7:]) is not None
        and isinstance(store, str) and _DIGEST.fullmatch(store) is not None and (not previous or store == previous["store"])
        and isinstance(text, str) and 0 < len(text.encode()) <= 65_536 and bool(text.strip())
    )


async def headless_compaction_options(client, receipts, step, request, options):
    """Bind a compacted prefix to this and later requests without rewriting saved history."""
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.coding_archive import storage_binding
    from wairu.sessions.coding_handoff import _handoff
    from wairu.sessions.coding_receipts import UnsettledTurn, history_receipt

    if not step:
        return options
    current = receipts.headless_cut
    store = storage_binding(client)
    if current and current["store"] != store:
        raise UnsettledTurn("handoff_changed", "The headless compaction session store changed")
    if (
        options.get("required_tool_result_ids") and not receipts.context_retry
        and (receipts.provider_attempt or {}).get("step", -1) < step
        and (current is None or current["step"] < step)
    ):
        try:
            session = await client.get_session(receipts.opened["llmcore_session_id"])
        except LLMCoreError as exc:
            raise UnsettledTurn("history_unavailable", "Could not read settled headless history for compaction") from exc
        if history_receipt(session.messages)["digest"] != receipts.steps[step - 1]["history"]:
            raise UnsettledTurn("history_changed", "The settled headless history changed before compaction")
        cut = await _prepare_cut(session, receipts.opened["headless_compaction"], current,
                                 receipts.opened["prompt"], request, options)
        if cut is not None:
            await receipts.add(HEADLESS_COMPACTION_EVENT, str(step), step=step, store=store, **cut)
            current = receipts.headless_cut
    return {**options, "history_handoff": _handoff(current)} if current else options


async def _prepare_cut(session, policy, current, task, request, options):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, history_handoff_digest, resolve_history_handoff
    from llmcore.exceptions import ContextError
    from llmcore.models import Message, Role
    from llmcore.tokens import LocalMessageCounter

    from wairu.sessions.coding_handoff import _handoff, _literal_extract, _select_sources
    from wairu.sessions.coding_receipts import UnsettledTurn

    messages = session.messages
    # Leave the original task, its attachments, and the latest assistant request in place.
    start = next((index + 1 for index, msg in enumerate(messages) if msg.role == Role.USER and msg.content == task),
                 len(messages))
    covered, _, _ = _select_sources(messages[start:-1], policy["keep_recent"] - 1)
    ids = [message.id for message in covered]
    old = current["source_ids"] if current else []
    if len(ids) <= len(old) or ids[:len(old)] != old:
        return None
    projected = messages
    if current:
        try:
            previous = resolve_history_handoff(session, _handoff(current))
        except ContextError as exc:
            raise UnsettledTurn("handoff_changed", "The recorded headless compaction no longer matches the session") from exc
        projected = [*messages[:previous.start], previous.message, *messages[previous.end:]]
    # The assistant declaration in extras repeats the last saved assistant message.
    feedback = options["extra_messages"][1:]
    guidance = options.get("request_guidance")
    query = Message(role=Role.USER, content=f"{guidance}\n\n{request}" if guidance else request)
    counter = LocalMessageCounter()
    before = await counter.count_message_tokens([*projected, *feedback, query])
    threshold = policy["threshold_tokens"]
    if before < threshold:
        return None
    try:
        text, _ = await asyncio.to_thread(
            _literal_extract, covered, MAX_HANDOFF_BYTES, head_chars=96, tail_chars=192, native_calls=True,
        )
        cut = {"source_ids": ids, "source_digest": history_handoff_digest(covered), "text": text}
        candidate = resolve_history_handoff(session, _handoff(cut))
    except (ValueError, ContextError):
        return None
    after = await counter.count_message_tokens([
        *messages[:candidate.start], candidate.message, *messages[candidate.end:], *feedback, query,
    ])
    if after >= before:
        return None
    return {**cut, "outcome": "compacted", "watermark_tokens": threshold, "before_tokens": before, "after_tokens": after}
