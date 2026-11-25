"""Prepare one recorded history retry from a definitive provider rejection."""

from __future__ import annotations

import asyncio
import inspect

from wairu.sessions.coding_archive import storage_binding, verified_prefix
from wairu.sessions.coding_handoff import (
    CATEGORY,
    KIND,
    POLICY,
    _event,
    _handoff,
    _literal_extract,
    _local_estimate,
    _select_sources,
    handoff_stream,
)
from wairu.sessions.coding_receipts import UnsettledTurn, pending_interactive_in
from wairu.sessions.handoff_images import IMAGE_TOKEN_ESTIMATE, render_images
from wairu.sessions.handoff_recovery import capture_footer, render_footer, require_footer_revision
from wairu.sessions.journal import JournalConflict, JournalWriter, contract_digest


def require_reactive_context(client, *, targeted=False, image_limits=False, guarded=False, pooled=False):
    try:
        from llmcore.context import ContextRecovery

        if (
            all("context_recovery" in inspect.signature(getattr(client, name)).parameters
                for name in ("chat", "chat_with_usage"))
            and (not image_limits or hasattr(ContextRecovery, "image_limits"))
            and (not guarded or getattr(client, "supports_guarded_context_recovery", False) is True)
            and (not pooled or getattr(client, "supports_guarded_pool_context_recovery", False) is True)
            and (not targeted or (hasattr(ContextRecovery, "target")
                                  and callable(getattr(client, "preview_context_retry_target", None))))
        ):
            return ContextRecovery
    except (ImportError, AttributeError, TypeError, ValueError):
        pass
    mode = "guarded pool" if pooled else "guarded native stream" if guarded else "native"
    raise UnsettledTurn("context_recovery_unavailable", f"Reactive compaction requires llmcore {mode} context recovery")


def pin_retry_target(client, target):
    from llmcore.exceptions import LLMCoreError

    require_reactive_context(client, targeted=True)
    try:
        return client.preview_context_retry_target(target).spec()
    except (ValueError, LLMCoreError) as exc:
        raise UnsettledTurn("context_recovery_unavailable", "The configured context retry route is unavailable") from exc


async def stop_context_retry(receipts, step, reason, *, not_sent=False):
    await receipts.add("context.retry.stopped", str(step), step=step, reason=reason, not_sent=not_sent)
    raise UnsettledTurn("context_recovery_stopped", reason)


async def _candidate(client, receipts, rejection, active):
    from llmcore.context import history_handoff_digest
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff
    from llmcore.exceptions import ContextError
    from llmcore.tokens import LocalMessageCounter

    source = receipts.opened["llmcore_session_id"]
    session = await client.get_session(source)
    prefix = verified_prefix(session.messages, receipts.opened)
    policy = receipts.opened["compaction"]
    image_proof = rejection["rejection"]
    targets = frozenset(image_proof.get("image_source_ids", ()))
    if "limits" in image_proof and not targets:
        raise ValueError("The image limit needs more eligible older images than this handoff can offload")
    covered, _, images = await asyncio.to_thread(
        _select_sources, prefix, policy["keep_recent"], offload_images=policy.get("offload_images", False),
        through_images=targets,
    )
    if targets and not targets <= {entry["message_id"] for entry in images}:
        raise ValueError("The image limit cannot be met without changing recent or unsupported attachments")
    if not covered:
        raise ValueError("No eligible settled history precedes the retained messages")
    ids = [m.id for m in covered]
    replaced = covered
    prior_ids = set()
    if active:
        resolved = resolve_history_handoff(session, active)
        count = len(active.source_message_ids)
        if tuple(ids[:count]) != active.source_message_ids:
            raise ValueError("The candidate cannot preserve the admitted history interval")
        replaced = [resolved.message, *covered[count:]]
        prior_ids = set(active.source_message_ids)
    footer = await asyncio.to_thread(capture_footer, receipts)
    suffix = render_footer(footer) + render_images(images)
    try:
        text, _ = _literal_extract(covered, MAX_HANDOFF_BYTES - len(suffix.encode()), head_chars=96, tail_chars=192)
    except ValueError:
        raise ValueError("The eligible history cannot fit a bounded handoff") from None
    text += suffix
    tokens = await LocalMessageCounter().count_message_tokens(replaced)
    tokens += IMAGE_TOKEN_ESTIMATE * sum(record["message_id"] not in prior_ids for record in images)
    estimate = await _local_estimate(covered, text, source_tokens=tokens)
    if not targets and estimate["handoff_tokens"] >= tokens:
        raise ValueError("No smaller settled history handoff is available")
    prior = receipts.active_handoff
    result = {
        "policy": POLICY, "source_turn": receipts.id, "through_seq": rejection["sequence"],
        "source_session": source, "storage": storage_binding(client),
        "previous": prior["proposal"] if prior else None, "previous_sequence": prior["sequence"] if prior else 0,
        "source_ids": ids, "source_digest": history_handoff_digest(covered), "text": text,
        "estimate": estimate,
    }
    if footer is not None:
        result["recovery_footer"] = footer
    if images:
        result["offloaded_images"] = images
    try:
        resolve_history_handoff(session, _handoff(result))
    except ContextError:
        raise ValueError("The retry would change a protected history boundary") from None
    return result


async def recovery_options(client, receipts, step, request, options):
    from llmcore.context import ChatInputRejection

    authorized = receipts.opened.get("context_retry_target")
    limits = receipts.image_limits
    policy = require_reactive_context(client, targeted=bool(authorized), image_limits=limits is not None)
    policy_options = {}
    if limits is not None:
        from llmcore.context import ImageRequestLimits

        policy_options["image_limits"] = ImageRequestLimits(**limits)
    rejected = receipts.last_context_rejection
    retry = receipts.context_retry
    proof = None
    if rejected and rejected["step"] == step:
        image_rejection = "limits" in rejected["rejection"]
        if retry and retry["rejection_sequence"] != rejected["sequence"]:
            await stop_context_retry(receipts, step, "The recorded turn exhausted its context retry")
        if request != rejected["request"]:
            await stop_context_retry(receipts, step, "The coding request changed after the context rejection")
        if not retry:
            if authorized and not image_rejection:
                projection = {"target": authorized}
            else:
                try:
                    handoff = await _candidate(client, receipts, rejected, options.get("history_handoff"))
                except ValueError as exc:
                    await stop_context_retry(receipts, step, str(exc))
                projection = {"handoff": handoff}
            handoff = projection.get("handoff")
            await receipts.add(
                "context.retry.prepared", str(step), step=step, rejection_sequence=rejected["sequence"],
                before_insert=(lambda db: require_footer_revision(db, receipts, handoff)) if handoff else None,
                **projection,
            )
            retry = receipts.context_retry
        if image_rejection:
            from llmcore.context import ImageLimitRejection, ImageRequestLimits

            fields = rejected["rejection"]
            proof = ImageLimitRejection(**{
                **fields, "limits": ImageRequestLimits(**fields["limits"]),
                "image_source_ids": tuple(fields["image_source_ids"]),
            })
        else:
            proof = ChatInputRejection(**rejected["rejection"])
    if retry and (handoff := retry.get("handoff")):
        if handoff["storage"] != storage_binding(client):
            raise UnsettledTurn("handoff_changed", "The context retry's saved conversation store changed")
        options = {**options, "history_handoff": _handoff(handoff)}
    target = retry.get("target") if retry else None
    return {**options, "context_recovery": policy(
        retry_after=proof, **policy_options, **({"target": target} if target else {}),
    )}


async def publish_recovered_handoff(client, receipts):
    from llmcore.context.history_handoff import resolve_history_handoff

    retry = receipts.context_retry
    if "handoff" not in retry or retry["step"] not in receipts.steps:
        return
    body = retry["handoff"]
    source = body["source_session"]
    if body["storage"] != storage_binding(client):
        raise UnsettledTurn("handoff_changed", "The recovered conversation store changed")
    resolve_history_handoff(await client.get_session(source), _handoff(body))
    writer = JournalWriter(receipts.journal, receipts.workspace, receipts.parent, CATEGORY,
                           handoff_stream(receipts.workspace, receipts.parent, source))
    writer.tail = body["previous_sequence"]

    def check(db):
        if pending_interactive_in(db, receipts.workspace, receipts.parent) != receipts.id:
            raise JournalConflict("The recovered turn changed before handoff publication")
        _, previous = _event(db, receipts.workspace, receipts.parent, source)
        if (contract_digest(previous) if previous else None) != body["previous"]:
            raise JournalConflict("The conversation handoff changed before recovery settled")

    await writer.record(f"handoff/{contract_digest(body)}", KIND, body, before_insert=check)
