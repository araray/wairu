"""Prepare a recorded context retry from a definitive input refusal."""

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
    supports_handoff,
)
from wairu.sessions.coding_receipts import UnsettledTurn, pending_interactive_in
from wairu.sessions.context_retry_evidence import REQUEST_CHANGED, RETRY_EXHAUSTED, measured_native_context_excess
from wairu.sessions.handoff_images import IMAGE_TOKEN_ESTIMATE, render_images
from wairu.sessions.handoff_recovery import capture_footer, render_footer, require_footer_revision
from wairu.sessions.journal import JournalConflict, contract_digest, drain_write
from wairu.sessions.pool_input import MODEL_WINDOW_INPUT_LIMIT, native_input_limit_options
from wairu.sessions.saved_commands import saved_commands_enabled
from wairu.sessions.saved_text_reads import saved_text_prefix, saved_text_reads_enabled
from wairu.sessions.swarm_history_inputs import steered_opening_message


def require_reactive_context(client, *, targeted=False, image_limits=False, input_window=False, guarded=False, pooled=False):
    try:
        from llmcore.context import ContextRecovery

        if (
            all("context_recovery" in inspect.signature(getattr(client, name)).parameters
                for name in ("chat", "chat_with_usage"))
            and (not image_limits or hasattr(ContextRecovery, "image_limits"))
            and (not input_window or hasattr(ContextRecovery, "enforce_input_window"))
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


def require_worker_context_recovery(client, turn, *, stream=None):
    require_reactive_context(client, guarded=turn.worker.guarded, pooled=bool(turn.pool),
                             input_window=turn.direct_input_window)
    route = turn.worker.route
    if route is None:
        raise UnsettledTurn("context_recovery_unavailable", "Worker context recovery needs an exact admitted route")
    if turn.direct_input_window and not route.destination_revision:
        raise UnsettledTurn("context_recovery_unavailable", "Worker input-window recovery requires a pinned native destination")
    stream = turn.worker.native_stream if stream is None else stream
    if turn.worker.guarded:
        instances = {offer["instance"] for offer in turn.pool.offers} if turn.pool else {route.instance}
        supported = all(getattr(client.get_provider(instance), "supports_guarded_context_recovery", False) is True
                        for instance in instances)
    elif stream and callable(preview := getattr(client, "can_record_context_stream", None)):
        supported = preview(target=route.target)
    else:
        from llmcore.context.recovery import supports_recovery_dispatch

        supported = route.instance is not None and supports_recovery_dispatch(
            client.get_provider(route.instance), route.model, stream=stream,
        )
    if not supported:
        raise UnsettledTurn("context_recovery_unavailable", "An admitted worker route cannot report a definitive context rejection")


def pin_retry_target(client, target):
    from llmcore.exceptions import LLMCoreError

    require_reactive_context(client, targeted=True)
    try:
        return client.preview_context_retry_target(target).spec()
    except (ValueError, LLMCoreError) as exc:
        raise UnsettledTurn("context_recovery_unavailable", "The configured context retry route is unavailable") from exc


async def bind_headless_context(client, receipts, budget_route):
    from wairu.sessions.provider_replay import coding_request_config

    require_reactive_context(client, guarded=bool(receipts.budget_id), pooled=bool(receipts.pool_name),
                             input_window=receipts.direct_input_window)
    if not supports_handoff(client):
        raise UnsettledTurn("context_recovery_unavailable", "Headless recovery requires llmcore verified handoffs")
    binding = {
        "store": storage_binding(client),
        "config": contract_digest(coding_request_config(client.config, receipts)),
        **({"budget_route": budget_route.record()} if budget_route else {}),
    }
    if receipts.headless_context_binding is None:
        await receipts.add("context.headless_bound", "", **binding)
    elif receipts.headless_context_binding != binding:
        raise UnsettledTurn("contract_changed", "The headless recovery configuration, route or session store changed")


async def stop_context_retry(receipts, step, reason, *, code, not_sent=False):
    attempt = receipts.provider_attempt["sequence"] if not_sent and receipts.inflight == step else None
    await receipts.add("context.retry.stopped", str(step), step=step, reason=reason, code=code, not_sent=not_sent,
                       **({"attempt_sequence": attempt} if attempt is not None else {}))
    raise UnsettledTurn("context_recovery_stopped", reason)


def _require_rejected_history(client, receipts, session):
    from llmcore.sessions import SessionInputPin

    binding = receipts.provider_attempt["completion"]
    if storage_binding(client) != binding["store"] or (
        SessionInputPin.from_session(session.id, session) != SessionInputPin(**binding["session"])
    ):
        raise UnsettledTurn("history_changed", "The rejected request's saved history changed")


def _completed_headless_history(client, receipts, session):
    _require_rejected_history(client, receipts, session)
    # Keep the original task and the latest assistant turn in their original
    # roles. The current native results are separate request extras.
    start = next((i + 1 for i, message in enumerate(session.messages) if message.role == "user"), len(session.messages))
    return session.messages[start:-1]


async def _candidate(client, receipts, rejection, active):
    from llmcore.context import history_handoff_digest
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES, resolve_history_handoff
    from llmcore.exceptions import ContextError
    from llmcore.tokens import LocalMessageCounter

    source = receipts.opened["llmcore_session_id"]
    if receipts.headless_context and rejection["step"] == 0:
        raise ValueError("There is no settled headless context before the first request")
    session = await client.get_session(source)
    if receipts.headless_context:
        prefix = _completed_headless_history(client, receipts, session)
        keep_recent = receipts.opened["headless_context_keep_recent"] - 1
        offload_images = False
    else:
        prefix = verified_prefix(session.messages, receipts.opened)
        policy = receipts.opened["compaction"]
        keep_recent = policy["keep_recent"]
        offload_images = policy.get("offload_images", False)
    image_proof = rejection["rejection"]
    targets = frozenset(image_proof.get("image_source_ids", ()))
    if "limits" in image_proof and not targets:
        raise ValueError("The image limit needs more eligible older images than this handoff can offload")
    covered, _, images = await asyncio.to_thread(
        _select_sources, prefix, keep_recent, offload_images=offload_images,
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
    footer = None if receipts.headless_context else await asyncio.to_thread(capture_footer, receipts)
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


async def _settled_candidate(client, receipts, step, request_text, options, *, worker=False, assignment_pinned=False):
    from wairu.sessions.headless_compaction import _prepare_cut, worker_rolling_policy

    source = receipts.opened["llmcore_session_id"]
    session = await client.get_session(source)
    _require_rejected_history(client, receipts, session)
    policy = worker_rolling_policy(receipts.opened, reactive=True) if worker else receipts.opened["headless_compaction"]
    task, task_id = receipts.opened["prompt"], None
    if worker and step and not task:
        opening = await asyncio.to_thread(steered_opening_message, receipts, session.messages, required=True)
        task, task_id = opening.content, opening.id
    current = receipts.rolling_cut
    if prior_retry := receipts.context_retry_handoff:
        current = {**prior_retry["handoff"], **{
            key: prior_retry[key] for key in ("saved_text_reads", "saved_commands") if key in prior_retry
        }}
        if policy.get("preserve_worktree_reads"):
            from wairu.sessions.worktree_read_context import quoted_worktree_reads

            current["exact_read_pages"] = len(quoted_worktree_reads(current["text"]))
    decision = await _prepare_cut(
        session, policy, current, task, request_text, options,
        worker=worker, checkout=receipts.worker.checkout if policy.get("preserve_worktree_reads") else None,
        receipts=receipts, reactive_step=step, worker_task_id=task_id, assignment_pinned=assignment_pinned,
    )
    if decision is None:
        raise ValueError("No smaller settled worker history handoff is available" if worker
                         else "No smaller settled history handoff is available")
    prior = receipts.active_handoff
    ids = set(decision["source_ids"])
    covered = [message for message in session.messages if message.id in ids]
    handoff = {
        "policy": POLICY, "source_turn": receipts.id, "through_seq": receipts.last_context_rejection["sequence"],
        "source_session": source, "storage": storage_binding(client),
        "previous": prior["proposal"] if prior else None, "previous_sequence": prior["sequence"] if prior else 0,
        **{key: decision[key] for key in ("source_ids", "source_digest", "text")},
        **({"retain_assignment": decision["retain_assignment"]} if worker else {}),
        "estimate": await _local_estimate(covered, decision["text"]),
    }
    projection = {"handoff": handoff}
    projection.update({field: decision[field] for field in ("saved_text_reads", "saved_commands") if field in decision})
    if worker and projection.get("saved_text_reads"):
        published = saved_text_prefix(handoff["text"], {})
        estimate = await _local_estimate((), published, source_tokens=handoff["estimate"]["source_tokens"])
        projection["published_handoff_tokens"] = estimate["handoff_tokens"]
    return projection, decision["before_tokens"] - decision["after_tokens"]


async def _interactive_candidate(client, receipts, step, request_text, options):
    from wairu.sessions.headless_compaction import _prepare_cut

    session = await client.get_session(receipts.opened["llmcore_session_id"])
    _require_rejected_history(client, receipts, session)
    decision = await _prepare_cut(
        session, receipts.opened["interactive_compaction"], receipts.interactive_cut(step), receipts.opened["prompt"],
        request_text, options, interactive=True, receipts=receipts, reactive_step=step,
    )
    if decision is None:
        return None
    return {"active_handoff": {
        **decision, "step": step, "store": storage_binding(client), "history": receipts.steps[step - 1]["history"],
    }}


async def _fit_native_retry(projection, options, compact_feedback, *, history_savings, excess):
    """Use local savings estimates to select projections for one native preflight."""
    if history_savings >= excess:
        return projection
    feedback = await asyncio.to_thread(compact_feedback)
    if not feedback:
        return projection

    from llmcore.context.native_input import measure_native_input

    # The unchanged tool names, call IDs and message structure cancel in the comparison.
    original = [message for message in options["extra_messages"][1:] if message.tool_call_id in feedback]
    before = {"messages": [{"content": message.content} for message in original]}
    after = {"messages": [{"content": feedback[message.tool_call_id]} for message in original]}
    feedback_savings = measure_native_input(before)[0] - measure_native_input(after)[0]
    if feedback_savings <= 0:
        return projection
    if feedback_savings >= excess:
        return {"feedback": feedback}
    return {**projection, "feedback": feedback}


async def _bind_retry_handoff(client, receipts, handoff, options, *, worker_options, assignment_pinned):
    if handoff["storage"] != storage_binding(client):
        raise UnsettledTurn("handoff_changed", "The context retry's saved conversation store changed")
    prepared = {**options, "history_handoff": _handoff(handoff)}
    if worker_options is not None and handoff.get("retain_assignment") and not assignment_pinned:
        from wairu.sessions.headless_compaction import worker_assignment_guidance
        from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

        task = receipts.opened["prompt"]
        steered = not task
        if steered:
            session = await client.get_session(receipts.opened["llmcore_session_id"])
            opening = await asyncio.to_thread(steered_opening_message, receipts, session.messages, required=True)
            if opening.id not in handoff["source_ids"]:
                raise UnsettledTurn("worker_input_changed", "The retry handoff differs from the saved opening instruction")
            task = opening.content
        guidance = worker_assignment_guidance(worker_options.get("request_guidance"), task, steered=steered)
        if len(guidance.encode()) > MAX_GUIDANCE_BYTES:
            raise UnsettledTurn("context_instructions_overflow", "The pinned worker assignment and guidance exceed the native limit")
        prepared["request_guidance"] = guidance
    return prepared


async def recovery_options(client, receipts, step, request, options, *, compact_feedback=None,
                           worker_options=None, request_text=None, assignment_pinned=False):
    from llmcore.context import ChatInputRejection

    authorized = receipts.opened.get("context_retry_target")
    limits = receipts.image_limits
    policy = require_reactive_context(client, targeted=bool(authorized), image_limits=limits is not None,
                                      input_window=receipts.direct_input_window)
    limit = MODEL_WINDOW_INPUT_LIMIT if receipts.direct_input_window else receipts.opened.get("pool_input_limit")
    policy_options = native_input_limit_options(limit)
    if limits is not None:
        from llmcore.context import ImageRequestLimits

        policy_options["image_limits"] = ImageRequestLimits(**limits)
    rejected = receipts.last_context_rejection
    retry = receipts.context_retry
    proof = None
    if rejected and rejected["step"] == step:
        fields = rejected["rejection"]
        image_rejection = "limits" in fields
        preparation = fields.get("preparation_source")
        saved_retry = retry if retry and retry["step"] == step else None
        if (saved_retry and saved_retry["rejection_sequence"] != rejected["sequence"]
                or not saved_retry and not receipts.can_prepare_context_retry(step)):
            await stop_context_retry(receipts, step, RETRY_EXHAUSTED, code="retry_exhausted",
                                     not_sent=rejected.get("request_not_sent") is True)
        if request != rejected["request"]:
            await stop_context_retry(receipts, step, REQUEST_CHANGED, code="request_changed")
        if preparation and getattr(client, "supports_preparation_input_retry", False) is not True:
            raise UnsettledTurn("contract_changed", "This llmcore build cannot recheck a recorded preparation refusal")
        if not saved_retry:
            feedback = await asyncio.to_thread(compact_feedback) if preparation == "tool_feedback" and compact_feedback else None
            if authorized and not rejected.get("request_not_sent"):
                projection = {"target": authorized}
            elif feedback:
                projection = {"feedback": feedback}
            else:
                history_savings = None
                headless = receipts.opened.get("headless_compaction") if receipts.headless_context else None
                try:
                    if worker_options is not None:
                        selection = worker_options
                        if prior := receipts.context_retry_handoff:
                            selection = await _bind_retry_handoff(
                                client, receipts, prior["handoff"], worker_options,
                                worker_options=worker_options, assignment_pinned=assignment_pinned,
                            )
                        projection, history_savings = await _settled_candidate(
                            client, receipts, step, request_text, selection, worker=True, assignment_pinned=assignment_pinned,
                        )
                    elif step and headless and not image_rejection and (
                        saved_text_reads_enabled(headless) or saved_commands_enabled(headless)
                    ):
                        projection, history_savings = await _settled_candidate(client, receipts, step, request_text, options)
                    else:
                        projection = None
                        if step and receipts.opened.get("interactive_compaction") and not image_rejection:
                            projection = await _interactive_candidate(client, receipts, step, request_text, options)
                        if projection is None:
                            prior = receipts.context_retry_handoff
                            active = _handoff(prior["handoff"]) if prior else options.get("history_handoff")
                            handoff = await _candidate(client, receipts, rejected, active)
                            projection = {"handoff": handoff}
                            estimate = handoff["estimate"]
                            history_savings = estimate["source_tokens"] - estimate["handoff_tokens"]
                        else:
                            active = projection["active_handoff"]
                            history_savings = active["before_tokens"] - active["after_tokens"]
                except UnsettledTurn:
                    raise
                except ValueError as exc:
                    if compact_feedback and not image_rejection and preparation != "tool_feedback":
                        feedback = await asyncio.to_thread(compact_feedback)
                    if not feedback:
                        await stop_context_retry(receipts, step, str(exc), code="projection_unavailable")
                    projection = {"feedback": feedback}
                if history_savings is not None and compact_feedback and (excess := measured_native_context_excess(rejected)):
                    projection = await _fit_native_retry(
                        projection, options, compact_feedback, history_savings=history_savings, excess=excess,
                    )
            handoff = projection.get("handoff")
            await receipts.add(
                "context.retry.prepared", str(step), step=step, rejection_sequence=rejected["sequence"],
                before_insert=(lambda db: require_footer_revision(db, receipts, handoff)) if handoff else None,
                **projection,
            )
            retry = receipts.context_retry
        if image_rejection:
            from llmcore.context import ImageLimitRejection, ImageRequestLimits

            proof = ImageLimitRejection(**{
                **fields, "limits": ImageRequestLimits(**fields["limits"]),
                "image_source_ids": tuple(fields["image_source_ids"]),
            })
        elif "input_limit" in fields:
            from wairu.sessions.pool_input import local_input_proof

            proof = local_input_proof(fields, limit)
        else:
            proof = ChatInputRejection(**fields)
    if history_retry := receipts.context_retry_handoff:
        options = await _bind_retry_handoff(client, receipts, history_retry["handoff"], options,
                                            worker_options=worker_options, assignment_pinned=assignment_pinned)
    if retry and step == retry["step"] and (active := retry.get("active_handoff")):
        if active["store"] != storage_binding(client):
            raise UnsettledTurn("handoff_changed", "The active context retry's saved conversation store changed")
        options = {**options, "active_history_handoff": _handoff(active)}
    target = retry.get("target") if retry else None
    return {**options, "context_recovery": policy(
        retry_after=proof, **policy_options, **({"target": target} if target else {}),
    )}


def recovered_handoff_event(client, receipts, session):
    """Prepare the verified handoff append for the caller's settlement transaction."""
    from llmcore.context.history_handoff import resolve_history_handoff

    retry = receipts.context_retry_handoff
    if retry is None:
        return None
    body = retry["handoff"]
    source = body["source_session"]
    if source != session.id or body["storage"] != storage_binding(client):
        raise UnsettledTurn("handoff_changed", "The recovered conversation store changed")
    resolve_history_handoff(session, _handoff(body))
    if retry.get("saved_text_reads"):
        # The published history can outlive this turn's tool-result grants.
        body = {**body, "text": saved_text_prefix(body["text"], {}), "estimate": {
            **body["estimate"], "handoff_tokens": retry["published_handoff_tokens"],
        }}
    def check_previous(db):
        _, previous = _event(db, receipts.workspace, receipts.parent, source)
        if (contract_digest(previous) if previous else None) != body["previous"]:
            raise JournalConflict("The conversation handoff changed before recovery settled")

    return {
        "stream": handoff_stream(receipts.workspace, receipts.parent, source), "workspace": receipts.workspace,
        "parent": receipts.parent, "category": CATEGORY, "expected_tail": body["previous_sequence"],
        "command": f"handoff/{contract_digest(body)}", "kind": KIND, "body": body, "before_insert": check_previous,
    }


async def publish_recovered_handoff(client, receipts):
    retry = receipts.context_retry_handoff
    if not retry or retry["step"] not in receipts.steps:
        return
    session = await client.get_session(retry["handoff"]["source_session"])
    event = recovered_handoff_event(client, receipts, session)
    if event is None:
        return

    def check(db):
        if receipts.stream_category == "swarm-turn":
            receipts.worker.require_current(db)
            turn = db.execute("SELECT tail FROM streams WHERE id=? AND category='swarm-turn'", (receipts.id,)).fetchone()
            if turn is None or turn["tail"] != receipts.tail:
                raise JournalConflict("The recovered worker changed before handoff publication")
        elif pending_interactive_in(db, receipts.workspace, receipts.parent) != receipts.id:
            raise JournalConflict("The recovered turn changed before handoff publication")
        event["before_insert"](db)

    _, cancelled = await drain_write(receipts.journal.append_event(**{**event, "before_insert": check}))
    if cancelled:
        raise cancelled
