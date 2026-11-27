"""Measure prompt pressure and publish a recoverable handoff before the first request."""

from __future__ import annotations

import asyncio

from wairu.sessions.coding_archive import storage_binding
from wairu.sessions.coding_handoff import (
    CATEGORY,
    DEFAULT_KEEP_RECENT,
    KIND,
    _check_review,
    _event,
    _handoff,
    _latest_closed,
    _literal_proposal,
    _model_proposal,
    _review_source,
    handoff_stream,
    supports_handoff,
    verify_worker_source,
)
from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn, history_receipt
from wairu.sessions.handoff_images import IMAGE_TOKEN_ESTIMATE
from wairu.sessions.journal import JournalConflict, JournalWriter, contract_digest


def compaction_policy(settings, *, admit_feedback_retry=False):
    mode = settings.get("auto")
    reactive = settings.get("reactive", False)
    offload = settings.get("offload_images", False)
    image_bounds = {key: settings[key] for key in ("max_request_images", "max_encoded_image_bytes") if key in settings}
    retry_target = settings.get("retry_target")
    feedback_retry = settings.get("feedback_retry")
    if type(reactive) is not bool:
        raise ValueError("wairu.compaction.reactive must be a boolean")
    if type(offload) is not bool:
        raise ValueError("wairu.compaction.offload_images must be a boolean")
    if any(type(value) is not int or value <= 0 for value in image_bounds.values()):
        raise ValueError("Native image limits must be positive integers")
    if image_bounds and not (reactive and offload):
        raise ValueError("Native image limits require reactive compaction and offload_images")
    if retry_target is not None and (not reactive or not isinstance(retry_target, str) or not retry_target.strip()):
        raise ValueError("wairu.compaction.retry_target needs reactive compaction and an exact configured target")
    if "feedback_retry" in settings and (not reactive or type(feedback_retry) is not int or feedback_retry != 1):
        raise ValueError("Invalid recorded tool feedback retry policy")
    if mode is None or mode is False:
        if reactive:
            raise ValueError("Reactive history compaction requires an automatic compaction mode")
        return None
    threshold = settings.get("threshold", 0.8)
    keep = settings.get("keep_recent", DEFAULT_KEEP_RECENT)
    if mode not in ("literal", "model"):
        raise ValueError("wairu.compaction.auto must be 'literal' or 'model'")
    if type(threshold) not in (int, float) or not 0 < threshold < 1:
        raise ValueError("wairu.compaction.threshold must be between zero and one")
    if type(keep) is not int or keep < 1:
        raise ValueError("wairu.compaction.keep_recent must be a positive message count")
    policy = {"auto": mode, "threshold": float(threshold), "keep_recent": keep, **image_bounds}
    if reactive:
        policy["reactive"] = True
        if admit_feedback_retry or feedback_retry == 1:
            policy["feedback_retry"] = 1
    if offload:
        policy["offload_images"] = True
    if retry_target is not None:
        policy["retry_target"] = retry_target
    if mode == "model":
        target, budget = settings.get("summary_route"), settings.get("summary_budget")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("Automatic model compaction requires wairu.compaction.summary_route")
        if budget is not None and (not isinstance(budget, str) or not budget.strip()):
            raise ValueError("wairu.compaction.summary_budget must name an existing workspace budget")
        policy["summary_route"] = target
        if budget is not None:
            policy["summary_budget"] = budget
    return policy


def _route_windows(client, provider, model, *, target=None):
    from llmcore.routing.models import Target

    exact = target is not None
    settings = {} if exact else client.routing.settings()
    pool = None
    if settings.get("enabled"):
        if settings.get("classifier_chain"):
            return []
        pools = client.routing.pools()
        lane = client.routing.lanes().get(settings.get("default_lane"))
        if lane and not lane.startswith("pool:"):
            target = lane
        else:
            pool = lane.removeprefix("pool:") if lane else settings.get("default_pool")
            if pool and not pools.get(pool):
                return []
    specs = pools[pool] if pool else [target]
    windows = []
    for spec in specs:
        route = Target.parse(spec) if spec else None
        instance = (route.instance or route.provider) if route else provider
        adapter = client.get_provider(instance)
        route_model = (route.model if route else None) or adapter.default_model
        selected = route_model if pool or exact else model or route_model
        limit = adapter.get_max_context_length(selected)
        if type(limit) is not int or limit <= 0:
            return []
        card = client.get_chat_model_card(adapter, selected)
        card_limit = card.get_context_length() if card else None
        windows.append({
            "instance": instance or adapter.get_name(), "model": selected,
            "window": min(limit, card_limit) if type(card_limit) is int and card_limit > 0 else limit,
        })
    return windows


def _media_tokens(messages):
    # Stored media stays in the suffix. Count an explicit, bounded estimate
    # per opaque item without fetching a remote URL or decoding inline blobs.
    return IMAGE_TOKEN_ESTIMATE * sum(
        max(1, len(value)) if isinstance(value, (list, tuple)) else 1
        for message in messages
        for key, value in message.metadata.items()
        if value and (key.startswith("inline_") or key in {"attachments", "content_parts"})
    )


async def _measure(
    client, session, before_handoff, *, provider, model, tools, prompt, guidance, attachments,
    target=None, windows=None,
):
    from llmcore.context.budgeting import build_context_budget, estimate_tool_schema_tokens
    from llmcore.context.history_handoff import resolve_history_handoff
    from llmcore.models import Message, Role
    from llmcore.tokens import EstimateCounter, LocalMessageCounter

    if windows is None:
        windows = _route_windows(client, provider, model, target=target)
    if not windows:
        return None
    config = client.get_runtime_config("context_management")
    budget = build_context_budget(
        context_window_tokens=min(route["window"] for route in windows),
        reserved_output_tokens=config.get("reserved_response_tokens", 500),
        safety_margin_tokens=config.get("safety_margin_tokens", 0),
        tool_schema_tokens=estimate_tool_schema_tokens(tools, counter=EstimateCounter()),
    )
    messages = session.messages
    if before_handoff:
        old = resolve_history_handoff(session, before_handoff)
        messages = [*messages[:old.start], old.message, *messages[old.end:]]
    query = Message(role=Role.USER, content=f"{guidance}\n\n{prompt}" if guidance else prompt)
    inputs = [*messages, *(attachments or ()), query]
    media = _media_tokens(inputs)
    return {
        "method": "local", "routes": windows, "budget": budget.to_dict(), "media_tokens": media,
        "before_tokens": await LocalMessageCounter().count_message_tokens(inputs) + media,
    }


def _previous_state(receipts):
    source = receipts.opened["llmcore_session_id"]
    with receipts.journal.transaction() as db:
        db.execute("BEGIN")
        latest = None if receipts.stream_category == "swarm-turn" else _latest_closed(db, receipts.workspace, receipts.parent)
        head, previous = _event(db, receipts.workspace, receipts.parent, source)
    pin = {"sequence": head, "proposal": contract_digest(previous)} if previous is not None else None
    return latest, head, previous, pin


async def _automatic_candidate(client, receipts, policy, measure, source, state, *, session):
    from llmcore.context import history_handoff_digest
    from llmcore.context.history_handoff import resolve_history_handoff
    from llmcore.exceptions import LLMCoreError
    from llmcore.tokens import LocalMessageCounter

    latest, head, previous, _ = state
    worker = receipts.worker if receipts.stream_category == "swarm-turn" else None
    worker_evidence = worker is not None and "history_evidence" in policy
    closed = receipts
    if worker is None:
        closed = CodingReceipts(receipts.journal, receipts.workspace, latest["id"], parent=receipts.parent)
        await asyncio.to_thread(closed.load)
        if (
            not closed.interactive or not closed.closed or closed.archived
            or closed.opened.get("llmcore_session_id") != source or closed.tail != latest["tail"]
        ):
            return {"outcome": "no_closed_source", **measure}
    try:
        store = storage_binding(client)
        if previous is not None and previous["storage"] != store:
            raise JournalConflict("The previous handoff belongs to a different store")
        session, covered, review = await _review_source(
            client, closed, policy["keep_recent"], head, previous, store, session=session,
            offload_images=bool(worker is None and policy.get("offload_images")),
        )
        if worker is None and history_receipt(session.messages) != receipts.opened["history"]:
            raise JournalConflict("The saved llmcore history changed during compaction")
        body, excerpts = await _literal_proposal(
            session, covered, review, coding_turn=closed if worker is None else None, worker_evidence=worker_evidence,
        )
    except JournalConflict:
        raise
    except (ValueError, LLMCoreError):
        return {"outcome": "no_eligible_cut", **measure}
    summary_outcome = None
    if policy["auto"] == "model":
        try:
            draft = await _model_proposal(
                client, closed, session, covered, body, excerpts,
                policy["summary_route"], policy.get("summary_budget"), admission=receipts,
                binding=worker.compaction.get("summary") if worker else None,
                worker_evidence=worker_evidence,
            )
        except JournalConflict:
            raise
        except (ValueError, LLMCoreError):
            summary_outcome = "summary_unavailable"
        else:
            summary_outcome = draft["summary"]["outcome"]
            if draft["proposal"]:
                body = {key: value for key, value in draft.items() if key != "proposal"}
    if summary_outcome:
        measure = {**measure, "summary_outcome": summary_outcome}
    if previous is None:
        replaced = body["estimate"]["source_tokens"]
    else:
        old = resolve_history_handoff(session, _handoff(previous))
        additional = covered[len(previous["source_ids"]):]
        replaced = await LocalMessageCounter().count_message_tokens([old.message, *additional]) + _media_tokens(additional)
    after = measure["before_tokens"] - replaced + body["estimate"]["handoff_tokens"]
    result = {**measure, "after_tokens": after}
    if after >= measure["before_tokens"]:
        return {"outcome": "no_reduction", **result}
    if after > measure["budget"]["prompt_tokens_available"]:
        return {"outcome": "still_over_budget", **result}
    if (
        storage_binding(client) != store
        or history_handoff_digest((await client.get_session(source)).messages) != review["reviewed_history"]
    ):
        raise JournalConflict("The saved llmcore history changed during compaction")

    def check(db):
        _check_review(db, closed, body, admission=receipts)

    body = {**body, "automatic": {"turn": receipts.id, "pressure": result}}
    proposal = contract_digest(body)
    writer = JournalWriter(receipts.journal, receipts.workspace, receipts.parent, CATEGORY,
                           handoff_stream(receipts.workspace, receipts.parent, source))
    writer.tail = head
    await writer.record(f"handoff/{proposal}", KIND, body, before_insert=check)
    return {"outcome": "compacted", **result, "handoff": {"sequence": writer.tail, "proposal": proposal}}


async def record_context_pressure(
    client, receipts, before_handoff, *, provider, model, tools, prompt, guidance, attachments, target=None,
):
    """Seal a decision before dispatch. A published cut survives a crash before the turn binds it."""
    from llmcore.context.budgeting import should_compress_prompt
    from llmcore.exceptions import LLMCoreError

    policy = receipts.opened["compaction"]
    source = receipts.opened["llmcore_session_id"]
    state = await asyncio.to_thread(_previous_state, receipts)
    latest, head, previous, pin = state
    worker = receipts.worker if receipts.stream_category == "swarm-turn" else None
    initial = receipts.opened.get("history_handoff")
    automatic = (previous or {}).get("automatic", {})
    if automatic.get("turn") == receipts.id:
        if head != (initial["sequence"] + 1 if initial else 1):
            raise UnsettledTurn("handoff_changed", "The interrupted automatic handoff is out of sequence")
        decision = {"outcome": "compacted", **automatic["pressure"], "handoff": pin}
    elif pin != initial:
        raise UnsettledTurn("handoff_changed", "The admitted history handoff changed before compaction")
    elif not supports_handoff(client) or not hasattr(client, "routing"):
        decision = {"outcome": "compaction_unavailable"}
    elif (worker and receipts.opened["input_pin"]["session"]["digest"] is None) or (
        worker is None and (latest is None or not receipts.opened["history"]["count"])
    ):
        decision = {"outcome": "no_closed_source"}
    else:
        try:
            session = await client.get_session(source)
        except LLMCoreError as exc:
            raise UnsettledTurn("history_unavailable", "Could not reread the admitted history before compaction") from exc
        if worker:
            verify_worker_source(receipts, session, storage_binding(client))
        elif history_receipt(session.messages) != receipts.opened["history"]:
            raise UnsettledTurn("history_changed", "The admitted history changed before compaction")
        try:
            route_options = {"target": target} if target else {}
            if receipts.pool:
                route_options["windows"] = [
                    {"instance": offer["instance"], "model": offer["model"], "window": offer["quote"]["input_limit"]}
                    for offer in receipts.pool.offers
                ]
            elif route := receipts.opened.get("budget_route"):
                from wairu.sessions.swarm_routes import MemberRoute

                route_options["target"] = MemberRoute(**route).target
            elif worker and worker.route:
                route_options["target"] = worker.route.target
            measure = await _measure(
                client, session, before_handoff, provider=provider, model=model, tools=tools,
                prompt=prompt, guidance=guidance, attachments=attachments,
                **route_options,
            )
        except (ValueError, LLMCoreError):
            measure = None
        if measure is None:
            decision = {"outcome": "budget_unavailable"}
        else:
            ceiling = measure["budget"]["prompt_tokens_available"]
            threshold = policy["threshold"]
            measure["watermark_tokens"] = int(threshold * ceiling)
            if not should_compress_prompt(
                prompt_tokens=measure["before_tokens"], prompt_budget_tokens=ceiling, threshold=threshold,
            ):
                decision = {"outcome": "below_watermark", **measure}
            else:
                decision = await _automatic_candidate(client, receipts, policy, measure, source, state, session=session)
    await receipts.add("context.pressure", "launch", **decision)
