"""Measure prompt pressure and publish a recoverable handoff before the first request."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial

from wairu.sessions.coding_archive import storage_binding
from wairu.sessions.coding_handoff import (
    CATEGORY,
    DEFAULT_KEEP_RECENT,
    KIND,
    HandoffSizeExceeded,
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
from wairu.sessions.headless_compaction import (
    NativeRollingMeasurementUnavailable,
    _reduces_pressure,
    _replay_bytes,
    count_worker_projection,
    worker_history_tokenizer,
)
from wairu.sessions.journal import (
    JournalConflict,
    JournalWriter,
    UninitializedJournal,
    contract_digest,
)
from wairu.sessions.pool_input import local_pool_input_allowance, opening_message_allowance
from wairu.sessions.research_handoff import build_research_footer
from wairu.sessions.worktree_read_context import (
    BATCHED_WORKTREE_HISTORY,
    COALESCED_WORKTREE_HISTORY,
    SHARED_BATCH_CURSOR_HISTORY,
)


def compaction_policy(settings, *, admit_feedback_retry=False, interactive=False, section="compaction"):
    mode = settings.get("auto")
    reactive = settings.get("reactive", False)
    offload = settings.get("offload_images", False)
    image_bounds = {key: settings[key] for key in ("max_request_images", "max_encoded_image_bytes") if key in settings}
    retry_target = settings.get("retry_target")
    feedback_retry = settings.get("feedback_retry")
    retry_limit = settings.get("max_context_retries", 1)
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
    if "max_context_retries" in settings and (not reactive or type(retry_limit) is not int or retry_limit < 1):
        raise ValueError(f"wairu.{section}.max_context_retries requires a positive integer and reactive compaction")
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
    byte_key = ("interactive_threshold_bytes" if interactive and "interactive_threshold_bytes" in settings
                else "opening_threshold_bytes")
    if byte_key in settings:
        bound = settings[byte_key]
        if type(bound) is not int or not 0 < bound < 2**53:
            raise ValueError(f"wairu.compaction.{byte_key} must be a positive byte count")
        policy["opening_threshold_bytes"] = bound
    if reactive:
        policy["reactive"] = True
        if admit_feedback_retry or feedback_retry == 1:
            policy["feedback_retry"] = 1
        if retry_limit > 1:
            policy["max_context_retries"] = retry_limit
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


def _opening_inputs(session, handoff, prompt, guidance, attachments):
    from llmcore.context.history_handoff import resolve_history_handoff
    from llmcore.models import Message, Role

    messages = session.messages
    if handoff:
        old = resolve_history_handoff(session, handoff)
        messages = [*messages[:old.start], old.message, *messages[old.end:]]
    query = Message(role=Role.USER, content=f"{guidance}\n\n{prompt}" if guidance else prompt)
    return [*messages, *(attachments or ()), query]


async def _measure(
    client, session, before_handoff, *, provider, model, tools, prompt, guidance, attachments,
    target=None, windows=None, pool=None, pool_input_limit=0, byte_watermark=None,
    context_reserves=None, response_token_reserve=None,
):
    from llmcore.context.budgeting import build_context_budget, estimate_tool_schema_tokens
    from llmcore.tokens import EstimateCounter, LocalMessageCounter

    if pool is not None:
        windows = _pool_windows(pool)
    elif windows is None:
        windows = _route_windows(client, provider, model, target=target)
    if not windows:
        return None
    config = context_reserves if context_reserves is not None else client.get_runtime_config("context_management")
    budget = build_context_budget(
        context_window_tokens=min(route["window"] for route in windows),
        reserved_output_tokens=(
            config.get("reserved_response_tokens", 500) if response_token_reserve is None else response_token_reserve
        ),
        safety_margin_tokens=config.get("safety_margin_tokens", 0),
        tool_schema_tokens=estimate_tool_schema_tokens(tools, counter=EstimateCounter()),
    )
    pool_budget = None
    if pool is not None and pool_input_limit:
        budget, pool_budget = _capped_pool_pressure_budget(pool, budget, pool_input_limit)
    inputs = _opening_inputs(session, before_handoff, prompt, guidance, attachments)
    media = _media_tokens(inputs)
    measure = {
        "method": "local", "routes": windows, "budget": budget.to_dict(), "media_tokens": media,
        "before_tokens": await LocalMessageCounter().count_message_tokens(inputs) + media,
    }
    if pool_budget is not None:
        measure["pool_input_budget"] = pool_budget
    if byte_watermark is not None:
        measure["before_bytes"] = await asyncio.to_thread(_replay_bytes, inputs)
        measure["watermark_bytes"] = byte_watermark
    return measure


async def _count_opening(tokenizer, timeout_ms, session, prompt, guidance, attachments, handoff):
    deadline = asyncio.timeout(timeout_ms / 1000)
    try:
        async with deadline:
            count = await count_worker_projection(tokenizer, _opening_inputs(session, handoff, prompt, guidance, attachments))
    except NativeRollingMeasurementUnavailable as exc:
        return None, str(exc)
    except TimeoutError:
        if not deadline.expired():
            raise
        return None, "timed_out"
    return count, None


def _rendered_opening_pressure(local, before):
    from llmcore.context.budgeting import build_context_budget

    budget = local["budget"]
    window = min(before.context_window, budget["context_window_tokens"])
    rendered_budget = build_context_budget(
        context_window_tokens=window,
        reserved_output_tokens=budget["reserved_output_tokens"],
        safety_margin_tokens=budget["safety_margin_tokens"],
    )
    # The rendered count already includes tool schemas and template framing.
    return {**local, "method": "provider", "before_tokens": before.input_tokens,
            "budget": rendered_budget.to_dict(), "tokenizer_window": before.context_window}


def _previous_state(journal, workspace, parent, source, *, worker=False):
    with journal.transaction() as db:
        db.execute("BEGIN")
        latest = None if worker else _latest_closed(db, workspace, parent)
        head, previous = _event(db, workspace, parent, source)
    pin = {"sequence": head, "proposal": contract_digest(previous)} if previous is not None else None
    return latest, head, previous, pin


async def _closed_source(journal, workspace, parent, source, latest):
    closed = CodingReceipts(journal, workspace, latest["id"], parent=parent)
    await asyncio.to_thread(closed.load)
    if (closed.interactive and closed.closed and not closed.archived
            and closed.opened.get("llmcore_session_id") == source and closed.tail == latest["tail"]):
        return closed
    return None


def _above_watermark(policy, measure, *, continuation=False):
    from llmcore.context.budgeting import should_compress_prompt

    ceiling = opening_message_allowance(measure)
    threshold = policy["threshold"]
    measure["watermark_tokens"] = int(threshold * ceiling)
    if "watermark_bytes" in measure and measure["before_bytes"] >= measure["watermark_bytes"]:
        return True
    watermark = policy.get("continuation_threshold_tokens") if continuation else None
    if watermark is not None and watermark <= measure["watermark_tokens"]:
        measure["watermark_tokens"] = watermark
        return measure["before_tokens"] >= watermark
    return should_compress_prompt(
        prompt_tokens=measure["before_tokens"], prompt_budget_tokens=ceiling, threshold=threshold,
    )


async def _replacement_pressure(measure, session, previous, covered, body):
    from llmcore.context.history_handoff import resolve_history_handoff
    from llmcore.tokens import LocalMessageCounter

    replaced = body["estimate"]["source_tokens"]
    removed = covered
    if previous is not None:
        old = resolve_history_handoff(session, _handoff(previous))
        additional = covered[len(previous["source_ids"]):]
        removed = [old.message, *additional]
        replaced = await LocalMessageCounter().count_message_tokens(removed) + _media_tokens(additional)
    result = {**measure, "after_tokens": measure["before_tokens"] - replaced + body["estimate"]["handoff_tokens"]}
    if "watermark_bytes" in measure:
        replacement = resolve_history_handoff(session, _handoff(body)).message
        # Both slices contain at least one message, so their array punctuation cancels.
        before = await asyncio.to_thread(_replay_bytes, removed)
        result["after_bytes"] = measure["before_bytes"] - before + _replay_bytes([replacement])
    return result


async def _rendered_replacement_pressure(local, measure, session, previous, covered, body, *, count_opening):
    candidate, fallback = await count_opening(_handoff(body))
    local_result = await _replacement_pressure(local, session, previous, covered, body)
    if candidate is None or candidate.context_window != measure["tokenizer_window"]:
        return {**local_result, "tokenizer_fallback": fallback or "inconsistent_window"}
    return {**local_result, **measure, "after_tokens": candidate.input_tokens}


def opening_pressure_reduced(measure):
    if "watermark_bytes" not in measure:
        return measure["after_tokens"] < measure["before_tokens"]
    units = ("tokens", "bytes")
    return _reduces_pressure(
        {unit: measure[f"before_{unit}"] for unit in units},
        {unit: measure[f"after_{unit}"] for unit in units},
        {unit: measure[f"watermark_{unit}"] for unit in units},
    )


def valid_opening_pressure_bytes(policy, measure):
    fields = {"before_bytes", "after_bytes", "watermark_bytes"} & measure.keys()
    bound = policy.get("opening_threshold_bytes")
    if bound is None or "before_tokens" not in measure:
        return not fields
    expected = {"before_bytes", "watermark_bytes"}
    if "after_tokens" in measure:
        expected.add("after_bytes")
    return (
        fields == expected and measure["watermark_bytes"] == bound
        and all(type(measure[key]) is int and 0 < measure[key] < 2**53 for key in fields)
        and type(measure.get("watermark_tokens")) is int and measure["watermark_tokens"] >= 0
    )


def _replacement_outcome(measure):
    if not opening_pressure_reduced(measure):
        return "no_reduction"
    if measure["after_tokens"] > opening_message_allowance(measure):
        return "still_over_budget"
    return "compacted"


async def preview_context_pressure(
    client, journal, workspace, parent, source, policy, *, provider, model, tools,
    prompt, guidance, attachments, handoff, pool=None, pool_input_limit=0, exact=False,
    response_token_reserve=None,
):
    """Project a possible foreground cut using the same read-only inputs as launch."""
    from llmcore.exceptions import LLMCoreError

    if not supports_handoff(client) or not hasattr(client, "routing"):
        return {"outcome": "compaction_unavailable"}
    scope = journal, workspace, parent, source
    try:
        latest, head, previous, pin = await asyncio.to_thread(_previous_state, *scope)
    except (FileNotFoundError, UninitializedJournal):
        return {"outcome": "no_closed_source"}
    if latest is None:
        return {"outcome": "no_closed_source"}
    if handoff != (_handoff(previous) if previous is not None else None):
        return {"outcome": "stale_source"}
    closed = await _closed_source(*scope, latest)
    if closed is None:
        return {"outcome": "no_closed_source"}
    try:
        session = await client.get_session(source)
        store = storage_binding(client)
        if previous is not None and previous["storage"] != store:
            return {"outcome": "stale_source"}
        route_options = {}
        if exact and pool is None:
            from llmcore.routing.models import Target

            adapter = client.get_provider(provider)
            instance = provider or adapter.get_name()
            route_options["target"] = Target(instance, model or adapter.default_model, instance=instance).spec()
        measure = await _measure(
            client, session, handoff, provider=provider, model=model, tools=tools, prompt=prompt,
            guidance=guidance, attachments=attachments, byte_watermark=policy.get("opening_threshold_bytes"),
            pool=pool, pool_input_limit=pool_input_limit, response_token_reserve=response_token_reserve,
            **route_options,
        )
    except (ValueError, LLMCoreError):
        return {"outcome": "budget_unavailable"}
    if measure is None:
        return {"outcome": "budget_unavailable"}
    if _above_watermark(policy, measure):
        try:
            session, covered, review = await _review_source(
                client, closed, policy["keep_recent"], head, previous, store, session=session,
                offload_images=bool(policy.get("offload_images")),
            )
            body, _ = await _literal_proposal(session, covered, review, coding_turn=closed)
        except HandoffSizeExceeded:
            result = {"outcome": "projection_limit_exceeded", **measure}
        except (ValueError, LLMCoreError):
            result = {"outcome": "no_eligible_cut", **measure}
        else:
            result = await _replacement_pressure(measure, session, previous, covered, body)
            result.update(outcome=_replacement_outcome(result), covered_messages=len(covered),
                          previously_covered=len(previous["source_ids"]) if previous else 0)
            if policy["auto"] == "model":
                result["outcome"] = "model_draft_required"
    else:
        result = {"outcome": "below_watermark", **measure}
    current, _, _, current_pin = await asyncio.to_thread(_previous_state, *scope)
    if current != latest or current_pin != pin:
        return {"outcome": "stale_source"}
    return result


def _pool_windows(pool):
    return [
        {"instance": offer["instance"], "model": offer["model"], "window": offer["quote"]["input_limit"]}
        for offer in pool.offers
    ]


def _capped_pool_pressure_budget(pool, base, configured_limit):
    """Choose the smallest estimated message allowance across the admitted members."""
    candidates = []
    for offer in pool.offers:
        quote = offer["quote"]
        budget = replace(base, context_window_tokens=quote["input_limit"],
                         reserved_output_tokens=max(base.reserved_output_tokens, quote["output_limit"]))
        reserve = budget.reserved_output_tokens + budget.safety_margin_tokens
        native_limit = local_pool_input_allowance(configured_limit, budget.context_window_tokens, reserve)
        candidates.append((budget, {
            "configured_limit": configured_limit, "input_limit_tokens": native_limit,
            "message_limit_tokens": max(0, native_limit - budget.tool_schema_tokens),
            "instance": offer["instance"], "model": offer["model"],
        }))
    return min(candidates, key=lambda pair: (pair[1]["message_limit_tokens"], pair[0].prompt_tokens_available))


async def _fit_literal_opening(body, excerpts, result, *, build, measure, attempts):
    """Seek a smaller archive and adopt it only after the serving tokenizer measures it."""
    lower, upper = 0, len(body["text"].encode())
    probes = 0
    for _ in range(attempts):
        if upper - lower < 2:
            break
        # Reduce the current archive while leaving room to approach it again
        # if the tighter byte cap cannot hold the protected evidence.
        cap = upper - max(1, (upper - lower) // 8)
        probes += 1
        try:
            candidate, quotes = await build(handoff_byte_limit=cap)
        except HandoffSizeExceeded:
            lower = cap
            continue
        pressure = await measure(candidate)
        if pressure["method"] != "provider":
            break
        if _replacement_outcome(pressure) == "compacted":
            return candidate, quotes, {**pressure, "opening_fit_probes": probes}
        upper = len(candidate["text"].encode())
        if pressure["after_tokens"] < result["after_tokens"]:
            body, excerpts, result = candidate, quotes, pressure
    return body, excerpts, {**result, "opening_fit_probes": probes} if probes else result


async def _bounded_worktree_opening(build, limit):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES

    if limit:
        try:
            return await build(handoff_byte_limit=limit)
        except HandoffSizeExceeded as exc:
            minimum = exc.minimum_bytes
        if minimum is not None and limit < minimum < MAX_HANDOFF_BYTES:
            try:
                return await build(handoff_byte_limit=minimum)
            except HandoffSizeExceeded:
                pass
    return await build()


async def _automatic_candidate(client, receipts, policy, measure, source, state, *, session, tools=(), replacement=None):
    from llmcore.context import history_handoff_digest
    from llmcore.exceptions import LLMCoreError

    latest, head, previous, _ = state
    worker = receipts.worker if receipts.stream_category == "swarm-turn" else None
    worker_evidence = worker is not None and "history_evidence" in policy
    closed = receipts
    if worker is None:
        closed = await _closed_source(receipts.journal, receipts.workspace, receipts.parent, source, latest)
        if closed is None:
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
        compact_worker_reads = worker is not None and receipts.iteration > 0 and "continuation_threshold_tokens" in policy
        worktree_evidence = policy.get("worktree_continuation_evidence", 0)
        exact_pages = None
        focused_pages = None
        batch_pages = None
        page_limit = None
        if worker is not None and worker.checkout is not None and worktree_evidence:
            from wairu.sessions.worktree_read_context import (
                active_worktree_read_pages,
                opening_worktree_read_evidence,
            )

            if receipts.iteration == 0 and worker.forked and "checkpoint" in worker.checkout.binding:
                page_limit = policy.get("worktree_continuation_page_bytes")
            if page_limit:
                batched = worktree_evidence >= BATCHED_WORKTREE_HISTORY
                exact_pages, focused_pages, ranges = await asyncio.to_thread(
                    opening_worktree_read_evidence, worker.checkout, session.messages, covered,
                    receipts.opened["prompt"], page_limit, batches=batched,
                    all_locations=policy.get("worktree_focus_all_diagnostics", False),
                )
                if batched:
                    batch_pages = ranges
            else:
                exact_pages = await asyncio.to_thread(
                    active_worktree_read_pages, worker.checkout, session.messages, {message.id for message in covered},
                )
        protected_reads = None
        if worker is not None and (excerpt_limit := policy.get("required_read_excerpt_bytes")):
            from wairu.sessions.swarm_reads import required_read_excerpts

            protected_reads = await asyncio.to_thread(required_read_excerpts, worker, covered, excerpt_limit)
        archive = exact_pages is not None and policy.get("worktree_archive_overflow", False)
        handoff_limit = policy.get("worktree_continuation_handoff_bytes", 0) if archive and page_limit else 0
        reference_limit = policy.get("research_reference_bytes", 0) if worker is not None else 0
        research_footer, reference_count = "", 0
        if reference_limit:
            research_footer, reference_count = await asyncio.to_thread(
                build_research_footer, covered, tools or (), reference_limit,
            )
        build_literal = partial(
            _literal_proposal, session, covered, review,
            coding_turn=closed if worker is None else None, worker_evidence=worker_evidence,
            compact_worker_reads=compact_worker_reads or exact_pages is not None, worktree_read_pages=exact_pages,
            coalesce_worktree_history=exact_pages is not None and worktree_evidence >= COALESCED_WORKTREE_HISTORY,
            required_read_excerpts=protected_reads,
            archive_worker_history=archive,
            worktree_read_excerpts=focused_pages, worktree_read_ranges=batch_pages,
            coalesce_batch_cursors=batch_pages is not None and worktree_evidence == SHARED_BATCH_CURSOR_HISTORY,
            bounded_worktree_evidence=bool(page_limit),
            research_footer=research_footer,
        )
        body, excerpts = await _bounded_worktree_opening(build_literal, handoff_limit)
    except JournalConflict:
        raise
    except HandoffSizeExceeded:
        return {"outcome": "projection_limit_exceeded", **measure}
    except (ValueError, LLMCoreError):
        return {"outcome": "no_eligible_cut", **measure}
    summary_outcome = None
    if policy["auto"] == "model":
        try:
            draft = await _model_proposal(
                client, closed, session, covered, body, excerpts,
                policy["summary_route"], policy.get("summary_budget"), admission=receipts,
                binding=worker.compaction.get("summary") if worker else None,
                worker_evidence=worker_evidence, research_footer=research_footer,
            )
        except JournalConflict:
            raise
        except (ValueError, LLMCoreError):
            summary_outcome = "summary_unavailable"
        else:
            summary_outcome = draft["summary"]["outcome"]
            if draft["proposal"]:
                body = {key: value for key, value in draft.items() if key != "proposal"}
    measure_candidate = (
        partial(replacement, measure, session, previous, covered) if replacement is not None
        else partial(_replacement_pressure, measure, session, previous, covered)
    )
    result = await measure_candidate(body)
    if (archive and (attempts := policy.get("opening_fit_attempts", 0)) and result["method"] == "provider"
            and _replacement_outcome(result) == "still_over_budget"):
        body, excerpts, result = await _fit_literal_opening(
            body, excerpts, result, build=build_literal, measure=measure_candidate, attempts=attempts,
        )
    if summary_outcome:
        result["summary_outcome"] = summary_outcome
    outcome = _replacement_outcome(result)
    if outcome != "compacted":
        return {"outcome": outcome, **result}
    result.update(handoff_bytes=len(body["text"].encode()), handoff_source_messages=len(body["source_ids"]))
    if reference_limit:
        result["research_references"] = reference_count
    if handoff_limit:
        result["continuation_handoff_limit_bytes"] = handoff_limit
    if exact_pages is not None:
        result["exact_read_pages"] = sum("numbered_read" in row for row in excerpts)
    if page_limit:
        from wairu.sessions.worktree_read_context import numbered_evidence_metrics

        pages, slices, size = numbered_evidence_metrics(excerpts)
        result.update(exact_read_pages=pages, numbered_read_excerpts=slices, read_evidence_bytes=size)
        if worktree_evidence == SHARED_BATCH_CURSOR_HISTORY:
            result["batch_cursor_aliases"] = sum(
                "same_cursor_as" in cursor for row in excerpts for cursor in row.get("read_ranges_again", ())
            )
    if protected_reads is not None:
        from wairu.sessions.swarm_evidence import required_excerpt_size

        count, size = required_excerpt_size(body["text"])
        if size > policy["required_read_excerpt_bytes"]:
            return {"outcome": "projection_limit_exceeded", **measure}
        result["required_read_rows"] = count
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
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.swarm_compaction import worker_context_reserves

    policy = receipts.opened["compaction"]
    source = receipts.opened["llmcore_session_id"]
    worker = receipts.worker if receipts.stream_category == "swarm-turn" else None
    state = await asyncio.to_thread(
        _previous_state, receipts.journal, receipts.workspace, receipts.parent, source,
        worker=receipts.stream_category == "swarm-turn",
    )
    latest, head, previous, pin = state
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
                route_options["pool"] = receipts.pool
                if worker is None:
                    route_options["pool_input_limit"] = receipts.opened.get("pool_input_limit", 0)
            elif route := receipts.opened.get("budget_route"):
                from wairu.sessions.swarm_routes import MemberRoute

                admitted = MemberRoute(**route)
                if quote := admitted.openrouter_quote:
                    route_options["windows"] = [{
                        "instance": admitted.instance, "model": admitted.model, "window": quote["input_limit"],
                    }]
                else:
                    route_options["target"] = admitted.target
            elif worker and worker.route:
                route_options["target"] = worker.route.target
            if worker and (reserves := worker_context_reserves(receipts.opened)):
                route_options.update(
                    context_reserves=reserves, response_token_reserve=receipts.opened.get("response_token_reserve"),
                )
            measure = await _measure(
                client, session, before_handoff, provider=provider, model=model, tools=tools,
                prompt=prompt, guidance=guidance, attachments=attachments,
                byte_watermark=policy.get("opening_threshold_bytes"),
                **route_options,
            )
        except (ValueError, LLMCoreError):
            measure = None
        continuation = bool(worker and (receipts.iteration > 0 or (
            worker.forked and worker.checkout is not None and "checkpoint" in worker.checkout.binding
            and "worktree_continuation_evidence" in policy
        )))
        above = measure is not None and _above_watermark(policy, measure, continuation=continuation)
        replacement = None
        if measure is not None and worker and not worker.guarded and policy.get("opening_tokenizer") == "provider":
            tokenizer = worker_history_tokenizer(client, receipts, {"tools": tools})
            if tokenizer is not None:
                count_opening = partial(_count_opening, tokenizer, policy["opening_tokenizer_timeout_ms"],
                                        session, prompt, guidance, attachments)
                before, fallback = await count_opening(before_handoff)
            else:
                before, fallback = None, "unavailable"
            if before is None:
                measure["tokenizer_fallback"] = fallback
            else:
                replacement = partial(_rendered_replacement_pressure, measure, count_opening=count_opening)
                measure = _rendered_opening_pressure(measure, before)
                above = _above_watermark(policy, measure, continuation=continuation)
        if measure is None:
            decision = {"outcome": "budget_unavailable"}
        elif above:
            decision = await _automatic_candidate(
                client, receipts, policy, measure, source, state, session=session, tools=tools, replacement=replacement,
            )
        else:
            decision = {"outcome": "below_watermark", **measure}
    await receipts.add("context.pressure", "launch", **decision)
