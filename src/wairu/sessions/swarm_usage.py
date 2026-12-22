"""Attribute local spending and observed tokens to admitted swarm members."""

from __future__ import annotations

import json
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path
from uuid import UUID

from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING
from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.process_jobs import ProcessJobs, job_command_digest
from wairu.sessions.provider_latency import coordination_latency_lines, coordination_provider_latency
from wairu.sessions.recorded_provider import (
    compare_input_tokens,
    format_input_comparison,
    provider_diagnostic_lines,
    provider_outcomes_in,
    provider_outcomes_for_turn_in,
    provider_summary,
    recorded_buffered_no_send,
    valid_provider_outcome,
)
from wairu.sessions.spending import BudgetLedger, format_usd, managed_charge_options
from wairu.sessions.swarm_job_notices import owned_background_batches, review_job_snapshot
from wairu.sessions.swarm_nested import nested_parent_start
from wairu.sessions.swarm_parent import coding_parent_start
from wairu.sessions.swarm_retry import WORKER_RETRY_SOURCE_CHANGED
from wairu.sessions.swarm_routes import MemberRoute, manifest_routes
from wairu.sessions.swarm_scheduling import refused_worker_dispatches_in, worker_request_waited_without_dispatch
from wairu.sessions.swarm_streams import recorded_worker_cost_estimate, valid_worker_provider_usage
from wairu.sessions.swarm_submissions import operator_admission
from wairu.sessions.swarm_timeline import swarm_batch_events, swarm_reader, swarm_worker_turns
from wairu.sessions.swarm_tool_activity import (
    combine_swarm_tool_activity,
    swarm_proposal_rejection_lines,
    swarm_tool_activity_in,
    swarm_tool_result_lines,
)
from wairu.sessions.swarm_wake import recorded_wake_source
from wairu.sessions.swarm_worktrees import member_worktrees
from wairu.sessions.tool_inventory_receipts import _event_body
from wairu.sessions.turn_usage import valid_model_usage
from wairu.sessions.usage import UsageRoute, format_estimated_cost, format_reported_fees, nonnegative_usd
from wairu.sessions.usage import format_token_sources as format_swarm_token_sources

SWARM_USAGE = "wairu.swarm.usage.v1"
SWARM_TREE_USAGE = "wairu.swarm.tree_usage.v1"
SWARM_TREE_USAGE_CAPABILITY = "swarm.usage.tree"
_OWNER = re.compile(r"generation/([1-9][0-9]*)/member/([1-9][0-9]*)")
_HELD = {"reserved", "started", "unknown"}
_UNCONFIRMED = {"started", "unknown"}
_ASSIGNMENT_LABELS = {
    "completed": "completed", "failed": "failed", "cancelled": "cancelled",
    "started": "started without result", "queued": "awaiting start",
    "unresolved": "closed without result", "superseded": "superseded without result",
}
_AWAITING_RESULT = {"queued", "started"}
_BUFFERED_END = {
    "attempt.settled": "observed",
    "attempt.reconciled": "reconciled",
    "attempt.not_sent": "not_sent",
    "attempt.capacity_retry": "not_sent",
    "attempt.undispatched_retry": "not_sent",
    "attempt.input_changed": "not_sent",
    "attempt.feedback_input_changed": "not_sent",
    "attempt.context_rejected": "context_rejected",
    "attempt.owner_retry": "unconfirmed",
    "attempt.buffered_retry": "unconfirmed",
    "attempt.buffered_unsent_retry": "not_sent",
}
_CONVERSATION_SWARMS = f"""
    WITH roots AS MATERIALIZED (
        SELECT DISTINCT batch.id, batch.parent
        FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
        JOIN events effect ON effect.stream=s.id AND effect.kind='effect.started'
        JOIN streams batch ON batch.id=json_extract(effect.body,'$.proof.swarm.batch')
          AND batch.workspace=s.workspace AND batch.category='swarm'
        WHERE s.workspace=:workspace AND s.parent=:parent AND {INTERACTIVE_TURN}
          AND (:turn IS NULL OR s.id=:turn)
        UNION
        SELECT batch.id, batch.parent
        FROM streams s JOIN events effect ON effect.stream=s.id AND effect.kind='darwin.checkpoint'
        JOIN streams batch ON batch.id=json_extract(effect.body,'$.darwin_effect.swarm.batch')
          AND batch.workspace=s.workspace AND batch.category='swarm'
        WHERE s.workspace=:workspace AND s.parent=:parent
          AND (s.category='{INTERACTIVE_DARWIN_RECORDING}' OR (:turn IS NOT NULL AND s.category='{DARWIN_RECORDING}'))
          AND (:turn IS NULL OR s.id=:turn) AND json_extract(effect.body,'$.darwin_effect.state')='started'
    )
    SELECT batch.id, opening.body, roots.id AS root
    FROM streams batch JOIN events opening ON opening.stream=batch.id AND opening.seq=1
    JOIN roots ON roots.parent=batch.parent AND roots.id=coalesce(
        json_extract(opening.body,'$.parent_effect.root_batch'),
        json_extract(opening.body,'$.wake_ancestry.root_batch'), batch.id
    )
    WHERE batch.workspace=:workspace AND batch.category='swarm' AND opening.kind='batch.opened'
    ORDER BY opening.rowid
"""


def _token_pair(usage, input_field, output_field):
    if not isinstance(usage, dict):
        return None
    prompt, completion = usage.get(input_field), usage.get(output_field)
    if type(prompt) is int and type(completion) is int and min(prompt, completion) >= 0:
        return {"input_tokens": prompt, "output_tokens": completion}
    return None


def _label(value) -> str | None:
    return value if isinstance(value, str) and len(value) <= 240 and value.isprintable() else None


def _route(fields: dict) -> dict:
    return {key: value for key in ("provider", "configured_instance", "model", "reported_model")
            if (value := _label(fields.get(key)))}


def _pool_input_refusal(body):
    rejection = body["rejection"]
    preparation = rejection.get("preparation_source")
    return {
        "provider": rejection["provider"], "configured_instance": rejection["instance"],
        "model": rejection["model"],
        "reason": "phase_preparation_limit" if preparation else "phase_input_limit",
        **({"preparation_source": preparation} if preparation else {}),
    }


def _ledger_route(quote, admitted):
    route = _route(quote)
    tariff = route.get("provider")
    instance, model = route.get("configured_instance"), route.get("model")
    provider = tariff
    # A card's pricing namespace can be the instance name. Recover the
    # adapter from the saved admission so old holds group with later replies.
    if isinstance(admitted, MemberRoute) and instance is not None:
        if (instance, model) == (admitted.instance, admitted.model) and tariff in (instance, admitted.provider):
            provider = admitted.provider
    elif isinstance(admitted, CodingPool):
        for offer in admitted.offers:
            if (instance, model, tariff) == (offer["instance"], offer["model"], offer["quote"]["provider"]):
                provider = offer["provider"]
                break
    if provider != tariff:
        route.update(provider=provider, tariff_provider=tariff)
    return route


def _ledger_rows(db, receipt, manifest, starts):
    prefix = f"swarm/{receipt.id}/"
    ledger = BudgetLedger(receipt.journal, receipt.workspace)
    routes = manifest_routes(manifest)
    for row in ledger.status_in(db, manifest["budget_id"], attempts=True, owner_prefix=prefix)["attempts"]:
        match = _OWNER.fullmatch(row["owner"].removeprefix(prefix))
        if not match:
            raise ValueError("Invalid swarm spending owner")
        generation, member = (int(value) for value in match.groups())
        if (member, generation) not in starts:
            raise ValueError("Swarm spending owner has no corresponding member start")
        state = row["state"]
        yield {
            "member": member, "generation": generation, "source": "ledger",
            "id": row["id"], "batch_start_sequence": starts[member, generation]["sequence"], "state": state,
            **_ledger_route(row["quote"], routes[member - 1] if routes else None),
            "ceiling": row["ceiling"], "settled": row["settled"],
            "held": row["ceiling"] if state in _HELD else 0,
            "unconfirmed_hold": row["ceiling"] if state in _UNCONFIRMED else 0,
            "usage": _token_pair((row["receipt"] or {}).get("usage"), "prompt_tokens", "completion_tokens"),
        }


def _dispatch_refusal_row(ordinal, stream, event, admission, worker, refusal):
    body = event["body"]
    streamed = body["completion"]["stream"] if worker.engine is not None else worker.native_stream
    row = {
        "member": ordinal, "generation": body["worker_generation"], "source": "stream_step" if streamed else "buffered_step",
        "turn_id": stream, "step": body["step"],
        "start_sequence": event["seq"], "batch_start_sequence": admission["sequence"], "state": "not_sent", "usage": None,
        **refusal,
    }
    if worker.engine is not None:
        row["darwin_phase"] = body["darwin_input"]["operation"]
    _admitted_route_fallback(row, worker.route)
    return row


def _provider_usage(body):
    observation = body.get("model_usage")
    if observation is None and "model_usage" not in body:
        return None
    if not valid_model_usage(observation):
        raise ValueError("Invalid recorded worker model usage")
    if observation["source"] == "provider-reported":
        return observation["fields"]
    return None


def _worker_request(observation, ordinal, start, stream, event, refusal=None):
    return {
        "member": ordinal, "generation": start["generation"], "batch_start_sequence": start["sequence"],
        "turn_id": stream, **(observation if observation is not None else {
            "attempt_sequence": event["seq"], "step": event["body"]["step"], "observed_routes": 0, "routes": [],
        }), **({"dispatch_refusal": refusal["reason"]} if refusal else {}),
    }


def _guarded_rows(db, receipt, manifest, starts, turns, *, worktree_members, provider_requests=None, compare_input=False,
                  include_unobserved=False):
    journal, workspace = receipt.journal, receipt.workspace
    spending = BudgetLedger(journal, workspace)
    ledger = {row["id"]: row for row in _ledger_rows(db, receipt, manifest, starts)}
    unsent_phases = []
    for ordinal, origin, _iteration, stream, _, worker in turns:
        managed = isinstance(worker.route, MemberRoute) and worker.route.openrouter_quote is not None
        pool = worker.route if isinstance(worker.route, CodingPool) else None
        observations = provider_outcomes_for_turn_in(db, stream) if compare_input or provider_requests is not None else {}
        start = None
        phase_charges = {}
        pool_refused = False
        dispatch_refused = False
        refusals = refused_worker_dispatches_in(db, workspace, receipt.id, ordinal, stream) if ordinal in worktree_members else {}
        candidates = []
        for event in journal.replay_in(db, workspace, "swarm-turn", stream):
            kind, body = event["kind"], event["body"]
            if kind == "attempt.started":
                start = event
                pool_refused = False
                observation = observations.get(event["seq"])
                generation = body.get("worker_generation")
                admission = starts.get((ordinal, generation)) if type(generation) is int else None
                dispatch_refused = refusals.get((generation, event["seq"]))
                key = (body.get("completion") or {}).get("key")
                candidates = pool.attempt_ids(key) if pool and key else [key]
                if dispatch_refused:
                    if admission is None or admission.get("origin") != origin or any(item in ledger for item in candidates):
                        raise ValueError("A refused worker dispatch conflicts with its admission or spending receipt")
                    unsent_phases.append(_dispatch_refusal_row(ordinal, stream, event, admission, worker, dispatch_refused))
                if worker.engine is not None:
                    phase_charges = {candidate: ledger[candidate] for candidate in candidates if candidate in ledger}
                    for charge in phase_charges.values():
                        if (admission is None or admission.get("origin") != origin
                                or charge["member"] != ordinal or charge["generation"] != generation
                                or "start_sequence" in charge):
                            raise ValueError("Darwin charge has no matching worker phase")
                        charge.update(turn_id=stream, start_sequence=event["seq"], step=body["step"],
                                      darwin_phase=body["darwin_input"]["operation"])
                if provider_requests is not None and (observation is not None or include_unobserved):
                    if admission is None or admission.get("origin") != origin:
                        if observation is not None:
                            raise ValueError("Worker provider observation has no matching admission")
                    else:
                        provider_requests.append(_worker_request(observation, ordinal, admission, stream, event, dispatch_refused))
            elif (
                kind == "attempt.pool_input_refused"
                or (kind == "attempt.context_rejected" and body.get("request_not_sent") is True
                    and "input_limit" in body.get("rejection", {}) and "pool_refusal_sequence" not in body)
                or (worker.engine is not None and kind in {
                    "attempt.capacity_retry", "attempt.undispatched_retry", "attempt.owner_retry",
                    "attempt.context_rejected", "context.retry.stopped",
                })
            ):
                opening = start["body"] if start else {}
                generation = opening.get("worker_generation")
                admission = starts.get((ordinal, generation)) if type(generation) is int else None
                if (not start or body["attempt_sequence"] != start["seq"] or body["step"] != opening.get("step")
                        or admission is None or admission.get("origin") != origin):
                    raise ValueError("The native refusal or retry has no matching worker request")
                member_refusal = kind == "attempt.pool_input_refused"
                state = "not_sent" if member_refusal or kind == "context.retry.stopped" else _BUFFERED_END[kind]
                if phase_charges and not member_refusal:
                    for charge in phase_charges.values():
                        charge.update(phase_state=state, end_sequence=event["seq"])
                local_context = member_refusal or (kind == "attempt.context_rejected" and body.get("request_not_sent") is True
                                                   and "pool_refusal_sequence" not in body)
                pool_refused = pool_refused or member_refusal
                if not dispatch_refused and (local_context or (state == "not_sent" and not phase_charges and not pool_refused)):
                    row = {
                        "member": ordinal, "generation": generation, "source": "stream_step", "turn_id": stream,
                        "step": body["step"], "start_sequence": start["seq"], "end_sequence": event["seq"],
                        "batch_start_sequence": admission["sequence"], "state": "not_sent", "usage": None,
                        **({"darwin_phase": opening["darwin_input"]["operation"]} if worker.engine is not None else {}),
                    }
                    if local_context:
                        row.update(_pool_input_refusal(body))
                    else:
                        _admitted_route_fallback(row, worker.route)
                    unsent_phases.append(row)
            elif kind in ("attempt.settled", "attempt.reconciled"):
                usage = _provider_usage(body)
                estimate = recorded_worker_cost_estimate(body)
                if managed and usage is None:
                    raise ValueError("Managed OpenRouter worker reply lacks provider usage")
                if worker.engine is None and usage is None and estimate is None:
                    continue
                spend = body["spend"]
                charge = ledger.get(spend["attempt"], {})
                opening = start["body"] if start else {}
                generation = charge.get("generation")
                key = opening.get("completion", {}).get("key")
                offer = pool.offer(spend) if pool and worker.engine is not None else None
                serving_provider = offer["provider"] if offer else charge.get("provider")
                if (not start or body.get("attempt_sequence", start["seq"]) != start["seq"]
                        or body["step"] != opening.get("step") or generation != opening.get("worker_generation")
                        or starts.get((ordinal, generation), {}).get("origin") != origin
                        or charge.get("member") != ordinal or charge.get("state") != "settled"
                        or spend["attempt"] not in candidates
                        or spend["model"] != charge["model"]
                        or _token_pair(spend, "prompt_tokens", "completion_tokens") != charge["usage"]
                        or (usage is not None and (
                            _token_pair(usage, "prompt_tokens", "completion_tokens") != charge["usage"]
                            or (serving_provider is not None and usage.get("provider") != serving_provider)
                            or any(usage.get(key) != charge[key] for key in ("configured_instance", "model")
                                   if key in charge)
                        )) or (("start_sequence" in charge) if worker.engine is None else (
                            phase_charges.get(spend["attempt"]) is not charge or "end_sequence" in charge
                        ))):
                    raise ValueError("Worker model usage does not match its spending receipt")
                if managed:
                    counters = {key: spend[key] for key in ("prompt_tokens", "completion_tokens")}
                    spending.check_settled(
                        db, manifest["budget_id"], worker.owner(generation), spend["attempt"], spend["model"], counters,
                        **managed_charge_options(worker.route, spend),
                    )
                    if usage.get("reported_cost_usd") != float(spend["reported_fee_usd"]):
                        raise ValueError("Worker reported fee differs from its managed OpenRouter settlement")
                if offer:
                    pool.require_spend(spend, key)
                    spending.check_settled(
                        db, manifest["budget_id"], worker.owner(generation), spend["attempt"], spend["model"],
                        {key: spend[key] for key in ("prompt_tokens", "completion_tokens")}, quote=offer["quote"],
                    )
                charge.update(turn_id=stream, start_sequence=start["seq"], step=body["step"])
                if worker.engine is not None:
                    charge.update(phase_state=_BUFFERED_END[kind], end_sequence=event["seq"])
                    for other in phase_charges.values():
                        if other is not charge and other["state"] in _UNCONFIRMED:
                            other.update(phase_state="unconfirmed", end_sequence=event["seq"])
                if estimate is not None:
                    charge["estimated_cost_usd"] = estimate
                if usage is not None:
                    charge.update(provider_usage=usage, token_source="provider")
                    if pair := compare_input_tokens(observations.get(start["seq"]), usage):
                        charge["input_comparison"] = pair
    return [*ledger.values(), *unsent_phases]


def _admitted_route_fallback(pending, route):
    # A recorded worker step whose usage carries no route evidence still belongs
    # to the immutable admitted MemberRoute. Only fill the missing reporting
    # keys; never invent a serving route or a token sample.
    if isinstance(route, MemberRoute) and route.instance is not None and \
            not UsageRoute.observed(pending.get("provider"), pending.get("model"), pending.get("configured_instance")):
        labels = _route({"provider": route.provider, "configured_instance": route.instance, "model": route.model})
        if len(labels) == 3:
            pending.update(labels)
            pending["route_source"] = "admitted"


def _worker_step_rows(db, receipt, starts, turns, member_deadlines, generation_deadlines, *, worktree_members,
                      provider_requests=None, compare_input=False,
                      include_unobserved=False):
    journal, workspace = receipt.journal, receipt.workspace
    for ordinal, origin, iteration, stream, _, worker in turns:
        observations = provider_outcomes_for_turn_in(db, stream) if compare_input or provider_requests is not None else {}
        refusals = refused_worker_dispatches_in(db, workspace, receipt.id, ordinal, stream) if ordinal in worktree_members else {}
        pending = None
        deadline = None
        for event in journal.replay_in(db, workspace, "swarm-turn", stream):
            seq, kind, body = event["seq"], event["kind"], event["body"]
            if kind == "attempt.started":
                generation, step = body.get("worker_generation"), body.get("step")
                start = starts.get((ordinal, generation), {}) if type(generation) is int else {}
                if (pending is not None or start.get("origin") != origin
                        or type(step) is not int or step < 0):
                    raise ValueError("Model usage has no matching worker admission")
                observation = observations.get(seq)
                refusal = refusals.get((generation, seq))
                if provider_requests is not None and (observation is not None or include_unobserved):
                    provider_requests.append(_worker_request(observation, ordinal, start, stream, event, refusal))
                darwin_phase = body.get("darwin_input") if worker.engine is not None else None
                streamed = body["completion"]["stream"] if darwin_phase else worker.native_stream
                pending = {
                    "member": ordinal, "generation": generation,
                    "source": "stream_step" if streamed else "buffered_step",
                    "origin": origin, "iteration": iteration, "turn_id": stream, "step": step,
                    "start_sequence": seq, "batch_start_sequence": start["sequence"],
                    "state": "unconfirmed", "usage": None,
                }
                if darwin_phase:
                    pending["darwin_phase"] = darwin_phase["operation"]
                if refusal:
                    pending.update(state="not_sent", **refusal)
                deadline = None
                if body.get("capacity_queue") is True:
                    deadline = member_deadlines.get((ordinal, generation)) or generation_deadlines.get(generation)
            elif kind in _BUFFERED_END:
                if not pending or pending["step"] != body.get("step") or (
                    "attempt_sequence" in body and body["attempt_sequence"] != pending["start_sequence"]
                ):
                    raise ValueError("Model usage does not match its recorded worker attempt")
                state = _BUFFERED_END[kind]
                if pending.get("reason") in {"draft_check_changed", WORKER_RETRY_SOURCE_CHANGED}:
                    if kind in {"attempt.settled", "attempt.reconciled"}:
                        raise ValueError("A refused worker dispatch conflicts with its model reply receipt")
                    state = "not_sent"
                if kind in {"attempt.context_rejected", "context.retry.stopped"} and body.get("request_not_sent", body.get("not_sent")) is True:
                    state = "not_sent"
                    if kind == "attempt.context_rejected" and (
                        worker.engine is not None or "input_limit" in body.get("rejection", {})
                    ):
                        pending.update(_pool_input_refusal(body))
                pending.update(state=state, end_sequence=seq)
                if kind == "attempt.capacity_retry" and deadline:
                    pending.update(deadline_scope="route_queue", batch_deadline_sequence=deadline)
                if kind in ("attempt.settled", "attempt.reconciled"):
                    usage = body.get("worker_usage")
                    if not isinstance(usage, dict):
                        raise ValueError("Worker settlement has no usage receipt")
                    legacy = body.get("worker_provider_usage")
                    if "worker_provider_usage" in body and not valid_worker_provider_usage(legacy):
                        raise ValueError("Invalid recorded provider token counts")
                    observed = _provider_usage(body) or legacy
                    pending.update(_route({**usage, **(observed or {})}),
                                   usage=_token_pair(observed or usage, "prompt_tokens", "completion_tokens"))
                    if (estimate := recorded_worker_cost_estimate(body)) is not None:
                        pending["estimated_cost_usd"] = estimate
                    if observed:
                        pending["token_source"] = "provider"
                        pending["provider_usage"] = observed
                        if pair := compare_input_tokens(observations.get(pending["start_sequence"]), observed):
                            pending["input_comparison"] = pair
                _admitted_route_fallback(pending, worker.route)
                yield pending
                pending = None
        if pending is not None:
            if pending["state"] != "not_sent" and deadline and worker_request_waited_without_dispatch(
                db, workspace, receipt.id, pending["generation"], ordinal, stream, pending["start_sequence"],
            ):
                pending.update(state="not_sent", deadline_scope="route_queue", batch_deadline_sequence=deadline)
            elif pending["source"] == "buffered_step" and worker.engine is None and isinstance(worker.route, MemberRoute):
                observed = observations.get(pending["start_sequence"]) or provider_outcomes_in(
                    db, stream, attempt_sequence=pending["start_sequence"], step=pending["step"],
                )
                if recorded_buffered_no_send(observed, worker.route.instance or worker.route.provider, worker.route.model):
                    pending["state"] = "not_sent"
            _admitted_route_fallback(pending, worker.route)
            yield pending


def _legacy_rows(events, roster, starts):
    for event, entry in zip(events, roster, strict=True):
        if entry["kind"] != "member.result":
            continue
        member, generation = entry["member"], entry["generation"]
        if "origin" in starts.get((member, generation), {}):
            # The result in a recovered generation can include replayed usage.
            # Native steps already account for those calls at their dispatch.
            continue
        result = event["body"]["result"]
        usage = result.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        tokens = _token_pair(usage, "input_tokens", "output_tokens")
        if tokens and not any(tokens.values()) and not usage.get("metered_calls"):
            tokens = None  # Legacy workers also used zero as an unavailable tally.
        yield {
            "member": member, "generation": generation, "source": "member_result",
            "result_sequence": entry["sequence"], "state": entry["outcome"], "usage": tokens,
            **({"partial": True} if usage.get("partial") or usage.get("unmetered_calls") else {}),
        }


def _input_comparison_totals(rows):
    samples = [row["input_comparison"] for row in rows if "input_comparison" in row]
    if samples:
        return {"input_comparison": {
            "paired_requests": len(samples),
            **{key: sum(pair[key] for pair in samples)
               for key in ("input_bytes", "estimated_input_tokens", "reported_input_tokens")},
        }}
    return {}


def _upstream_totals(rows):
    grouped = defaultdict(list)
    for row in rows:
        if upstream := row.get("provider_usage", {}).get("upstream_provider"):
            grouped[upstream].append(row)
    totals = []
    for label, attempts in sorted(grouped.items()):
        usages = [row["provider_usage"] for row in attempts]
        fees = [usage["reported_cost_usd"] for usage in usages if "reported_cost_usd" in usage]
        totals.append({
            "provider": label, "reports": len(usages),
            "input_tokens": sum(usage["prompt_tokens"] for usage in usages),
            **({"reported_fees_usd": nonnegative_usd(sum(fees)), "fee_calls": len(fees)} if fees else {}),
            **_input_comparison_totals(attempts),
        })
    return totals


def _totals(rows: list[dict], metered: bool) -> dict:
    samples = [row["usage"] for row in rows if row["usage"] is not None]
    sources = Counter(row.get("token_source", "ledger" if row["source"] == "ledger" else "recorded")
                      for row in rows if row["usage"] is not None)
    observed = [row["provider_usage"] for row in rows if "provider_usage" in row]
    fees = [usage["reported_cost_usd"] for usage in observed if "reported_cost_usd" in usage]
    estimates = [row["estimated_cost_usd"] for row in rows if "estimated_cost_usd" in row]
    cached = [usage["cached_tokens"] for usage in observed if 0 <= usage.get("cached_tokens", -1) <= usage["prompt_tokens"]]
    reasoning = [usage["reasoning_tokens"] for usage in observed
                 if 0 <= usage.get("reasoning_tokens", -1) <= usage["completion_tokens"]]
    return {
        "states": dict(Counter(row["state"] for row in rows)),
        "usage_entries": len(rows), "usage_samples": len(samples),
        "token_sources": dict(sources),
        "partial_entries": sum(row.get("partial", False) for row in rows),
        **_input_comparison_totals(rows),
        **({"upstream_providers": upstreams} if (upstreams := _upstream_totals(rows)) else {}),
        **({"reported_fees_usd": nonnegative_usd(sum(fees)), "fee_calls": len(fees)} if fees else {}),
        **({"estimated_cost_usd": nonnegative_usd(sum(estimates)), "priced_calls": len(estimates)} if estimates else {}),
        **({"cached_input_tokens": sum(cached), "cached_input_samples": len(cached)} if cached else {}),
        **({"reasoning_tokens": sum(reasoning), "reasoning_samples": len(reasoning)} if reasoning else {}),
        **{key: sum(sample[key] for sample in samples) if samples else None
           for key in ("input_tokens", "output_tokens")},
        **{key: sum(row[key] or 0 for row in rows if row["source"] == "ledger") if metered else None
           for key in ("settled", "held", "unconfirmed_hold")},
    }


def _assignment_outcomes(roster, member, generation) -> dict[str, int]:
    """Project the admitted assignments, including those with no model receipt."""
    current, states = {}, {}
    for event in roster:
        kind, version = event["kind"], event["generation"]
        if kind in {"batch.opened", "batch.resumed"}:
            selected = range(1, event["roster_size"] + 1) if kind == "batch.opened" else event["selected_members"]
            for ordinal in selected:
                previous = current.get(ordinal)
                if states.get(previous) in _AWAITING_RESULT:
                    states[previous] = "superseded"
                current[ordinal] = ordinal, version
                states[ordinal, version] = "queued"
        elif kind == "member.started":
            states[event["member"], version] = "started"
        elif kind == "member.result":
            states[event["member"], version] = event["outcome"]
        elif kind == "batch.closed":
            for assignment in current.values():
                if states[assignment] in _AWAITING_RESULT:
                    states[assignment] = "unresolved"
    return dict(Counter(state for (ordinal, version), state in states.items()
                        if (member is None or ordinal == member) and (generation is None or version == generation)))


def format_assignment_outcomes(states: dict[str, int]) -> str:
    return " · ".join(f"{states[state]:,} {label}" for state, label in _ASSIGNMENT_LABELS.items() if states.get(state))


def _batch_usage_in(db, receipt, member=None, generation=None, *, provider_requests=None, compare_input=False,
                    include_unobserved=False, include_tool_results=False):
    events, manifest, roster, starts = swarm_batch_events(db, receipt, member)
    latest = roster[-1]["generation"]
    if generation is not None and (type(generation) is not int or not 1 <= generation <= latest):
        raise ValueError("Unknown generation in this swarm")
    budget = manifest.get("budget_id")
    turns = swarm_worker_turns(receipt.journal, db, receipt, manifest, starts, member, {})
    worktree_members = {ordinal for ordinal, worktree in enumerate(member_worktrees(manifest) or (), 1) if worktree}
    observation_options = {"provider_requests": provider_requests, "compare_input": compare_input,
                           "include_unobserved": include_unobserved, "worktree_members": worktree_members}
    if budget is not None:
        rows = _guarded_rows(db, receipt, manifest, starts, turns, **observation_options)
    else:
        member_deadlines = {(entry["member"], entry["generation"]): entry["sequence"] for entry in roster
                            if entry["kind"] == "member.result" and entry["outcome"] == "timed_out"}
        generation_deadlines = {entry["generation"]: entry["sequence"] for entry in roster
                                if entry["kind"] == "batch.closed" and entry.get("outcome") == "timed_out"}
        rows = [*_worker_step_rows(db, receipt, starts, turns, member_deadlines, generation_deadlines,
                                  **observation_options), *_legacy_rows(events, roster, starts)]
    return {
        "through_seq": roster[-1]["sequence"], "current_generation": latest, "budget_id": budget,
        "assignments": _assignment_outcomes(roster, member, generation),
        **(swarm_tool_activity_in(db, receipt.id, starts, turns, member=member, generation=generation)
           if include_tool_results else {}),
    }, rows


def swarm_attempts_in(db, journal, workspace, batch):
    return _batch_usage_in(db, swarm_reader(journal, db, workspace, batch))


def _tree_usage_in(db, journal, workspace, batch, provider_requests):
    from wairu.sessions.swarm_tree import swarm_tree_in

    tree = swarm_tree_in(db, journal, workspace, batch, all_wakes=True)
    root_id = tree["root_batch"]
    batches, identities, attempts = [], {}, []
    assignments = Counter()
    for node in tree["nodes"]:
        child = node["batch_id"]
        requests = []
        receipt = swarm_reader(journal, db, workspace, child)
        identity, rows = _batch_usage_in(
            db, receipt, provider_requests=requests, compare_input=True,
            include_unobserved=True, include_tool_results=True,
        )
        identities[child] = identity
        if identity["budget_id"] != identities[root_id]["budget_id"]:
            raise ValueError("A recorded branch has a different spending budget from its root")
        assignments.update(identity["assignments"])
        attempts.extend({**row, "batch_id": child} for row in rows)
        provider_requests.extend({**row, "batch_id": child} for row in requests)
        parent, wake = node["parent"], node.get("wake")
        batches.append({
            "batch_id": child, "depth": node["depth"], "state": node["state"],
            "through_seq": identity["through_seq"], "current_generation": identity["current_generation"],
            "member_count": node["member_count"], "assignments": identity["assignments"],
            **({"parent_batch": parent.get("parent_batch", root_id)} if parent else {}),
            **({"wake_source_batch": wake["parked"].split("/", 1)[0]} if wake else {}),
            **_totals(rows, identity["budget_id"] is not None),
        })
    return {
        **identities[batch], **combine_swarm_tool_activity(identities.values()),
        "assignments": dict(assignments), "tree": {"root_batch": root_id, "batches": batches},
    }, attempts


def read_swarm_usage(journal, workspace: str, batch: str, *, member=None, generation=None, details=False, tree=False) -> dict:
    if tree and (member is not None or generation is not None):
        raise ValueError("Tree usage includes all branches. Use member and generation filters on an individual batch.")
    batch = UUID(batch).hex
    provider_requests = []
    with journal.transaction() as db:
        db.execute("BEGIN")
        if tree:
            identity, rows = _tree_usage_in(db, journal, workspace, batch, provider_requests)
        else:
            receipt = swarm_reader(journal, db, workspace, batch)
            identity, rows = _batch_usage_in(
                db, receipt, member, generation, provider_requests=provider_requests, compare_input=True,
                include_unobserved=True, include_tool_results=True,
            )
    provider_requests = [row for row in provider_requests if generation is None or row["generation"] == generation]
    timing = coordination_provider_latency((
        {"request_sequence": row["attempt_sequence"], **{key: row[key] for key in (
            "turn_id", "step", "member", "generation", "batch_start_sequence",
        )}, **({"batch_id": row["batch_id"]} if tree else {})}, row,
    ) for row in provider_requests)
    metered = identity["budget_id"] is not None
    groups = defaultdict(list)
    selected = []
    for row in rows:
        if (member is None or row["member"] == member) and (generation is None or row["generation"] == generation):
            groups[row.get("batch_id", batch), row["member"], row["generation"]].append(row)
            selected.append(row)
    return {
        "schema": SWARM_TREE_USAGE if tree else SWARM_USAGE, "batch_id": batch, **identity,
        "member": member, "generation": generation,
        "metered": metered, "unit": "nanoUSD" if metered else None,
        **_totals(selected, metered),
        "members": [
            {"member": ordinal, "generation": version, **({"batch_id": child} if tree else {}),
             **_totals(entries, metered)}
            for (child, ordinal, version), entries in sorted(groups.items())
        ],
        "routes": _swarm_route_records(_swarm_route_totals(selected)),
        **({"provider_latency": timing} if provider_requests else {}),
        **({
            "attempts": selected,
            "provider_requests": [row for row in provider_requests if row["observed_routes"] or "failure" in row],
        } if details else {}),
    }


def valid_swarm_provider_requests(rows, member, generation, through_seq):
    if not isinstance(rows, list):
        return False
    coordinates = {"member", "generation", "batch_start_sequence", "turn_id"}
    try:
        return all(
            isinstance(row, dict)
            and UUID(row["turn_id"]).hex == row["turn_id"]
            and all(type(row[key]) is int and row[key] > 0 for key in coordinates - {"turn_id"})
            and row["batch_start_sequence"] <= through_seq
            and type(row["attempt_sequence"]) is int and row["attempt_sequence"] > 1
            and (member is None or row["member"] == member)
            and (generation is None or row["generation"] == generation)
            and ("dispatch_refusal" not in row or row["dispatch_refusal"] in (WORKER_RETRY_SOURCE_CHANGED, "draft_check_changed"))
            and valid_provider_outcome(
                {k: v for k, v in row.items() if k not in coordinates and k != "dispatch_refusal"},
                attempt_sequence=row["attempt_sequence"], step=row["step"],
            )
            for row in rows
        )
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def valid_swarm_tree_usage(report, batch, *, details):
    """Validate tree coordinates before consuming a paged companion report."""
    try:
        tree = report["tree"]
        nodes = tree["batches"]
        if (report["schema"] != SWARM_TREE_USAGE or report["batch_id"] != batch
                or report["member"] is not None or report["generation"] is not None
                or not isinstance(nodes, list) or not nodes or nodes[0]["batch_id"] != tree["root_batch"]):
            return False
        by_batch = {}
        for node in nodes:
            child = node["batch_id"]
            if (UUID(child).hex != child or child in by_batch
                    or any(type(node[key]) is not int or node[key] < 1
                           for key in ("through_seq", "current_generation", "member_count"))):
                return False
            by_batch[child] = node
        if (by_batch[batch]["through_seq"] != report["through_seq"]
                or by_batch[batch]["current_generation"] != report["current_generation"]):
            return False
        sections = ("attempts", "provider_requests")
        if any((name in report) != details for name in sections):
            return False
        for name in ("members", *(sections if details else ())):
            entries = report[name]
            if not isinstance(entries, list):
                return False
            for row in entries:
                node = by_batch[row["batch_id"]]
                if (type(row["member"]) is not int or not 1 <= row["member"] <= node["member_count"]
                        or type(row["generation"]) is not int or not 1 <= row["generation"] <= node["current_generation"]):
                    return False
                if (name == "provider_requests" and not valid_swarm_provider_requests(
                    [{key: value for key, value in row.items() if key != "batch_id"}], None, None, node["through_seq"],
                )):
                    return False
        return True
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def _parent_batches(db, journal, workspace, parent, turn_id):
    for row in db.execute(_CONVERSATION_SWARMS, {"workspace": workspace, "parent": parent, "turn": turn_id}):
        receipt = swarm_reader(journal, db, workspace, row["id"])
        opening = json.loads(row["body"])
        if receipt.id == row["root"]:
            effect = opening["parent_effect"]
            if turn_id is not None and effect["turn"] != turn_id:
                raise ValueError("Swarm was admitted by a different recorded turn")
            coding_parent_start(db, receipt, effect, opened=opening)
        elif "wake_ancestry" in opening:
            recorded_wake_source(db, receipt, opening)
        else:
            nested_parent_start(db, receipt, opening["parent_effect"])
        yield receipt, row["root"]


def _goal_batches(db, journal, workspace, parent):
    from wairu.sessions.goal_rounds import require_goal_effect
    from wairu.sessions.verified_goals import _stream

    rows = db.execute("""
        SELECT batch.id, opening.kind, opening.digest, opening.body, round.seq AS admission,
               round.kind AS goal_kind, round.digest AS goal_digest, round.body AS goal_body
        FROM streams goal JOIN events round ON round.stream=goal.id AND round.kind='goal.round.opened'
        JOIN streams batch ON batch.id=json_extract(round.body,'$.execution.round.batch')
          AND batch.workspace=goal.workspace AND batch.parent=goal.parent AND batch.category='swarm'
        JOIN events opening ON opening.stream=batch.id AND opening.seq=1 AND opening.kind='batch.opened'
        WHERE goal.id=? AND goal.workspace=? AND goal.parent=? AND goal.category='verified-goal'
        ORDER BY round.seq
        """, (_stream(workspace, parent), workspace, parent))
    for row in rows:
        receipt = swarm_reader(journal, db, workspace, row["id"])
        manifest = _event_body(row, label="goal worker admission")
        admitted = _event_body({"kind": row["goal_kind"], "digest": row["goal_digest"], "body": row["goal_body"]},
                               label="goal round admission")
        effect = {"goal": admitted["id"], "ordinal": admitted["execution"]["round"]["ordinal"],
                  "at": row["admission"], "batch": receipt.id}
        if manifest.get("parent_effect") != effect:
            raise ValueError("The worker batch differs from the admitted goal round")
        require_goal_effect(db, receipt, effect, opened=manifest)
        yield receipt, {"goal_id": effect["goal"], "round": effect["ordinal"],
                        "admission": effect["at"], "batch_id": receipt.id}


def _recorded_review_jobs(db, turn):
    """Read only detached jobs that match the original native launch effect and approval."""
    for key, effect in turn.effects.items():
        decision = turn.approvals.get(key, {})
        if "swarm_job" not in decision or not (job_id := (effect.get("proof") or {}).get("process_job")):
            continue
        launch = turn._swarm_job_launch(decision)
        if launch is None or launch.job_id != job_id:
            raise ValueError("The turn's background review differs from its approval")
        row = db.execute(
            """SELECT argv,cwd,label,seconds,state,terminal,swarm_review FROM local_job_store.local_jobs
               WHERE id=? AND workspace=? AND owner=?""",
            (job_id, turn.workspace, turn.parent),
        ).fetchone()
        if row is None:
            continue
        digest = job_command_digest(json.loads(row["argv"]), row["cwd"], row["label"], row["seconds"])
        if row["terminal"] or digest != launch.approval["command_sha256"] or not row["swarm_review"]:
            raise ValueError("The admitted background review differs from its approved command")
        binding = json.loads(row["swarm_review"])
        if binding != launch.binding:
            raise ValueError("The admitted background review differs from its approved batch")
        yield job_id, binding["batch"], row["state"]


def read_conversation_swarm_usage(
    journal, workspace: str, parent: str, *, turn_id: str | None = None,
) -> dict | None:
    """Read workers admitted by a conversation or one exact recorded turn."""
    jobs = ProcessJobs(journal, workspace, parent)
    try:
        with review_job_snapshot(journal, jobs) as (db, has_reviews):
            return conversation_swarm_usage_in(db, journal, jobs, has_reviews, turn_id=turn_id)
    except (FileNotFoundError, UninitializedJournal):
        return None


def _swarm_usage_summary_in(db, admitted, *, background=(), review_jobs=(), include_roots=False):
    rows, batches = [], {}
    assignments = Counter()
    background_batches = 0

    def collect(receipt, root):
        identity, attempts = _batch_usage_in(db, receipt)
        assignments.update(identity["assignments"])
        rows.extend(attempts)
        batches[receipt.id] = root

    for receipt, root in admitted:
        collect(receipt, root)
    for receipt in background:
        if receipt.id not in batches:
            collect(receipt, receipt.id)
            background_batches += 1
    if not batches and not review_jobs:
        return None
    return {
        "batches": len(batches), "background_batches": background_batches, **summarize_swarm_attempts(rows),
        "assignments": dict(assignments),
        **({"roots": list(dict.fromkeys(batches.values())), "jobs": list(review_jobs)} if include_roots else {}),
    }


def darwin_swarm_usage_in(db, recording):
    """Read only the Swarms admitted by this verified Darwin turn, in its snapshot."""
    writer = recording.writer
    effects = {row["swarm_id"]: row["state"] for row in recording.native_effects.values() if "swarm_id" in row}
    admitted = list(_parent_batches(db, writer.journal, writer.workspace, writer.parent, writer.id))
    roots = {root for _, root in admitted}
    succeeded = {batch for batch, state in effects.items() if state == "succeeded"}
    if not succeeded <= roots <= effects.keys():
        raise ValueError("Swarm usage does not match the recorded Darwin effects.")
    report = _swarm_usage_summary_in(db, admitted, include_roots=True)
    if report is None:
        return None
    return {**report, "routes": _swarm_route_records(report["routes"]),
            **({"spending_unit": "nanoUSD"} if report["spending"] is not None else {})}


def conversation_swarm_usage_in(db, journal, jobs, has_reviews, *, turn_id=None):
    workspace, parent = jobs.workspace, jobs.owner
    admitted = list(_parent_batches(db, journal, workspace, parent, turn_id))
    batches = {receipt.id for receipt, _ in admitted}
    background, review_jobs, goal_rounds = [], [], []
    if turn_id is None:
        for receipt, round_ in _goal_batches(db, journal, workspace, parent):
            if receipt.id not in batches:
                admitted.append((receipt, receipt.id))
                batches.add(receipt.id)
                goal_rounds.append(round_)
    darwin = turn_id is not None and db.execute(
        "SELECT 1 FROM streams WHERE id=? AND workspace=? AND parent=? AND category IN (?,?)",
        (turn_id, workspace, parent, INTERACTIVE_DARWIN_RECORDING, DARWIN_RECORDING),
    ).fetchone() is not None
    if has_reviews and not darwin:
        if turn_id is None:
            selected = owned_background_batches(db, jobs)
        else:
            from wairu.sessions.coding_receipts import CodingReceipts

            turn = CodingReceipts(journal, workspace, turn_id, parent=parent)
            turn.load_in(db)
            if not turn.interactive or turn.opened.get("parent_session") != parent:
                return None
            review_jobs = [
                {"job_id": job, "batch_id": batch, "recorded_state": state}
                for job, batch, state in _recorded_review_jobs(db, turn)
            ]
            selected = (row for job in review_jobs for row in owned_background_batches(db, jobs, job_id=job["job_id"]))
        for row in selected:
            if row["id"] in batches:
                continue
            operator_admission(json.loads(row["body"]), workspace)
            background.append(swarm_reader(journal, db, workspace, row["id"]))
            batches.add(row["id"])
    report = _swarm_usage_summary_in(db, admitted, background=background, review_jobs=review_jobs,
                                     include_roots=turn_id is not None)
    return {**report, "goal_rounds": goal_rounds} if goal_rounds else report


def _swarm_route_totals(rows):
    by_route = defaultdict(list)
    for row in rows:
        route = UsageRoute.observed(row.get("provider"), row.get("model"), row.get("configured_instance"))
        by_route[route].append(row)
    totals = {}
    for route, attempts in by_route.items():
        ledger_count = sum(row["source"] == "ledger" for row in attempts)
        totals[route] = {**_totals(attempts, bool(ledger_count)), "ledger_entries": ledger_count}
        if admitted := sum(row.get("route_source") == "admitted" for row in attempts):
            totals[route]["route_sources"] = {"admitted": admitted}
    return totals


def _swarm_route_records(routes):
    return sorted((
        {"provider": route.provider if route else None, "instance": route.instance if route else None,
         "model": route.model if route else None, **totals}
        for route, totals in routes.items()
    ), key=_swarm_route_label)


def summarize_swarm_attempts(rows):
    ledger = [row for row in rows if row["source"] == "ledger"]
    return {
        **_totals(rows, False),
        "spending": _totals(ledger, True) if ledger else None,
        "routes": _swarm_route_totals(rows),
    }


def local_swarm_usage(batch: str, **options) -> dict:
    return read_swarm_usage(default_journal(), str(Path.cwd().resolve()), batch, **options)


def parse_swarm_usage_args(args: str) -> tuple[str, dict]:
    usage = "Usage: /swarm usage BATCH [--tree | [--member N] [--generation G]] [--attempts]"
    parts = shlex.split(args)
    if not parts:
        raise ValueError(usage)
    try:
        batch = UUID(parts[0]).hex
    except ValueError:
        raise ValueError(usage) from None
    options = {}
    values = iter(parts[1:])
    for option in values:
        if option == "--attempts" and "details" not in options:
            options["details"] = True
        elif option == "--tree" and "tree" not in options:
            options["tree"] = True
        elif option in ("--member", "--generation") and option[2:] not in options:
            value = next(values, "")
            if not value.isascii() or not value.isdecimal() or len(value) > 16 or int(value) < 1:
                raise ValueError(usage)
            options[option[2:]] = int(value)
        else:
            raise ValueError(usage)
    if options.get("tree") and options.keys() & {"member", "generation"}:
        raise ValueError(usage)
    return batch, options


def swarm_usage_command(args: str) -> dict:
    batch, options = parse_swarm_usage_args(args)
    return local_swarm_usage(batch, **options)


def _summary(row: dict) -> str:
    parts = []
    if row["settled"] is not None:
        parts.append(
            f"{format_usd(row['settled'])} settled · {format_usd(row['held'])} held "
            f"({format_usd(row['unconfirmed_hold'])} unconfirmed)"
        )
    if row["usage_samples"]:
        parts.append(
            f"{row['input_tokens']:,} in / {row['output_tokens']:,} out "
            f"· tokens from {row['usage_samples']}/{row['usage_entries']} entries"
        )
    else:
        parts.append("tokens unavailable")
    if unresolved := sum(row["states"].get(state, 0) for state in (*_UNCONFIRMED, "unconfirmed")):
        parts.append(f"{unresolved:,} unresolved")
    if row["partial_entries"]:
        parts.append(f"{row['partial_entries']} partial worker results")
    if sources := format_swarm_token_sources(row.get("token_sources", {})):
        parts.append(sources)
    if samples := row.get("cached_input_samples"):
        parts.append(f"{row['cached_input_tokens']:,} cache-read tokens · {samples:,} records")
    if samples := row.get("reasoning_samples"):
        parts.append(f"{row['reasoning_tokens']:,} reasoning tokens · {samples:,} records")
    if fees := format_reported_fees(row.get("reported_fees_usd"), row.get("fee_calls", 0), row["usage_entries"]):
        parts.append(f"Provider fees {fees}")
    if estimate := format_estimated_cost(row.get("estimated_cost_usd"), row.get("priced_calls", 0), row["usage_entries"]):
        parts.append(f"Estimated cost {estimate}")
    return " · ".join(parts)


def _swarm_route_label(row: dict) -> str:
    if row["provider"] is None:
        return "Unavailable"
    if row["instance"] is not None:
        return f"{row['instance']}:{row['model']} ({row['provider']})"
    return f"{row['provider']}:{row['model']}"


def format_swarm_usage(report: dict, *, row_limit: int | None = None) -> str:
    tree = report.get("tree")
    batches = tree["batches"] if tree else []
    if tree:
        lines = [f"Swarm tree usage · {tree['root_batch']} · {len(batches):,} batches"]
        if tree["root_batch"] != report["batch_id"]:
            lines.append(f"Selected batch · {report['batch_id']}")
    else:
        lines = [
            f"Swarm usage · {report['batch_id']}",
            f"Generation {report['current_generation']} · batch journal #{report['through_seq']}",
        ]
    if report["generation"] or report["member"]:
        lines.append(f"Selection · generation {report['generation'] or 'all'} · member {report['member'] or 'all'}")
    lines.append(f"Workspace budget {report['budget_id']}" if report["metered"] else "No local spending budget")
    if assignments := format_assignment_outcomes(report.get("assignments", {})):
        lines.append(f"Assignments · {assignments}")
    tools = report.get("tool_results")
    if tools is not None:
        lines.extend(swarm_tool_result_lines(tools, row_limit))
    if rejected := report.get("tool_proposal_rejections"):
        lines.extend(swarm_proposal_rejection_lines(rejected, row_limit))
    lines.append(_summary(report) if report["usage_entries"] else "No recorded usage for this selection.")
    if pair := report.get("input_comparison"):
        lines.append(f"Input token comparison · {format_input_comparison(pair)}")
    if timing := report.get("provider_latency"):
        lines.extend(coordination_latency_lines(timing, route_limit=row_limit))
    upstreams = report.get("upstream_providers", ())
    for upstream in upstreams[:row_limit]:
        text = f"Served by {upstream['provider']} · {upstream['input_tokens']:,} input tokens · {upstream['reports']:,} reports"
        if fees := format_reported_fees(upstream.get("reported_fees_usd"), upstream.get("fee_calls", 0), upstream["reports"]):
            text += f" · fees {fees}"
        if pair := upstream.get("input_comparison"):
            text += f" · {format_input_comparison(pair)}"
        lines.append(text)
    members = report["members"]
    routes = report.get("routes", ())
    attempts = report.get("attempts", ())
    requests = report.get("provider_requests", ())
    lines.extend(f"Route · {_swarm_route_label(row)} · {_summary(row)}" for row in routes[:row_limit])
    lines.extend(f"Batch {row['batch_id']} · g{row['current_generation']} · #{row['through_seq']} · {_summary(row)}"
                 for row in batches[:row_limit])
    lines.extend(f"{_usage_member(row)} · {_summary(row)}" for row in members[:row_limit])
    for row in attempts[:row_limit]:
        label = f"  {_usage_member(row)} · {row['state'].replace('_', ' ')}"
        if row.get("reason") == "draft_check_changed":
            label += " · checked draft could not be confirmed before dispatch"
        elif row.get("reason") == WORKER_RETRY_SOURCE_CHANGED:
            source = row.get("source_refusal")
            label += (f" · source {source['path']!r} {source['state']} before dispatch" if source
                      else " · worktree source changed before dispatch")
        if phase := row.get("darwin_phase"):
            label += f" · Darwin {phase.removeprefix('cognitive.')}"
            if row.get("phase_state") in {"not_sent", "unconfirmed"} and row["phase_state"] != row["state"]:
                label += f" · {row['phase_state'].replace('_', ' ')}"
        if row.get("route_source") == "admitted":
            label += " · admitted route"
        if route := row.get("configured_instance") or row.get("provider"):
            label += f" · {route}:{row.get('model', 'default')}"
        if row["source"] == "ledger":
            label += f" · {row['id']}"
            if tariff := row.get("tariff_provider"):
                label += f" · tariff {tariff}"
            if row["settled"] is not None:
                label += f" · {format_usd(row['settled'])} settled"
            if row["held"]:
                label += f" · {format_usd(row['held'])} held"
        elif row["source"] in {"buffered_step", "stream_step"}:
            label += f" · turn {row['turn_id']} #{row['start_sequence']}"
        else:
            label += f" · worker result #{row['result_sequence']}"
        if row["usage"] is not None:
            label += f" · {row['usage']['input_tokens']:,} in / {row['usage']['output_tokens']:,} out"
        if upstream := row.get("provider_usage", {}).get("upstream_provider"):
            label += f" · served by {upstream}"
        if pair := row.get("input_comparison"):
            label += f" · input {format_input_comparison(pair)}"
        if (fee := row.get("provider_usage", {}).get("reported_cost_usd")) is not None:
            label += f" · provider fee ${fee:.6f} USD"
        if (estimate := row.get("estimated_cost_usd")) is not None:
            label += f" · estimated cost ${estimate:.6f} USD"
        lines.append(label)
    if requests:
        sources = {(row["turn_id"], row["start_sequence"]): row["source_refusal"] for row in attempts if "source_refusal" in row}
        lines.append("Observed provider requests")
        for row in requests[:row_limit]:
            lines.append(f"  {_usage_member(row)} · turn {row['turn_id']} "
                         f"· step {row['step'] + 1} · request #{row['attempt_sequence']}")
            lines.extend(f"    {line}" for line in provider_diagnostic_lines(
                provider_summary(row), dispatch_refused="dispatch_refusal" in row,
            ))
            if refusal := row.get("dispatch_refusal"):
                source = sources.get((row["turn_id"], row["attempt_sequence"]))
                detail = f"source {source['path']!r} {source['state']}" if source else (
                    "worktree source check" if refusal == WORKER_RETRY_SOURCE_CHANGED else "checked draft verification"
                )
                lines.append(f"    Request not sent · {detail}")
    tool_rows = len(tools["by_tool"]) if tools is not None else 0
    rejection_rows = len(rejected["by_tool"]) if rejected else 0
    section_sizes = (len(batches), len(members), len(routes), len(attempts), len(requests), len(upstreams), tool_rows,
                     rejection_rows)
    if row_limit is not None and max(section_sizes) > row_limit:
        more = "Open a batch's usage for more." if tree else "Filter by member or generation for more."
        lines.append(f"Showing up to {row_limit:,} rows per section. {more}")
    return "\n".join(lines)


def _usage_member(row):
    position = f"Member {row['member']} · g{row['generation']}"
    if "batch_id" in row:
        return f"{row['batch_id'][:8]} · {position}"
    return position
