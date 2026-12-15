"""Keep a provider-confirmed Council reply across a crash in local settlement."""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.council_catalog import VLLM_IDENTITY, VLLM_IDENTITY_POLICY, vllm_identity_fields
from wairu.sessions.council_usage import OUTPUT_BUDGET_EXCEEDED, measured_output_overrun
from wairu.sessions.journal import contract_digest, drain_write
from wairu.sessions.openrouter_recovery import RecoveredCouncilReply, council_phase_history
from wairu.sessions.private_council import CouncilDeliveryRevoked
from wairu.sessions.spending import BudgetLedger, _has_table, require_pool_quote, workspace_funds_changed


def _usage(reply):
    return {key: reply[key] for key in ("prompt_tokens", "completion_tokens")}


def _check_reply(reply, quote, seat):
    if seat.get("pool"):
        pool = CodingPool.from_record(seat["pool_name"], seat["pool"])
        member = quote.get("configured_instance"), quote["model"]
        offer = next((candidate for candidate in pool.offers
                      if (candidate["instance"], candidate["model"]) == member), None)
        if offer is None:
            raise ValueError("The saved Council text has no matching admitted pool member")
        require_pool_quote(quote, offer["quote"])
    else:
        offer = {"provider": seat["adapter"], "instance": seat["instance"], "model": seat["model"],
                 "destination_revision": seat["destination_revision"]}
        if quote["provider"] != offer["provider"] or quote["model"] != offer["model"] or "charge_basis" in quote:
            raise ValueError("The saved Council text does not match the admitted tariff")
    if (not offer.get("destination_revision") or reply["destination_revision"] != offer["destination_revision"]
            or reply["model"] != offer["model"]
            or not isinstance(reply["text"], str) or reply["finish_reason"] not in ("stop", "length")
            or type(reply["prompt_tokens"]) is not int or not 0 <= reply["prompt_tokens"] <= quote["input_limit"]
            or type(reply["completion_tokens"]) is not int or not 0 <= reply["completion_tokens"] <= quote["output_limit"]):
        raise ValueError("The saved Council text does not match the admitted destination and tariff")
    output, thinking, reasoning = (reply.get(key) for key in ("output_limit", "reasoning_limit", "reasoning_tokens"))
    if (output is not None and (type(output) is not int or not 0 < output <= quote["output_limit"])
            or thinking is not None and (type(thinking) is not int or output is None or not 0 <= thinking <= output)
            or reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= reply["completion_tokens"])):
        raise ValueError("The saved Council text has invalid output allowance evidence")
    cached = reply.get("cached_prompt_tokens")
    if cached is not None and (type(cached) is not int or not 0 <= cached <= reply["prompt_tokens"]):
        raise ValueError("The saved Council text has invalid cache-read evidence")
    if "model_identity_policy" in reply and reply["model_identity_policy"] != VLLM_IDENTITY_POLICY:
        raise ValueError("The saved Council text has an invalid catalog policy")
    if VLLM_IDENTITY in reply:
        identity = reply[VLLM_IDENTITY]
        if (reply.get("model_identity_policy") != VLLM_IDENTITY_POLICY
                or identity is not None and (not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity))):
            raise ValueError("The saved Council text has invalid model identity evidence")
    return offer


def _output_evidence(reply, usage, policy):
    if (reasoning := reply.get("reasoning_tokens")) is not None:
        usage["reasoning_tokens"] = reasoning
    limit = reply.get("output_limit")
    if limit is None:
        return {}
    generation = {"max_output_tokens": limit, "reasoning": "shared"}
    if (thinking := reply.get("reasoning_limit")) is not None:
        generation.update(reasoning="separate", reasoning_tokens=thinking, answer_token_allowance=limit - thinking)
    overrun = measured_output_overrun(usage, generation) if policy.get("enforce_output_budget") else None
    return {"generation": generation, **({"completion_issue": OUTPUT_BUDGET_EXCEEDED,
                                         "output_budget_overrun": overrun} if overrun else {})}


def _fingerprint(budget, owner, attempt, start_seq, quote, reply):
    return contract_digest({"budget": budget, "owner": owner, "attempt": attempt, "start": start_seq,
                            "quote": quote, "reply": reply})


def _stage(guard, writer, start_seq, start_kind, seat, check, catalogs, attempt, proof):
    ledger, budget, owner = guard.ledger, guard.budget, guard.owner
    if ledger.journal.path.stat().st_mode & 0o077:
        return False
    reply = asdict(proof)
    with ledger.journal.transaction(write=True, timeout=guard.settlement_wait_seconds) as db:
        row = ledger._dispatched_attempt(db, budget, owner, attempt)
        quote = json.loads(row["quote"])
        offer = _check_reply(reply, quote, seat)
        if catalogs is not None:
            reply["model_identity_policy"] = VLLM_IDENTITY_POLICY
            reply.update(vllm_identity_fields(offer["instance"], offer["provider"], offer["model"], reply["model"], catalogs,
                                              requested_instance=seat.get("instance") or seat.get("provider")))
        start = db.execute("SELECT body FROM events WHERE stream=? AND seq=? AND kind=?",
                           (writer.id, start_seq, start_kind)).fetchone()
        if start is None or json.loads(start["body"]).get("budget_owner") != owner or row["state"] != "started":
            raise ValueError("The verified reply has no matching Council request start")
        if check is not None:
            try:
                check(db)
            except CouncilDeliveryRevoked:
                # A real dispatch still needs its charge after its delivery grant closes.
                return False
        digest = _fingerprint(budget, owner, attempt, start_seq, quote, reply)
        db.execute("""CREATE TABLE IF NOT EXISTS council_verified_text_replies (
            budget TEXT NOT NULL, attempt TEXT NOT NULL, start_seq INTEGER NOT NULL,
            reply TEXT NOT NULL, digest TEXT NOT NULL,
            PRIMARY KEY(budget, attempt),
            FOREIGN KEY(budget, attempt) REFERENCES spend_attempts(budget, attempt) ON DELETE CASCADE)""")
        db.execute("INSERT INTO council_verified_text_replies VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
                   (budget, attempt, start_seq, json.dumps(reply, sort_keys=True), digest))
        saved = db.execute("SELECT digest FROM council_verified_text_replies WHERE budget=? AND attempt=?",
                           (budget, attempt)).fetchone()
        if saved["digest"] != digest:
            raise ValueError("The attempt already has a different verified text reply")
    return True


def retain_council_reply(guard, writer, start_seq, seat, limit, *, start_kind, check=None, catalogs=None):
    async def stage(attempt, proof):
        saved, cancelled = await drain_write(writer.journal.run_write(
            _stage, guard, writer, start_seq, start_kind, seat, check, catalogs, attempt, proof,
        ))
        guard.verified_text_reply_staged = saved
        if cancelled:
            raise cancelled

    guard.verified_text_reply_limit = limit
    guard.stage_verified_text_reply = stage


def _read(ledger, budget, start, seat):
    owner, start_seq = start["body"]["budget_owner"], start["seq"]
    with ledger.journal.transaction() as db:
        if not _has_table(db, "council_verified_text_replies"):
            return None
        ledger._budget(db, budget)
        rows = db.execute("""SELECT a.attempt, a.quote, a.state, r.reply, r.digest
            FROM council_verified_text_replies r JOIN spend_attempts a USING (budget,attempt)
            WHERE r.budget=? AND a.owner=? AND r.start_seq=? LIMIT 2""", (budget, owner, start_seq)).fetchall()
        if not rows:
            return None
        if len(rows) != 1:
            raise ValueError("Multiple verified replies match this Council seat start")
        row = rows[0]
        attempt, reply, quote = row["attempt"], json.loads(row["reply"]), json.loads(row["quote"])
        if row["digest"] != _fingerprint(budget, owner, attempt, start_seq, quote, reply):
            raise ValueError("The saved Council text reply no longer matches its spending attempt")
        offer = _check_reply(reply, quote, seat)
        return attempt, reply, row["state"], offer


def uses_direct_phase_replay(seat):
    return (seat.get("engine") == "darwin" and not seat.get("openrouter_quote")
            and (seat.get("engine_descriptor") or {}).get("recovery") == "phase_prefix")


def _phase_has_attempt(ledger, budget, phase):
    with ledger.journal.transaction() as db:
        return ledger.has_owner_attempts(db, budget, phase["body"]["budget_owner"])


def direct_phases_replayable(ledger, budget, phases, seat, replacement=None):
    for phase in phases:
        saved = _read(ledger, budget, phase, seat)
        if phase["seq"] == replacement:
            return saved is None and _phase_has_attempt(ledger, budget, phase)
        if saved is None:
            if replacement is not None or phase != phases[-1] or _phase_has_attempt(ledger, budget, phase):
                return False
        elif saved[2] not in {"started", "unknown", "settled"}:
            return False
    return replacement is None


def workflow_retry_requests(review, requests):
    """Offer the exact paid phase when its earlier replies are still available."""
    from wairu.sessions.workflow_council_binding import workflow_phase_request

    if not requests:
        return []
    events = review.eligible_events()
    starts = {row["seq"]: row for row in events if row["kind"] == "seat.started"}
    seats = {seat["name"]: seat for seat in review.opened["pinned_seats"]}
    ledger = BudgetLedger(review.writer.journal, review.writer.workspace)
    budget = review.opened["budget_id"]
    projected = []
    for request in requests:
        seat = seats.get(request["seat"])
        root = starts.get(request["started_seq"])
        if seat and root and uses_direct_phase_replay(seat) and "memory_selection" not in root["body"]:
            phases, authorization = council_phase_history(events, root)
            if (phases and authorization is None
                    and direct_phases_replayable(ledger, budget, phases, seat, phases[-1]["seq"])):
                request = workflow_phase_request(request, phases[-1])
        projected.append(request)
    return projected


def recover_direct_council_phase(ledger, budget, phase, seat, requested, policy, *, check=None):
    saved = _read(ledger, budget, phase, seat)
    if saved is None:
        return {"status": "reply_unconfirmed"} if _phase_has_attempt(ledger, budget, phase) else None
    attempt, reply, state, offer = saved
    if check is not None:
        with ledger.journal.transaction() as db:
            check(db)
    owner = phase["body"]["budget_owner"]
    usage, model = _usage(reply), reply["model"]
    if state in {"started", "unknown"}:
        guard = ledger.bind(budget, owner)
        ledger.finish(budget, owner, attempt, usage, model, write_timeout=guard.settlement_wait_seconds)
    ledger.require_settled(budget, owner, attempt, model, usage)
    measured = {**usage, "total_tokens": sum(usage.values()), "token_source": "provider"}
    if (cached := reply.get("cached_prompt_tokens")) is not None:
        measured["cached_tokens"] = cached
    evidence = _output_evidence(reply, measured, policy)
    return {
        "requested": requested,
        "resolved": f"{offer['provider']}:{model}", "configured_instance": offer["instance"],
        "destination_revision": reply["destination_revision"], "reported_model": model, "budget_owner": owner,
        "spend_attempt": attempt, "status": "returned", "response": reply["text"],
        "finish_reason": reply["finish_reason"], "usage": measured, **evidence,
    }


def recover_council_replies(review, *, check=None):
    """Commit the original verified usage before admitting a recovered reply."""
    writer = review.writer
    boundary = review.active_boundary()
    if boundary is None:
        return
    ledger = BudgetLedger(writer.journal, writer.workspace)
    budget = review.opened["budget_id"]
    starts = {event["seq"]: event for event in review.eligible_events()}
    seats = {seat["name"]: seat for seat in review.opened["pinned_seats"]}
    pending = review.unconfirmed()
    waiting = {row["started_seq"]: row["denial"] for row in review.waiting_for_budget(pending)}
    balance = ledger.status(budget) if waiting else {}
    terminal_phases = {
        event["body"]["started_seq"] for event in starts.values()
        if event["kind"] == "seat.phase_returned" and event["body"]["status"] not in {"returned", "phase_output_limit"}
    }
    for item in pending:
        role, name = item["role"], item["seat"]
        seat = seats.get(name) if role == "seat" else review.opened["pinned_facilitator"]
        if not seat or not (seat.get("destination_revision") or seat.get("pool")):
            continue
        start = starts.get(item["started_seq"])
        if start is None:
            continue
        body = start["body"]
        number = body.get("round" if role == "seat" else "for_round")
        if (number != boundary["round"] or body.get("brief_revision") != boundary["brief_revision"]
                or not body.get("budget_owner") or "memory_selection" in body):
            continue
        if uses_direct_phase_replay(seat):
            denial = waiting.get(start["seq"])
            if start["seq"] in terminal_phases or (denial and not workspace_funds_changed(balance, denial)):
                continue
            phases, retry = council_phase_history(starts.values(), start)
            replacement = retry["body"]["retry_of"] if retry else None
            if direct_phases_replayable(ledger, budget, phases, seat, replacement):
                review.replayable_phase_roots.add(start["seq"])
            continue
        saved = _read(ledger, budget, start, seat)
        if saved is None:
            continue
        attempt, reply, state, offer = saved
        owner = body["budget_owner"]
        if check is not None:
            with ledger.journal.transaction() as db:
                check(db)
        usage, model = _usage(reply), reply["model"]
        if state == "started":
            guard = ledger.bind(budget, owner)
            ledger.finish(budget, owner, attempt, usage, model, write_timeout=guard.settlement_wait_seconds)
        pool_quote = offer.get("quote")
        ledger.require_settled(budget, owner, attempt, model, usage, quote=pool_quote)
        measured_usage = {**usage, "total_tokens": sum(usage.values()), "token_source": "provider"}
        if (cached := reply.get("cached_prompt_tokens")) is not None:
            measured_usage["cached_tokens"] = cached
        output_evidence = _output_evidence(reply, measured_usage, review.opened.get("generation_policy") or {})
        identity = {}
        if role == "seat" and review.opened.get("model_identity_policy") == VLLM_IDENTITY_POLICY:
            if reply.get("model_identity_policy") != VLLM_IDENTITY_POLICY:
                # A legacy receipt cannot establish how its wire alias counted in the original catalog.
                identity[VLLM_IDENTITY] = None
            elif VLLM_IDENTITY in reply:
                identity[VLLM_IDENTITY] = reply[VLLM_IDENTITY]
        review.recovered[(role, name)] = RecoveredCouncilReply(start, {
            "requested": body["requested"], "resolved": f"{offer['provider']}:{model}",
            "configured_instance": offer["instance"], "reported_model": model, "budget_owner": owner,
            "spend_attempt": attempt,
            "destination_revision": reply["destination_revision"], "status": "returned",
            "usage": measured_usage, **output_evidence,
            **identity,
            "response": reply["text"], "finish_reason": reply["finish_reason"], "completion_recovered": True,
            **({"pool_spend": {"attempt": attempt, "price_revision": pool_quote["price_revision"]}} if pool_quote else {}),
        })
