"""Run and recover independently settled phases of a managed Darwin reply."""

import asyncio
import sqlite3

from wairu.sessions.council import Seat, _ask
from wairu.sessions.journal import contract_digest
from wairu.sessions.openrouter_recovery import (
    OpenRouterReconciliationError,
    check_managed_text_charge,
    managed_recovery_provider,
    read_managed_text_reply,
)
from wairu.sessions.participant_engine import run_darwin_advice
from wairu.sessions.spending import BudgetLedger

WAITING = frozenset({"accounting_pending", "reply_unconfirmed", "phase_ready", "provider_unavailable"})


async def run_managed_darwin(host, client, member, call, *, check_persona, allow_new):
    """Replay exact settled phases and dispatch only an authorized unused phase."""
    from llmcore.agents.cognitive.hosted_advice import AdviceModelRefused

    if client is None:
        return {"status": "reply_unconfirmed"}
    limits = member["limits"]
    await asyncio.to_thread(check_persona)
    brief = await asyncio.to_thread(host._brief, call, member)
    system = host._instructions(member, call)
    seat = Seat.from_record(member["seat"])
    budget, key = member["budget"], call["request_id"]
    ledger = BudgetLedger(host.journal, host.workspace)
    consumed = []
    active_phase = None

    def read_current(db):
        state = host._read(db)
        host._current(state, member)
        if state.requests.get(key) != call or key in state.outcomes:
            raise AdviceModelRefused("reply_changed")
        return state

    def open_phase(identity):
        number = identity["model_call"]
        owner = f"{call['budget_owner']}/phase/{number}/"
        record = {**identity, "request_id": key, "membership_id": member["membership_id"], "budget_owner": owner}
        with host.journal.transaction(write=allow_new) as db:
            if not allow_new:
                db.execute("BEGIN")
            state = read_current(db)
            if previous := state.managed_phase_starts.get((key, number)):
                if previous[1] != record:
                    raise AdviceModelRefused("replay_changed")
                return previous
            if not allow_new:
                raise AdviceModelRefused("phase_ready")
            if managed_recovery_provider(client, seat.instance) is None:
                raise AdviceModelRefused("provider_unavailable")
            seq = host._append(db, state, f"phase/{key}/{number}/started", "participant.phase_started", record)
            return seq, record

    async def phase_event(kind, identity):
        if kind == "started":
            try:
                return await asyncio.to_thread(open_phase, identity)
            except sqlite3.Error as exc:
                raise AdviceModelRefused("reply_unconfirmed") from exc
        return None

    def settle_phase(phase, reply):
        number, owner = phase["model_call"], phase["budget_owner"]
        with host.journal.transaction(write=True) as db:
            state = read_current(db)
            if state.managed_phase_starts.get((key, number), (None, None))[1] != phase:
                raise AdviceModelRefused("replay_changed")
            amount = check_managed_text_charge(ledger, db, budget, owner, member["seat"], reply)
            counts = {name: reply["usage"][name] for name in ("prompt_tokens", "completion_tokens")}
            receipt = {
                **phase, "response_sha256": contract_digest(reply["response"]), "charged_nusd": amount,
                "usage": {**counts, "total_tokens": sum(counts.values()), "token_source": "provider"},
                **{name: reply[name] for name in ("reported_model", "configured_instance", "resolved",
                                                "destination_revision", "openrouter_spend")},
            }
            host._append(db, state, f"phase/{key}/{number}/returned", "participant.phase_returned", receipt)
            return receipt

    def already_admitted(owner):
        with host.journal.transaction() as db:
            return ledger.has_owner_attempts(db, budget, owner)

    async def request_model(prompt, instructions, started):
        nonlocal active_phase
        sequence, phase = started
        owner = phase["budget_owner"]
        active_phase = (owner, sequence)

        def admit(db):
            read_current(db)
            if ledger.has_owner_attempts(db, budget, owner):
                raise ValueError("This managed Darwin phase already has a spending attempt.")
            host.permit(db, member, call)
            check_persona()

        saved = await asyncio.to_thread(ledger.managed_text_completion, budget, owner, sequence)
        if saved:
            charge, _ = saved
            lookup = {}
            if charge["state"] == "unknown" and (provider := managed_recovery_provider(client, seat.instance)) is not None:
                guard = await asyncio.to_thread(ledger.bind, budget, owner)
                lookup = {"provider": provider,
                          "wait_seconds": min(limits["timeout_seconds"], guard.accounting_wait_seconds)}
            try:
                reply = await read_managed_text_reply(
                    ledger, budget, owner, sequence, seat.target, member["seat"], read_accounting=bool(lookup), **lookup,
                )
            except OpenRouterReconciliationError as exc:
                raise AdviceModelRefused("accounting_pending") from exc
            except ValueError as exc:
                raise AdviceModelRefused("reply_unconfirmed") from exc
            if reply is None:
                current, _ = await asyncio.to_thread(ledger.openrouter_attempt, budget, charge["id"])
                return {"status": "budget_overrun" if current["state"] == "overrun" else "accounting_pending"}
        else:
            if await asyncio.to_thread(already_admitted, owner):
                return {"status": "reply_unconfirmed"}
            if not allow_new:
                return {"status": "phase_ready"}
            if managed_recovery_provider(client, seat.instance) is None:
                return {"status": "provider_unavailable"}
            guard = await asyncio.to_thread(
                ledger.bind, budget, owner, output_limit=limits["output_tokens"], attempt_limit=1, check_admission=admit,
            )
            reply = await _ask(client, seat, prompt, instructions, limits["timeout_seconds"], guard,
                               output_limit=limits["output_tokens"], started_at=sequence)
            if reply["status"] != "returned" and await asyncio.to_thread(already_admitted, owner):
                return {"status": "accounting_pending" if guard.openrouter_completion_staged else "reply_unconfirmed"}
            if reply["status"] == "returned" and not guard.openrouter_completion_staged:
                return {"status": "reply_unconfirmed"}
        if reply.get("finish_reason") == "length":
            return {"status": "phase_output_limit"}
        if reply["status"] == "returned":
            try:
                consumed.append(await asyncio.to_thread(settle_phase, phase, reply))
            except sqlite3.Error as exc:
                raise AdviceModelRefused("reply_unconfirmed") from exc
            active_phase = None
        return reply

    try:
        async with asyncio.timeout(limits["timeout_seconds"]):
            status, response = await run_darwin_advice(
                client, member["engine_descriptor"], call["question"], seat, brief, system,
                limits, request_model, phase_event,
            )
    except TimeoutError:
        if active_phase:
            try:
                saved = await asyncio.to_thread(ledger.managed_text_completion, budget, *active_phase)
            except sqlite3.Error:
                saved = None
            if saved and saved[0]["state"] == "unknown":
                return {"status": "accounting_pending"}
        return {"status": "reply_unconfirmed"}
    usage = {
        name: sum(row["usage"][name] for row in consumed)
        for name in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    return {"status": status, "response": response, "usage": {**usage, "token_source": "provider"},
            "resolved": consumed[-1]["resolved"] if consumed else None, "phase_count": len(consumed)}


def verify_darwin_charges(host, db, state, member, call, record):
    ledger = BudgetLedger(host.journal, host.workspace)
    key = call["request_id"]
    count = record.get("phase_count")
    if type(count) is not int or not 1 <= count <= member["limits"]["darwin_max_model_attempts"]:
        raise ValueError("The Darwin reply has no complete phase receipt.")
    expected = set(range(1, count + 1))
    if {number for request, number in state.managed_phase_starts if request == key} != expected:
        raise ValueError("The Darwin reply differs from the recorded phase prefix.")
    receipts = [state.managed_phase_returns[(key, number)] for number in range(1, count + 1)]
    amounts = [
        check_managed_text_charge(ledger, db, member["budget"], row["budget_owner"], member["seat"], row)
        for row in receipts
    ]
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if record["usage"][name] != sum(row["usage"][name] for row in receipts):
            raise ValueError("Darwin usage differs from its settled phases.")
    return {"budget_owner": call["budget_owner"], "charged_nusd": sum(amounts),
            "managed_phase_charges": [{"phase": row["phase"], "model_call": row["model_call"],
                                       "attempt": row["openrouter_spend"]["attempt"], "charged_nusd": amount}
                                      for row, amount in zip(receipts, amounts, strict=True)],
            "completion_recovered": record.get("completion_recovered", False)}
