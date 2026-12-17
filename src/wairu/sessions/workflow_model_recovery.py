"""Durable, explicitly selected resends of a workflow model request."""

import asyncio
import json
from functools import partial

from wairu.sessions.council_search import (
    RANKED_SEARCH_REVOKED, SearchGrantRevoked, inactive_search_grants, require_search_grant,
)
from wairu.sessions.journal import contract_digest
from wairu.sessions.spending import BudgetLedger, valid_budget_denial
from wairu.sessions.workflow_models import run_model
from wairu.sessions.workflow_parent import pending_workflow_service, workflow_effect, workflow_start_receipts
from wairu.sessions.workflow_plan import ASK

MODEL_RETRY = "step.model_retry_authorized"
MODEL_BUDGET_WAIT = "model_budget_wait"
MODEL_RUNTIME_BLOCKS = frozenset({
    "model_destination_changed", "model_client_unavailable", "model_policy_changed", "model_store_changed",
})
_UNRESOLVED = {"started", "unknown", "settled"}


def model_attempt_id(call_id, number):
    return call_id if number == 1 else contract_digest({"model_call": call_id, "attempt": number})[:32]


def model_retry_number(record):
    return record.get("service", {}).get("retry_number") if record.get("recovery_pending") else None


def waiting_model_budget(record):
    """Return the budget, observed cap and required funds for the parked attempt."""
    if record.get("reason") == MODEL_BUDGET_WAIT and record.get("recovery_pending"):
        denial = record["service"]["budget_denial"]
        return record["request"]["model"]["budget"], denial["limit_nusd"], denial["required_nusd"]
    return None


def model_start_receipts(db, workspace, effect, sequence=None, *, live=False):
    """Resolve the original workflow start or one of its authorized replacement starts."""
    _, start, approval = workflow_start_receipts(db, workspace, effect, tool=ASK, live=live)
    selected = start if sequence is None else sequence
    if not live and selected == start:
        return start, approval
    row = db.execute(
        """SELECT seq, body FROM events WHERE stream=? AND kind=?
           AND json_extract(body,'$.step')=? AND (? OR seq=?) ORDER BY seq DESC LIMIT 1""",
        (effect["workflow"], MODEL_RETRY, effect["step"], live, selected),
    ).fetchone()
    if row is None:
        if selected == start:
            return start, approval
    elif row["seq"] == selected and json.loads(row["body"])["call_id"] == effect["call_id"]:
        return selected, approval
    raise ValueError("The model request differs from its recorded attempt")


def validate_model_retry(call_id, record, body):
    number = record.get("model_attempt", {}).get("number", 1) + 1
    if (record["state"] != "running" or not record.get("recovery_pending")
            or model_retry_number(record) != number - 1
            or body != {"step": body["step"], "call_id": call_id, "number": number,
                        "attempt": model_attempt_id(call_id, number)}):
        raise ValueError("Model retry differs from the pending workflow attempt")


async def run_workflow_model(
    client_factory, writer, step, record, *, recovering, schedule, capture, retry=None, saved_client=None,
):
    from wairu.sessions.workflow_model_observation import record_workflow_model

    request, call = record["request"], record["call_id"]
    effect = workflow_effect(writer.id, step, call, request)
    initial = {"number": 1, "attempt": call}
    active = record.get("model_attempt", initial)
    grant = record.get("search_grant")
    budget, owner = request["model"]["budget"], f"workflow/{writer.id}/{call}"
    item = request.get("item")
    ledger = BudgetLedger(
        writer.journal, writer.workspace, owner_limit=(owner, item["max_spend_nusd"]) if item else None,
    )

    def check_search(db):
        if grant:
            require_search_grant(db, writer.workspace, grant)

    async def revoked_result(state):
        def prior_attempts():
            prior = []
            with writer.journal.transaction() as db:
                db.execute("BEGIN")
                for number in range(1, active["number"]):
                    attempt = model_attempt_id(call, number)
                    spending = ledger.attempt_state_in(db, budget, owner, attempt)
                    if spending in _UNRESOLVED:
                        prior.append({"attempt": attempt, "attempt_number": number, "spend_state": spending})
            return prior

        prior = await asyncio.to_thread(prior_attempts) if active["number"] > 1 else []
        return {
            "state": "unconfirmed" if state in _UNRESOLVED or prior else "failed",
            "reason": RANKED_SEARCH_REVOKED,
            "service": {"call_id": call, "attempt": active["attempt"], "attempt_number": active["number"],
                        "spend_state": state, **({"prior_unconfirmed": prior} if prior else {})},
        }

    async def search_revoked(outcome):
        # Adopt a saved receipt before examining whether a new send would be allowed.
        return outcome["reason"] == RANKED_SEARCH_REVOKED or (
            grant and outcome["reason"] != "budget_overrun"
            and await asyncio.to_thread(inactive_search_grants, writer.journal, writer.workspace, (grant,))
        )

    async def drive(attempt, *, send):
        sequence = attempt.get("sequence")
        selected = request if attempt["number"] == 1 else {
            **request, "completion_key": attempt["attempt"], "session": f"workflow-{attempt['attempt']}",
        }

        def check_admission(db):
            model_start_receipts(db, writer.workspace, effect, sequence, live=True)
            check_search(db)

        result = await run_model(
            client_factory, ledger, writer.id, selected, recovering=recovering, schedule=schedule,
            owner_key=call, dispatch=send, check_admission=check_admission,
            saved_client=saved_client,
            observation=partial(record_workflow_model, writer, step, record, capture=capture, sequence=sequence),
        )
        if sequence is not None and result.get("recovery") == "unadmitted_request_dispatched":
            result["recovery"] = "authorized_model_retry"
        return result

    previous = record.get("service", {})
    previous_denial = previous.get("budget_denial")
    previous_reason = record.get("reason")
    if (not record.get("recovery_pending") or previous.get("attempt") != active["attempt"]
            or previous.get("spend_state") is not None
            or (previous_reason != MODEL_BUDGET_WAIT and previous_reason not in MODEL_RUNTIME_BLOCKS)
            or not valid_budget_denial(previous_denial) or previous_denial["scope"] != "workspace"):
        previous_denial = None
    resumed = active["number"] > 1 and retry == active["number"] - 1
    if active["number"] > 1 and retry is None and previous_denial:
        balance = await asyncio.to_thread(ledger.status, budget)
        resumed = (
            previous_reason in MODEL_RUNTIME_BLOCKS
            or balance["limit"] > previous_denial["limit_nusd"]
            or balance["available"] >= previous_denial["required_nusd"]
        )
    outcome = await drive(active, send=active["number"] == 1 or resumed)
    if "service" in outcome:
        return outcome
    state = await asyncio.to_thread(ledger.attempt_state, budget, owner, active["attempt"])
    if retry == active["number"] and _retryable(outcome, state):
        number = active["number"] + 1
        body = {"step": step, "call_id": call, "number": number, "attempt": model_attempt_id(call, number)}

        def authorize(db):
            model_start_receipts(db, writer.workspace, effect, active.get("sequence"), live=True)
            check_search(db)
            pending = pending_workflow_service(db, effect)
            if (pending.get("retry_number") != retry or pending.get("attempt") != active["attempt"]
                    or ledger.attempt_state_in(db, budget, owner, active["attempt"]) not in _UNRESOLVED):
                raise ValueError("The pending workflow model attempt changed")

        try:
            sequence = await writer.record(f"model-retry:{step}:{number}", MODEL_RETRY, body, before_insert=authorize)
        except SearchGrantRevoked:
            return await revoked_result(state)
        active = record["model_attempt"] = {"number": number, "attempt": body["attempt"], "sequence": sequence}
        outcome = await drive(active, send=True)
        if "service" in outcome:
            return outcome
        state = await asyncio.to_thread(ledger.attempt_state, budget, owner, active["attempt"])
    if await search_revoked(outcome):
        return await revoked_result(state)
    denial = outcome.get("budget_denial")

    def may_wait():
        with writer.journal.transaction() as db:
            db.execute("BEGIN")
            return ledger.can_wait_unadmitted_in(db, budget, owner, denial, attempt=active["attempt"])

    waiting_for_budget = state is None and denial is not None and await asyncio.to_thread(may_wait)
    blocked_before_admission = state is None and (
        outcome.get("reason") == "model_client_unavailable"
        or (previous_denial is not None and outcome.get("reason") in MODEL_RUNTIME_BLOCKS)
    )
    if waiting_for_budget or blocked_before_admission or (outcome["state"] == "unconfirmed" and state in _UNRESOLVED) or (
        active["number"] > 1 and state is None
    ):
        service = {"call_id": call, "attempt": active["attempt"], "attempt_number": active["number"],
                   "spend_state": state}
        if state is None and active["number"] > 1:
            service["retry_number"] = active["number"] - 1
        elif _retryable(outcome, state):
            service["retry_number"] = active["number"]
        reason = MODEL_BUDGET_WAIT if waiting_for_budget else outcome["reason"]
        if blocked_before_admission:
            denial = previous_denial
        elif (reason in {"model_reply_missing", "model_retry_not_dispatched"}
                and previous.get("attempt") == active["attempt"] and previous.get("spend_state") == state):
            reason = record.get("reason", reason)
            denial = previous.get("budget_denial")
        if valid_budget_denial(denial):
            service["budget_denial"] = denial
        return {"state": "running", "recovery_pending": True, "reason": reason, "service": service}
    return outcome


def _retryable(outcome, state):
    return (outcome["state"] == "unconfirmed" and state in _UNRESOLVED
            and outcome.get("spend_state") == state
            and outcome.get("reason") not in {"model_policy_changed", "model_store_changed", "model_client_unavailable"})
