"""Recover a completed recorded Lite answer using local evidence."""

from __future__ import annotations

import asyncio
import sqlite3

from wairu.sessions.coding_archive import (
    confirm_saved_completion_session,
    read_bound_saved_completion,
    recover_bound_card_completion,
    recover_settled_openrouter_completion,
    saved_completion_spend,
)
from wairu.sessions.coding_receipts import UnsettledTurn, history_receipt
from wairu.sessions.required_check import check_follows_rejected_proposal, check_reminder_needed
from wairu.sessions.required_edits import required_edits_report
from wairu.sessions.swarm_job_notices import notice_tip
from wairu.sessions.tool_dispatch import ToolTurnResult
from wairu.sessions.turn_steering import queued_steering
from wairu.sessions.turn_usage import capture_model_usage


def recorded_answer_attempt(turn, *, category="coding", allow_closed=False, read_stall_step=None):
    """Return the pinned candidate only when the journal needs no further work."""
    if (turn is None or not turn.opened or turn.stream_category != category or not turn.step_scoped or turn.paused
            or turn.archived or turn.archive_request or turn.cancelled or (turn.closed and not allow_closed)
            or turn.context_retry_stop
            or (turn.tool_stall and read_stall_step is None)
            or turn.planning or turn.session_hook == "session_hook.started"):
        return None
    attempt = turn.recoverable_provider_attempt
    if attempt is None:
        attempt = turn.provider_attempt
        if (turn.inflight is not None or turn.pending_provider_retry or not attempt
                or attempt["step"] != max(turn.steps, default=-1)):
            return None
    step = attempt["step"]
    if (not attempt.get("completion") or (read_stall_step is not None and step != read_stall_step)
            or step in turn.checkpoints or step == turn.check_reminder_step
            or (turn.response_repair and step < turn.response_repair["step"])
            or any(step < repair for repair in turn.findings_repairs)
            or (turn.final_redraft and step < turn.final_redraft[0])
            or check_follows_rejected_proposal(turn, turn.check_reminder_step)):
        return None
    saved = turn.steps.get(step)
    if saved is not None and (saved["calls"] or saved.get("tool_round_rejected") or saved.get("retry_truncated_tool_stream")):
        return None
    if any(turn.call_key(number, call["id"]) not in turn.results
           for number, row in turn.steps.items() for call in row["calls"]):
        return None
    return attempt


def _recorded_charge(turn, reply, key, provider, model):
    """Bind the saved charge to a recorded route or the original direct instance."""
    if turn.interactive and (saved_route := turn.opened.get("budget_route")):
        from wairu.sessions.swarm_routes import MemberRoute

        route = MemberRoute(**saved_route)
    else:
        route = turn.headless_budget_route
    if turn.pool is not None or route is not None:
        if turn.pool is None and reply.pool is not None:
            raise UnsettledTurn("budget_unconfirmed", "The saved reply belongs to an unexpected pool")
        return saved_completion_spend(reply, key, turn, pool=turn.pool, route=route)

    # Earlier direct headless openings bind the instance and selected model
    # through the launch contract. The actual quote independently pins both.
    usage = reply.usage
    if (reply.pool is not None or reply.spend_attempt_id != key or not provider
            or usage.configured_instance != provider or not usage.reported_model
            or (model is not None and usage.reported_model != model)):
        raise UnsettledTurn("budget_unconfirmed", "The saved reply lacks its original direct charge identity")
    return {"attempt": key, "model": usage.reported_model,
            "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}


def _charge_verifier(turn, reply, spend):
    from wairu.sessions.spending import BudgetLedger, coding_charge_options

    ledger = BudgetLedger(turn.journal, turn.workspace)
    usage = {key: spend[key] for key in ("prompt_tokens", "completion_tokens")}

    def check(db):
        try:
            ledger.check_settled(
                db, turn.budget_id, turn.budget_owner, spend["attempt"], spend["model"], usage,
                configured_instance=reply.usage.configured_instance, **coding_charge_options(turn, spend),
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise UnsettledTurn("budget_unconfirmed", "The model step has no matching within-budget settlement") from exc

    return check


def has_recoverable_answer_draft(turn):
    """Check whether the original ledger can supply a reply without a model provider."""
    with turn.journal.transaction() as db:
        if turn.managed_budget_route is not None:
            return turn.pending_openrouter_reply_in(db) == "settled"
        return turn.pending_card_reply_in(db) is not None


def saved_terminal_answer(turn, reply):
    """Return the saved final text and its optional structured result."""
    if (reply is None or reply.assistant.tool_calls or reply.assistant.metadata.get("llmcore_tool_proposal_rejection")
            or (reply.stream_finish_reason or reply.usage.finish_reason) != "stop"):
        return None
    answer = reply.assistant.content
    if not isinstance(answer, str) or not answer.strip():
        return None
    structured = None
    if turn.response_schema is not None:
        check = turn.check_structured_answer({"step": (turn.provider_attempt or {}).get("step"), "text": answer})
        if check.reason is not None and turn.response_repair is None:
            return None
        structured = turn.response_schema.result(check, turn.response_repair is not None)
    return answer, structured


async def recover_recorded_answer(client, turn, attempt, session_id, *, provider=None, model=None,
                                  retained_reply=False):
    """Verify and adopt a complete reply without model calls or tool dispatch."""
    if turn.steering_enabled and await asyncio.to_thread(queued_steering, turn):
        return None
    participant_live = bool(turn.opened.get("participant_guidance", {}).get("live"))
    if participant_live:
        from wairu.sessions.participant_inbox import queued_participant_input

        if await asyncio.to_thread(queued_participant_input, turn):
            return None
    if check_reminder_needed(turn) or (required_edits_report(turn) or {}).get("missing"):
        return None
    step, completion = attempt["step"], attempt["completion"]
    reply = await read_bound_saved_completion(client, completion, session_id)
    if reply is None and retained_reply:
        from wairu.sessions.spending import BudgetLedger

        ledger = BudgetLedger(turn.journal, turn.workspace)
        guard = await asyncio.to_thread(ledger.bind, turn.budget_id, turn.budget_owner)

        def verify_charge(saved):
            return _recorded_charge(turn, saved, completion["key"], provider, model)

        if managed := turn.managed_budget_route:
            reply = await recover_settled_openrouter_completion(
                client, completion, managed, guard, verify_reply=verify_charge,
                adopt_if=lambda saved: saved_terminal_answer(turn, saved) is not None,
            )
        else:
            reply = await recover_bound_card_completion(
                client, turn, completion, guard, pool=turn.pool, verify_reply=verify_charge,
                adopt_if=lambda saved: saved_terminal_answer(turn, saved) is not None,
            )
    final = saved_terminal_answer(turn, reply)
    if final is None:
        return None
    answer, structured = final
    spend, check_charge = None, None
    if completion.get("spend"):
        spend = _recorded_charge(turn, reply, completion["key"], provider, model)
        check_charge = _charge_verifier(turn, reply, spend)
    elif reply.spend_attempt_id is not None:
        raise UnsettledTurn("budget_unconfirmed", "The saved reply belongs to an unexpected spending attempt")

    session = await confirm_saved_completion_session(client, session_id, reply)
    if settled := turn.steps.get(step):
        if settled["text"] != answer or settled.get("runtime") != completion["runtime"]:
            raise UnsettledTurn("history_changed", "The saved answer differs from the settled model step")
        if settled.get("spend") != spend:
            raise UnsettledTurn("budget_unconfirmed", "The saved reply does not match the settled model charge")
    else:
        finish = {}
        if reply.stream_finish_reason:
            finish["stream_finish_reason"] = reply.stream_finish_reason
        elif turn.records_buffered_finish_reason:
            finish["buffered_finish_reason"] = "stop"
        if turn.interactive:
            from wairu.sessions.session_forks import capture_fork_boundary

            boundary = await capture_fork_boundary(client, turn.opened, session_id, reply.assistant.id, answer,
                                                   session=session)
            if boundary is not None:
                finish["fork_boundary"] = boundary
        packet = attempt.get("review_notices")
        await turn.add(
            "attempt.reconciled", str(step), step=step, text=answer, calls=[],
            runtime=completion["runtime"], attempt_sequence=attempt["sequence"], assistant_id=reply.assistant.id,
            history=history_receipt(session.messages)["digest"]
            if turn.response_schema or turn.steering_enabled or participant_live else None,
            model_usage=capture_model_usage(reply), before_insert=check_charge, **finish,
            **({"spend": spend} if spend is not None else {}),
            **({"review_notice_cursor": notice_tip(packet)} if packet is not None else {}),
        )
    results = [turn.results[turn.call_key(number, call["id"])]
               for number, row in sorted(turn.steps.items()) for call in row["calls"]]
    outcome = ToolTurnResult(
        response_text=answer, structured_output=structured,
        tools_executed=[row["result"] for row in results if row["executed"]],
        pending_approvals=[row["pending"] for row in results if row["pending"]],
        tool_round_limit_reached=turn.tool_round_limit_reached,
        output_truncated=bool(turn.truncated_tool_stream),
    )
    return outcome, check_charge
