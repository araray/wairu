"""Recover a completed headless Lite answer using only local evidence."""

from __future__ import annotations

from wairu.sessions.coding_archive import (
    confirm_saved_completion_session,
    read_bound_saved_completion,
)
from wairu.sessions.coding_receipts import UnsettledTurn, history_receipt
from wairu.sessions.required_check import check_follows_rejected_proposal, check_reminder_needed
from wairu.sessions.required_edits import required_edits_report
from wairu.sessions.swarm_job_notices import notice_tip
from wairu.sessions.tool_dispatch import ToolTurnResult
from wairu.sessions.turn_steering import queued_steering
from wairu.sessions.turn_usage import capture_model_usage


def headless_answer_attempt(turn):
    """Return the pinned candidate only when the journal needs no further work."""
    if (turn is None or not turn.opened or not turn.step_scoped or turn.budget_id or turn.paused
            or turn.archived or turn.archive_request or turn.cancelled or turn.closed or turn.context_retry_stop
            or turn.tool_stall or turn.session_hook == "session_hook.started"):
        return None
    attempt = turn.recoverable_provider_attempt
    if attempt is None:
        attempt = turn.provider_attempt
        if (turn.inflight is not None or turn.pending_provider_retry or not attempt
                or attempt["step"] != max(turn.steps, default=-1)):
            return None
    step = attempt["step"]
    if (not attempt.get("completion") or attempt["completion"].get("spend")
            or step in turn.checkpoints or step == turn.check_reminder_step
            or (turn.response_repair and step < turn.response_repair["step"])
            or (turn.final_redraft and step < turn.final_redraft[0])
            or check_follows_rejected_proposal(turn, turn.check_reminder_step)):
        return None
    saved = turn.steps.get(step)
    if saved is not None and (saved["calls"] or saved.get("tool_round_rejected")):
        return None
    if any(turn.call_key(number, call["id"]) not in turn.results
           for number, row in turn.steps.items() for call in row["calls"]):
        return None
    return attempt


async def recover_headless_answer(client, turn, attempt, session_id):
    """Verify and adopt a complete reply without model calls or tool dispatch."""
    if turn.steering_enabled and queued_steering(turn):
        return None
    if check_reminder_needed(turn) or (required_edits_report(turn) or {}).get("missing"):
        return None
    step, completion = attempt["step"], attempt["completion"]
    reply = await read_bound_saved_completion(client, completion, session_id)
    if (reply is None or reply.assistant.tool_calls or reply.assistant.metadata.get("llmcore_tool_proposal_rejection")
            or (reply.stream_finish_reason or reply.usage.finish_reason) != "stop"):
        return None
    if reply.spend_attempt_id is not None:
        raise UnsettledTurn("budget_unconfirmed", "The saved reply belongs to an unexpected spending attempt")
    answer = reply.assistant.content
    if not isinstance(answer, str) or not answer.strip():
        return None
    structured = None
    if turn.response_schema is not None:
        check = turn.response_schema.check(answer)
        if check.reason is not None and turn.response_repair is None:
            return None
        structured = turn.response_schema.result(check, turn.response_repair is not None)
    if settled := turn.steps.get(step):
        if settled["text"] != answer or settled.get("runtime") != completion["runtime"]:
            raise UnsettledTurn("history_changed", "The saved answer differs from the settled model step")
    else:
        session = await confirm_saved_completion_session(client, session_id, reply)
        finish = {}
        if reply.stream_finish_reason:
            finish["stream_finish_reason"] = reply.stream_finish_reason
        elif turn.records_buffered_finish_reason:
            finish["buffered_finish_reason"] = "stop"
        packet = attempt.get("review_notices")
        await turn.add(
            "attempt.reconciled", str(step), step=step, text=answer, calls=[],
            runtime=completion["runtime"], attempt_sequence=attempt["sequence"], assistant_id=reply.assistant.id,
            history=history_receipt(session.messages)["digest"] if turn.response_schema or turn.steering_enabled else None,
            model_usage=capture_model_usage(reply), **finish,
            **({"review_notice_cursor": notice_tip(packet)} if packet is not None else {}),
        )
    results = [turn.results[turn.call_key(number, call["id"])]
               for number, row in sorted(turn.steps.items()) for call in row["calls"]]
    return ToolTurnResult(
        response_text=answer, structured_output=structured,
        tools_executed=[row["result"] for row in results if row["executed"]],
        pending_approvals=[row["pending"] for row in results if row["pending"]],
        tool_round_limit_reached=turn.tool_round_limit_reached,
        output_truncated=bool(turn.truncated_tool_stream),
    )
