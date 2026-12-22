"""Settle stored replies and checked worker results without providers."""

import asyncio
import logging
import sqlite3
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

from wairu.sessions.coding_archive import (
    confirm_saved_completion_session,
    read_bound_saved_completion,
    recover_bound_card_completion,
    recover_settled_openrouter_completion,
    saved_completion_spend,
    storage_binding,
)
from wairu.sessions.coding_receipts import history_receipt
from wairu.sessions.goal_candidate_checks import CandidateChanged
from wairu.sessions.goal_rounds import GoalDeadlineReached
from wairu.sessions.journal import JournalConflict
from wairu.sessions.reactive_compaction import recovered_handoff_event
from wairu.sessions.recorded_answer import recorded_answer_attempt, saved_terminal_answer
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_completed_members import (
    is_foreground_swarm_effect,
    retain_completed_member_in,
    validate_member_result_in,
)
from wairu.sessions.swarm_continuations import continuation_records
from wairu.sessions.swarm_control import (
    StopBeforeDispatch,
    dispatch_hold_in,
    ensure_dispatch_control,
)
from wairu.sessions.swarm_draft_checks import verified_checkpoint, verified_checkpoint_in
from wairu.sessions.swarm_findings import finding_completion, finding_summary, findings_pass
from wairu.sessions.swarm_history import WorkerTranscriptUnavailable, review_transcript
from wairu.sessions.swarm_inbox import close_idle_inbox_in
from wairu.sessions.swarm_job_notices import notice_tip
from wairu.sessions.swarm_offline_settlement import tally_saved_worker_turn
from wairu.sessions.swarm_parent import require_parent_effect
from wairu.sessions.swarm_required_paths import assigned_required_paths, worker_path_edits
from wairu.sessions.swarm_rejected_proposal import publish_lite_cutoff_transcript
from wairu.sessions.swarm_submissions import admitted_draft_check
from wairu.sessions.swarm_timeline import (
    replay_worker_turn,
    require_worker_result_admission,
    swarm_batch_events,
    swarm_worker_turns,
)
from wairu.sessions.swarm_worktrees import WorkerCheckout, count_worktree_writes
from wairu.sessions.turn_cancellation import cancellation_requested_in
from wairu.sessions.turn_usage import capture_model_usage
from wairu.sessions.usage import UsageRoute, UsageTally, estimate_usage_cost
from wairu.sessions.verified_goals import GoalRevisionChanged
from wairu.sessions.worktrees import Worktrees

logger = logging.getLogger(__name__)


class _UnfinishedReply(ValueError):
    """A saved assistant needs another turn or an owner decision."""


def _eligible_attempt(turn, parent_effect):
    worker = turn.worker
    if (worker.engine is not None or not worker.guarded
            or (worker.checkout and worker.owner_memory)
            or turn.review_invalidation or turn.response_schema
            or turn.effects.keys() - turn.results.keys()
            or (turn.closed and (turn.closed.get("tool_stop") or turn.closed.get("output_truncated")))):
        return None
    attempt = recorded_answer_attempt(
        turn, category="swarm-turn", allow_closed=True, read_stall_step=turn.read_stall_finding_step,
    )
    if not attempt or not attempt["completion"].get("tool_stream") or not attempt["completion"].get("spend"):
        return None
    if (retry := turn.context_retry) and (
        attempt["sequence"] <= retry["sequence"] or attempt.get("context_retry_sequence") != retry["sequence"]
    ):
        return None
    if worker.checkout and not worker.draft_check and not _goal_checkpoint(attempt, parent_effect):
        return None
    return attempt


def _goal_checkpoint(attempt, parent_effect):
    return attempt.get("goal_candidate_checkpoint") if parent_effect and "goal" in parent_effect else None


def _closed_checked_draft(turn):
    if (summary := turn.closed_checked_draft_report) is None:
        return None
    step = turn.steps[max(turn.steps)]
    usage = step.get("worker_usage") or step.get("model_usage", {}).get("fields", {})
    service = {key: usage[key] for key in ("provider", "model", "configured_instance", "reported_model", "adapter_provider")
               if usage.get(key)}
    store = (turn.provider_attempt or {}).get("completion", {}).get("store")
    if store and {"provider", "model", "configured_instance"} <= service.keys():
        return store, service, summary
    return None


def saved_worker_candidates(receipt, roster, parent_effect, *, selection=()):
    """Find attempts that may have a saved answer, without adopting it."""
    pending = {member["ordinal"]: member["stream_origin"] for member in roster["members"]
               if member["state"] == "started" and member.get("generation", 1) == receipt.generation
               and (not selection or member["ordinal"] in selection)
               and "stop_requested_at" not in member and not member.get("retained_completion")}
    if not pending:
        return None, []
    checked_drafts = parent_effect is None or is_foreground_swarm_effect(parent_effect)
    grouped = defaultdict(list)
    with receipt.journal.transaction() as db:
        db.execute("BEGIN")
        _, manifest, _, starts = swarm_batch_events(db, receipt, None)
        if parent_effect is not None:
            if manifest.get("parent_effect") != parent_effect:
                raise JournalConflict("The saved workers do not belong to the recorded parent effect")
            opening = manifest if {"workflow", "goal", "root_batch"}.intersection(parent_effect) else None
            require_parent_effect(db, receipt, parent_effect, opened=opening)
        for ordinal, origin, iteration, _, _, worker in swarm_worker_turns(
            receipt.journal, db, receipt, manifest, starts, None, {},
        ):
            if pending.get(ordinal) == origin and (
                (worker.engine is None and worker.guarded) or (checked_drafts and admitted_draft_check(manifest, ordinal))
            ):
                turn = replay_worker_turn(worker, iteration, manifest, receipt.generation)
                turn.load_in(db)
                require_worker_result_admission(db, turn, starts, turn.tail)
                grouped[ordinal].append(turn)
        if is_foreground_swarm_effect(parent_effect) and any(_closed_checked_draft(turns[-1]) for turns in grouped.values()):
            require_parent_effect(db, receipt, parent_effect, opened=manifest)
    candidates = [
        turns for turns in grouped.values()
        if all(turn.iteration == i for i, turn in enumerate(turns)) and all(turn.closed for turn in turns[:-1])
        and (_eligible_attempt(turns[-1], parent_effect) or (checked_drafts and _closed_checked_draft(turns[-1])))
    ]
    return manifest, candidates


def _append_turn(receipt, db, turn, kind, key, body):
    sequence = receipt.journal.append_in_transaction(
        db, stream=turn.id, workspace=turn.workspace, parent=turn.parent, category=turn.category,
        expected_tail=turn.tail, command=f"{kind}/{key}", kind=kind, body=body,
    )
    turn._apply(kind, body, sequence)
    turn.tail = sequence


@contextmanager
def _saved_result_transaction(receipt, manifest, turns, checkout, parent_effect):
    lease = checkout.worktrees.coordinator.claim(wait_seconds=10) if checkout else nullcontext()
    with lease, receipt.journal.write_receipts() as db:
        batch = db.execute("SELECT tail FROM streams WHERE id=?", (receipt.id,)).fetchone()
        if batch is None or batch["tail"] != receipt.tail:
            raise JournalConflict("The reviewed roster has changed")
        if parent_effect is not None:
            bind_grant = ({"workflow", "goal", "root_batch"}.intersection(parent_effect)
                          or turns[-1].closed_checked_draft_report is not None)
            opening = manifest if bind_grant else None
            require_parent_effect(db, receipt, parent_effect, opened=opening)
        ensure_dispatch_control(db)
        if dispatch_hold_in(db, receipt.id) is not None:
            raise JournalConflict("The Swarm dispatch hold changed before reply settlement")
        for iteration in turns:
            expected = iteration.tail
            iteration.load_in(db)
            if expected != iteration.tail:
                raise JournalConflict("The reviewed worker turn has changed")
        turn = turns[-1]
        worker = turn.worker
        worker.require_current(db, publishing_saved_reply=True)
        if turn.cancellation_enabled and cancellation_requested_in(db, turn.workspace, turn.id):
            raise _UnfinishedReply("The worker has a pending cancellation")
        yield db


def _retain(receipt, manifest, turns, reply, session, step_body, result, checkout, parent_effect, goal_checkpoint,
            *, handoff_event):
    with _saved_result_transaction(receipt, manifest, turns, checkout, parent_effect) as db:
        turn = turns[-1]
        worker = turn.worker
        if goal_checkpoint:
            _require_goal_checkpoint(checkout, goal_checkpoint)
        step, spend = step_body["step"], step_body["spend"]
        pin, answer = step_body["worker_output_session"]["session"], step_body["text"]
        if settled := turn.steps.get(step):
            if (any(settled.get(field) != step_body[field] for field in ("spend", "text", "runtime", "history"))
                    or settled.get("worker_output_session", step_body["worker_output_session"]) != step_body["worker_output_session"]):
                raise JournalConflict("The saved reply differs from the settled worker step")
        else:
            turn.delivery(reply, spend, (), recovered=True, session=session)(db)
            _append_turn(receipt, db, turn, "attempt.reconciled", str(step), step_body)
        if worker.required_reads:
            result.read_evidence = turn._read_evidence_in(db)
            if not result.read_evidence["verified"]:
                raise _UnfinishedReply("The saved reply did not complete the required reads")
        report_from_stop = False
        finding_read_stall_at = None
        if worker.finding_policy is not None:
            if turn.tool_stall:
                normalized = turn.read_stall_finding_answer(turn.steps[step])
                if normalized is None:
                    raise _UnfinishedReply("The read-stall synthesis did not supply a checked report")
                finding_read_stall_at = turn.tool_stall["sequence"]
            else:
                normalized = turn.normalize_finding_answer(answer)
                report_from_stop = normalized != answer
            answer = turn.assemble_finding_answer(normalized)
            result.finding_evidence = turn._finding_evidence_in(db, answer)
            if not findings_pass(result.finding_evidence):
                raise _UnfinishedReply("The saved reply did not complete the required findings")
            result.summary = finding_summary(result.finding_evidence)
            if result.summary != finding_completion(answer, worker.finding_policy):
                result.transcript = None
        if worker.steering and not close_idle_inbox_in(db, worker.batch, worker.member, worker.generation):
            raise _UnfinishedReply("The worker has a newer queued instruction")
        if checkout:
            if not result.transcript:
                raise _UnfinishedReply("The writer has no settled transcript")
            result.worktree_writes = count_worktree_writes(
                receipt.journal, worker.workspace, worker.parent, worker.batch,
                worker.member, worker.origin, checkout.binding["assignment"],
            )
            if goal_checkpoint:
                result.worktree_checkpoint = goal_checkpoint
            else:
                _retain_checked_edit(db, receipt, manifest, worker, checkout, result)
        close = {"response": answer, "output_pin": pin}
        if report_from_stop:
            close["finding_report_from_stop"] = True
        if finding_read_stall_at is not None:
            close["finding_report_after_read_stall"] = finding_read_stall_at
        if (reached := turn.tool_round_limit_reached) is not None:
            close["tool_round_limit_reached"] = reached
        for key in ("read_evidence", "finding_evidence"):
            if (evidence := getattr(result, key)) is not None:
                close[key] = evidence
        if turn.closed:
            if any(turn.closed.get(key) != expected for key, expected in close.items()):
                raise JournalConflict("The saved reply differs from the closed worker turn")
        else:
            _append_turn(receipt, db, turn, "turn.closed", "", close)
        if handoff_event is not None:
            receipt.journal.append_in_transaction(db, **handoff_event)
        _retain_result(db, receipt, manifest, turns, result)


def _retain_result(db, receipt, manifest, turns, result):
    tally = UsageTally()
    for iteration in turns:
        result.tools_used.extend(tool["tool_name"] for tool in iteration.executed_tool_results())
        tally_saved_worker_turn(db, iteration, tally)
    result.input_tokens, result.output_tokens, result.cost_usd = tally.input_tokens, tally.output_tokens, tally.cost_usd
    result.metered_calls, result.unmetered_calls, result.priced_calls = tally.calls, tally.unmetered_calls, tally.priced_calls
    result.reported_fees_usd, result.fee_calls = tally.reported_fees_usd, tally.fee_calls
    body = {"ordinal": turns[-1].worker.member, "generation": receipt.generation, "result": result.to_dict()}
    validate_member_result_in(db, receipt, manifest, body)
    retain_completed_member_in(db, receipt, body)


def _retain_checked_draft(receipt, manifest, turns, result, checkout, parent_effect):
    with _saved_result_transaction(receipt, manifest, turns, checkout, parent_effect) as db:
        turn = turns[-1]
        worker = turn.worker
        if turn.closed_checked_draft_report != result.summary:
            raise JournalConflict("The saved worker report changed before delivery")
        turn._check_verified_draft_completion(db, turn.closed)
        if worker.steering and not close_idle_inbox_in(db, worker.batch, worker.member, worker.generation):
            raise _UnfinishedReply("The worker has a newer queued instruction")
        if worker.guarded:
            ledger = BudgetLedger(receipt.journal, worker.workspace)
            for iteration in turns:
                for step in iteration.steps.values():
                    iteration.check_spend(ledger, step["spend"], db=db)
        result.worktree_writes = count_worktree_writes(
            receipt.journal, worker.workspace, worker.parent, worker.batch, worker.member,
            worker.origin, checkout.binding["assignment"],
        )
        _retain_checked_edit(db, receipt, manifest, worker, checkout, result)
        _retain_result(db, receipt, manifest, turns, result)


async def _verify_saved_checkout(receipt, worker, checkout):
    try:
        await asyncio.to_thread(verified_checkpoint, checkout, receipt, worker.member, worker.origin, worker.draft_check)
    except (ValueError, OSError) as exc:
        raise _UnfinishedReply("The checked checkout or verifier receipt changed. Restore the verified revision.") from exc


async def _retain_checked_candidate(client, receipt, manifest, turns, parent_effect, store, service, summary):
    from wairu.subagents import SubagentResult

    turn = turns[-1]
    worker = turn.worker
    if storage_binding(client) != store:
        raise _UnfinishedReply("The saved worker belongs to a different transcript store. Use its original profile.")
    worktrees = await asyncio.to_thread(Worktrees, receipt.journal, Path(worker.workspace))
    checkout = WorkerCheckout(worktrees, worker.checkout.binding)
    await _verify_saved_checkout(receipt, worker, checkout)
    result = SubagentResult(
        ok=True, summary=summary, iterations=len(turns), last_service=service,
        lite_verified_draft_cutoff=bool(turn.closed.get("lite_verified_draft_cutoff")),
        darwin_verified_draft_stop=bool(turn.closed.get("darwin_verified_draft_stop")),
    )
    try:
        if result.lite_verified_draft_cutoff:
            result.session_id = await publish_lite_cutoff_transcript(client, worker, result)
            output_pin = None
        elif worker.engine is None:
            result.session_id = worker.session
            output_pin = turn.closed["output_pin"]
        else:
            from wairu.sessions.swarm_darwin_archive import publish_darwin_transcript

            sources = continuation_records(manifest)
            source = sources[worker.member - 1]["history"] if worker.member <= len(sources) else None
            result.session_id, output_pin = await publish_darwin_transcript(
                client, worker, result, source=source, include_output_pin=True,
            )
        result.transcript = await review_transcript(client, result.to_dict(), output_pin=output_pin)
    except WorkerTranscriptUnavailable as exc:
        raise _UnfinishedReply("The saved transcript store is unavailable. Retry when it returns.") from exc
    except ValueError as exc:
        raise _UnfinishedReply("The saved transcript could not be verified. Restore the original transcript.") from exc
    await receipt.journal.run_write(_retain_checked_draft, receipt, manifest, turns, result, checkout, parent_effect)
    return True


def _retain_checked_edit(db, receipt, manifest, worker, checkout, result):
    if not result.worktree_writes:
        raise _UnfinishedReply("The checked writer has no recorded edit")
    if paths := assigned_required_paths(manifest, worker.member):
        result.required_edits = worker_path_edits(worker, paths, result.iterations)
        if result.required_edits["missing"]:
            raise _UnfinishedReply("The checked writer has unconfirmed required file edits")
    result.worktree_checkpoint, result.verified_draft = verified_checkpoint_in(
        db, checkout, receipt, worker.member, worker.origin, worker.draft_check,
    )


def _require_goal_checkpoint(checkout, checkpoint):
    try:
        if checkout.worktrees.worker_checkpoint(checkout.binding) == checkpoint:
            return
    except (OSError, ValueError) as exc:
        raise CandidateChanged("The goal worktree differs from the saved request") from exc
    raise CandidateChanged("The goal worktree differs from the saved request")


async def _retain_candidate(client, receipt, manifest, turns, parent_effect):
    from wairu.subagents import SubagentResult

    turn = turns[-1]
    worker = turn.worker
    attempt = _eligible_attempt(turn, parent_effect)
    binding = attempt["completion"]
    key = binding["key"]
    checkout = None
    goal_checkpoint = None
    if worker.checkout:
        worktrees = await asyncio.to_thread(Worktrees, receipt.journal, Path(worker.workspace))
        checkout = WorkerCheckout(worktrees, worker.checkout.binding)
        goal_checkpoint = _goal_checkpoint(attempt, parent_effect)
        if goal_checkpoint:
            await asyncio.to_thread(_require_goal_checkpoint, checkout, goal_checkpoint)
        else:
            await _verify_saved_checkout(receipt, worker, checkout)

    def verified_spend(saved_reply):
        route = None if turn.pool is not None else worker.route
        return saved_completion_spend(saved_reply, key, turn, pool=turn.pool, route=route)

    def completed_answer(saved_reply):
        terminal = saved_terminal_answer(turn, saved_reply)
        if terminal is not None:
            step = {
                "step": attempt["step"],
                "text": terminal[0],
                "stream_finish_reason": saved_reply.stream_finish_reason or saved_reply.usage.finish_reason,
            }
            answer = (turn.read_stall_finding_answer(step) if turn.tool_stall else turn.finding_answer_from_step(step))
            summary = finding_completion(answer, worker.finding_policy)
            if summary is not None:
                return terminal[0], summary
        return None

    reply = await read_bound_saved_completion(client, binding, worker.session)
    if reply is None:
        ledger = BudgetLedger(receipt.journal, receipt.workspace)
        guard = await asyncio.to_thread(ledger.bind, turn.budget_id, turn.spend_owner_for_completion(key))
        if managed := turn.managed_budget_route:
            reply = await recover_settled_openrouter_completion(
                client, binding, managed, guard, verify_reply=verified_spend,
                adopt_if=lambda saved_reply: completed_answer(saved_reply) is not None,
            )
        else:
            reply = await recover_bound_card_completion(
                client, turn, binding, guard, pool=turn.pool, verify_reply=verified_spend,
                adopt_if=lambda saved_reply: completed_answer(saved_reply) is not None,
            )
    terminal = completed_answer(reply)
    if terminal is None:
        return False
    answer, summary = terminal
    session = await confirm_saved_completion_session(client, worker.session, reply)
    handoff_event = recovered_handoff_event(client, turn, session)
    spend = verified_spend(reply)
    usage = capture_model_usage(reply)
    fields = usage["fields"]
    route = UsageRoute.observed(fields.get("provider"), fields.get("model"), fields.get("configured_instance"))
    body = {
        "step": attempt["step"], "text": answer, "calls": [], "runtime": binding["runtime"],
        "attempt_sequence": attempt["sequence"], "assistant_id": reply.assistant.id,
        "history": history_receipt(session.messages)["digest"], "spend": spend, "model_usage": usage,
        "stream_finish_reason": reply.stream_finish_reason or reply.usage.finish_reason,
        "worker_output_session": {"session": asdict(reply.output_pin), "store": binding["store"]},
        "worker_estimated_cost_usd": estimate_usage_cost(client, route, fields) if route else None,
    }
    if "review_notices" in attempt:
        body["review_notice_cursor"] = notice_tip(attempt["review_notices"])
    result = SubagentResult(ok=True, summary=summary, iterations=len(turns), session_id=worker.session,
                            last_service={key: getattr(reply.usage, key) for key in (
                                "provider", "model", "configured_instance", "reported_model", "adapter_provider",
                            )})
    if worker.owner_memory is None:
        try:
            result.transcript = await review_transcript(
                client, result.to_dict(), output_pin=body["worker_output_session"]["session"], verified_session=session,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.debug("No closed worker history (%s)", type(exc).__name__)
    await receipt.journal.run_write(
        _retain, receipt, manifest, turns, reply, session, body, result, checkout, parent_effect, goal_checkpoint,
        handoff_event=handoff_event,
    )
    return True


async def retain_saved_worker_answers(receipt, roster, *, open_sessions, parent_effect=None, selection=(), refusals=None):
    """Use the pinned session store and locally verifiable usage or accounting receipts."""
    from llmcore.api import LLMCore
    from llmcore.exceptions import LLMCoreError

    if (roster["state"] != "open" or "dispatch_paused_at" in roster
            or getattr(LLMCore, "supports_optional_default_provider", False) is not True
            or getattr(LLMCore, "supports_scoped_provider_startup", False) is not True):
        return False
    manifest, candidates = await asyncio.to_thread(saved_worker_candidates, receipt, roster, parent_effect, selection=selection)
    if not candidates:
        return False
    retained = False
    try:
        async with open_sessions() as sessions:
            for turns in candidates:
                ordinal = turns[-1].worker.member
                try:
                    with turns[-1].claim():
                        if ((parent_effect is None or is_foreground_swarm_effect(parent_effect))
                                and (checked := _closed_checked_draft(turns[-1]))):
                            retained |= await _retain_checked_candidate(sessions, receipt, manifest, turns, parent_effect, *checked)
                        else:
                            retained |= await _retain_candidate(sessions, receipt, manifest, turns, parent_effect)
                except (CandidateChanged, GoalDeadlineReached, GoalRevisionChanged):
                    raise
                except (OSError, ValueError, sqlite3.Error, StopBeforeDispatch) as exc:
                    logger.debug("Saved worker reply remains pending (%s)", type(exc).__name__)
                    if refusals is not None:
                        refusals[ordinal] = (
                            str(exc) if isinstance(exc, _UnfinishedReply)
                            else "The saved reply or its recorded evidence could not be verified."
                        )
    except (LLMCoreError, OSError) as exc:
        logger.debug("Cannot open the saved worker sessions (%s)", type(exc).__name__)
        if refusals is not None:
            for turns in candidates:
                refusals.setdefault(turns[-1].worker.member, "Could not open the original transcript store.")
    return retained
