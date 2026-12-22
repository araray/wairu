"""Close a proved terminal batch without reopening a model session."""

import json
from contextlib import nullcontext
from pathlib import Path
from uuid import UUID

from wairu.plugins.patch_files import PATCH_FILES
from wairu.sessions.context_retry_evidence import format_context_retry_stop, saved_context_stop
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_completed_members import (
    discard_member_completions_in,
    is_foreground_swarm_effect,
    keeps_member_completions,
    retained_member_body_in,
    retained_member_positions_in,
    validate_member_result_in,
)
from wairu.sessions.swarm_control import dispatch_hold_in, ensure_dispatch_control, member_stops_in
from wairu.sessions.swarm_draft_checks import passing_draft_in, verified_checkpoint_in
from wairu.sessions.swarm_parent import require_parent_effect
from wairu.sessions.swarm_retry import supersede_queued_retries
from wairu.sessions.swarm_scheduling import RouteScheduler
from wairu.sessions.swarm_submissions import admitted_draft_check, operator_admission
from wairu.sessions.swarm_timeline import (
    replay_worker_turn,
    require_worker_result_admission,
    swarm_batch_events,
    swarm_worker_turns,
)
from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WorkerCheckout, member_worktrees
from wairu.sessions.turn_usage import model_step_receipts_in
from wairu.sessions.usage import UsageTally
from wairu.sessions.worktrees import Worktrees


def tally_saved_worker_turn(db, turn, usage):
    for step, observed, _ in model_step_receipts_in(db, turn, turn.steps):
        fields = observed.get("fields") or turn.steps[step].get("worker_usage", {})
        prompt, completion = fields.get("prompt_tokens"), fields.get("completion_tokens")
        usage.record_reported_fee(fields.get("reported_cost_usd"))
        if prompt is None and completion is None:
            usage.record_unmetered()
        else:
            usage.record_call(prompt or 0, completion or 0, complete=prompt is not None and completion is not None,
                              cost_usd=turn.steps[step].get("worker_estimated_cost_usd"))


def _recorded_worker_turns(db, receipt, manifest, starts, ordinal, origin):
    if starts.get((ordinal, receipt.generation), {}).get("origin") != origin:
        raise JournalConflict("The worker's generation changed")
    turns = []
    for _, turn_origin, iteration, _, _, worker in swarm_worker_turns(
        receipt.journal, db, receipt, manifest, starts, ordinal, {},
    ):
        if turn_origin != origin:
            continue
        if iteration != len(turns):
            raise ValueError("The worker has incomplete iteration receipts")
        turn = replay_worker_turn(worker, iteration, manifest, receipt.generation)
        turn.load_in(db)
        require_worker_result_admission(db, turn, starts, turn.tail)
        turns.append(turn)
    if not turns:
        raise ValueError("The worker has no recorded turn")
    return turns


def _recorded_worker_result(db, turns):
    from wairu.subagents import SubagentResult

    usage = UsageTally()
    tools_used = []
    writes = 0
    for turn in turns:
        for result in turn.executed_tool_results():
            name = result["tool_name"]
            tools_used.append(name)
            if name in WORKTREE_EDITS | {PATCH_FILES} and result.get("success") is True:
                writes += 1
        tally_saved_worker_turn(db, turn, usage)
    worker = turns[-1].worker
    return SubagentResult(
        iterations=len(turns), tools_used=tools_used, session_id=worker.session,
        worktree_writes=writes if worker.checkout else None,
        input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, cost_usd=usage.cost_usd,
        metered_calls=usage.calls, unmetered_calls=usage.unmetered_calls, priced_calls=usage.priced_calls,
        reported_fees_usd=usage.reported_fees_usd, fee_calls=usage.fee_calls,
    )


def _stopped_member_result(db, receipt, manifest, starts, member):
    ordinal, origin = member["ordinal"], member["stream_origin"]
    turns = _recorded_worker_turns(db, receipt, manifest, starts, ordinal, origin)
    for turn in turns:
        if (turn.worker.engine is not None or turn.inflight is not None or turn.pending_provider_retry
                or turn.cancelled or turn.archive_request or turn.session_hook == "session_hook.started"
                or (turn.effects.keys() - turn.results.keys())
                or any(turn.call_key(step, call["id"]) not in turn.results
                       for step, reply in turn.steps.items() for call in reply["calls"])):
            raise ValueError("The stopped worker still has an unresolved request or tool result")
        if turn is not turns[-1] and (not turn.closed or turn.context_retry_stop):
            raise ValueError("An earlier worker turn is still open")

    turn = turns[-1]
    stop = saved_context_stop(turn)
    if (turn.closed or not stop or not turn.context_retry_stop.get("not_sent")
            or {**stop, "turn_id": turn.id, "turn_through_seq": turn.tail} != member["context_stop"]):
        raise JournalConflict("The worker's recorded no-send stop changed")
    result = _recorded_worker_result(db, turns)
    result.error = f"context_recovery_stopped: {format_context_retry_stop(stop)}"
    result.recovery_state = "context_recovery_stopped"
    return {"ordinal": ordinal, "generation": receipt.generation, "result": result.to_dict(),
            "recovered_context_stop": {"turn_id": turn.id, "sequence": stop["sequence"]}}


def commit_offline_swarm_settlement(receipt, state, members, *, parent_effect=None, tower_plan=None, deferred_drafts=None):
    """Publish proved results and optionally close the original generation in one transaction."""
    journal, batch, generation = receipt.journal, receipt.id, receipt.generation
    check_draft = any(member.get("retained_completion") and member.get("draft_check") for member in members)
    worktrees = Worktrees(journal, Path(receipt.workspace)) if check_draft else None
    lease = worktrees.coordinator.claim(wait_seconds=10) if worktrees else nullcontext()
    with lease, journal.write_receipts() as db:
        _, manifest, roster, starts = swarm_batch_events(db, receipt, None)
        tail = roster[-1]
        if tail["sequence"] != receipt.tail or tail["generation"] != generation or tail["kind"] == "batch.closed":
            raise JournalConflict("The reviewed roster has changed")
        tower = manifest.get("operator_submission", {}).get("tower")
        if tower is not None or tower_plan is not None:
            if (tower_plan is None or tower != tower_plan or manifest.get("parent_effect") or parent_effect is not None
                    or any(not member.get("retained_completion") for member in members)):
                raise JournalConflict("Recover these saved workers through their original Tower roster")
            operator_admission(manifest, receipt.workspace)
        elif parent_effect is not None:
            if (state != "open" or manifest.get("parent_effect") != parent_effect
                    or not keeps_member_completions(manifest)
                    or any(not member.get("retained_completion") for member in members)):
                raise JournalConflict("These saved workers do not belong to the recorded parent effect")
            opening = manifest if {"workflow", "root_batch", "goal"}.intersection(parent_effect) else None
            require_parent_effect(db, receipt, parent_effect, opened=opening)
        elif manifest.get("parent_effect"):
            raise JournalConflict("Recover these saved workers through their original parent")
        ensure_dispatch_control(db)
        if dispatch_hold_in(db, batch) is not None:
            raise JournalConflict("The swarm dispatch hold changed. Inspect swarm recovery before settling.")
        stops = member_stops_in(db, receipt.workspace, batch)
        if any((generation, member["ordinal"]) in stops for member in members):
            raise JournalConflict("A stopped worker has a newer owner decision")
        scope = {"stream": batch, "workspace": receipt.workspace, "parent": receipt.parent, "category": receipt.category}
        cursor = receipt.tail
        published = []
        for member in members:
            ordinal = member["ordinal"]
            if member.get("retained_completion"):
                body, start = retained_member_body_in(db, receipt, starts, ordinal)
                body["retained_completion"] = {"start_sequence": start, "settled_from": receipt.tail}
                if body["result"].get("verified_draft"):
                    if worktrees is None or not (check := admitted_draft_check(manifest, ordinal)):
                        raise JournalConflict("The checked writer's admission changed before delivery")
                    checkout = WorkerCheckout(worktrees, member_worktrees(manifest)[ordinal - 1])
                    reason = "The checked checkout or verifier receipt changed. Restore the verified revision."
                    try:
                        current = verified_checkpoint_in(
                            db, checkout, receipt, ordinal, member["stream_origin"], check,
                        )
                        if current != (body["result"]["worktree_checkpoint"], body["result"]["verified_draft"]):
                            raise ValueError("The current verified draft differs from the retained result")
                    except (ValueError, OSError) as exc:
                        if deferred_drafts is None:
                            raise JournalConflict(f"Member {ordinal} · {reason}") from exc
                        deferred_drafts[ordinal] = reason
                        continue
            else:
                body = _stopped_member_result(db, receipt, manifest, starts, member)
            validate_member_result_in(db, receipt, manifest, body)
            cursor = journal.append_in_transaction(db, **scope, expected_tail=cursor, command=f"{generation}:result-{ordinal}",
                                                   kind="member.result", body=body)
            discard_member_completions_in(db, batch, generation, ordinal)
            published.append((cursor, body))
        if state == "open":
            return published
        if manifest.get("route_schedule") == 1:
            RouteScheduler(journal, receipt.workspace).start_generation_in(db, batch, generation, recover_existing=True)
        supersede_queued_retries(db, batch)
        body = {"generation": generation, "state": state}
        if members:
            body["settled_from"] = receipt.tail
        journal.append_in_transaction(db, **scope, expected_tail=cursor, command=f"{generation}:close", kind="batch.closed",
                                      body=body)


def withhold_saved_writer(journal, workspace, batch, member, generation, reviewed_at, *, conversation=None):
    """Withhold a checked writer's report while keeping the worker's recorded history."""
    try:
        batch = UUID(batch).hex
    except ValueError:
        raise ValueError("Use a complete Swarm batch ID.") from None
    if any(type(value) is not int or value < 1 for value in (member, generation, reviewed_at)):
        raise ValueError("Use the member, generation and journal cursor displayed in Swarm recovery.")
    events = journal.events(workspace, "swarm", batch, limit=1)
    opened = events[0]["body"] if events and events[0]["kind"] == "batch.opened" else {}
    effect = opened.get("parent_effect")
    if not is_foreground_swarm_effect(effect) or not keeps_member_completions(opened):
        raise ValueError("Select a saved writer from a recorded foreground Swarm.")
    if conversation is not None and opened["session_id"] != conversation:
        raise ValueError("Open the Swarm's original conversation to withhold its saved result.")

    from wairu.sessions.swarm_receipts import SwarmReceipts

    receipt = SwarmReceipts(journal, workspace, opened["session_id"], batch)
    receipt.generation = generation
    command = f"{generation}:result-{member}"
    with receipt.claim(), journal.write_receipts() as db:
        _, manifest, roster, starts = swarm_batch_events(db, receipt, member)
        if roster[-1]["generation"] != generation:
            raise JournalConflict("The Swarm generation changed. Inspect swarm recovery again.")
        prior = db.execute(
            "SELECT seq, body FROM events WHERE stream=? AND command=? AND kind='member.result'", (batch, command),
        ).fetchone()
        if prior:
            pin = json.loads(prior["body"]).get("withheld_completion")
            if not pin or pin["reviewed_at"] != reviewed_at:
                raise JournalConflict("This worker already has a recorded outcome. Inspect swarm recovery again.")
            return _withholding_receipt(receipt, member, prior["seq"], pin)
        if roster[-1]["sequence"] != reviewed_at or roster[-1]["kind"] == "batch.closed":
            raise JournalConflict("The reviewed roster has changed. Inspect swarm recovery again.")
        require_parent_effect(db, receipt, effect, opened=manifest)
        if (generation, member) in member_stops_in(db, workspace, batch):
            raise JournalConflict("The worker already has a stop decision.")
        retained = retained_member_positions_in(db, batch, generation, reviewed_at)
        if member in retained:
            saved, start = retained_member_body_in(db, receipt, starts, member)
            result = saved["result"]
            if not result.get("verified_draft"):
                raise ValueError("Select a retained writer result with a saved draft check.")
            validate_member_result_in(db, receipt, manifest, saved)
            pin = {"start_sequence": start, "source_sha256": contract_digest(saved),
                   "verification_run": result["verified_draft"]["run"]}
        else:
            pin, result = _closed_writer_source(db, receipt, manifest, starts, member)
        pin["reviewed_at"] = reviewed_at
        withheld = {
            "ok": False, "cancelled": True, "state": "withheld",
            "summary": "The operator withheld the saved writer report and kept the current checkout.",
            **{key: result[key] for key in ("iterations", "tools_used", "usage", "worktree_writes") if key in result},
        }
        sequence = journal.append_in_transaction(
            db, stream=batch, workspace=workspace, parent=receipt.parent, category=receipt.category,
            expected_tail=reviewed_at, command=command, kind="member.result",
            body={"ordinal": member, "generation": generation, "result": withheld, "withheld_completion": pin},
        )
        discard_member_completions_in(db, batch, generation, member)
        return _withholding_receipt(receipt, member, sequence, pin)


def _withholding_receipt(receipt, member, sequence, pin):
    return {"batch_id": receipt.id, "generation": receipt.generation, "member": member,
            "sequence": sequence, "withheld_completion": pin}


def _closed_writer_source(db, receipt, manifest, starts, member):
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.turn_cancellation import cancellation_requested_in

    start = starts.get((member, receipt.generation), {})
    check = admitted_draft_check(manifest, member)
    if not check or (origin := start.get("origin")) is None:
        raise ValueError("Select a writer with a saved checked report.")
    turns = _recorded_worker_turns(db, receipt, manifest, starts, member, origin)
    turn = turns[-1]
    if any(not item.closed for item in turns) or not turn.closed_checked_draft_report:
        raise ValueError("The writer has no closed, checked report to withhold.")
    turn.worker.require_current(db, publishing_saved_reply=True)
    if turn.cancellation_enabled and cancellation_requested_in(db, receipt.workspace, turn.id):
        raise JournalConflict("The writer has a pending cancellation.")
    close = db.execute(
        "SELECT rowid, digest FROM events WHERE stream=? AND seq=? AND kind='turn.closed'", (turn.id, turn.tail),
    ).fetchone()
    if close is None or not (passed := passing_draft_in(db, receipt, member, origin, check, before_event=close["rowid"])):
        raise ValueError("The saved worker report has no matching earlier passing check.")
    if turn.worker.guarded:
        ledger = BudgetLedger(receipt.journal, receipt.workspace)
        for item in turns:
            for step in item.steps.values():
                item.check_spend(ledger, step["spend"], db=db)
    return {
        "start_sequence": start["sequence"], "source_sha256": close["digest"], "verification_run": passed[1]["run"],
        "worker_close": {"turn_id": turn.id, "sequence": turn.tail},
    }, _recorded_worker_result(db, turns).to_dict()
