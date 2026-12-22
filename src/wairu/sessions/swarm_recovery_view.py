"""Inspect selective recovery from the same saved roster used for retry admission."""

from __future__ import annotations

import shlex
import sqlite3
from pathlib import Path
from uuid import UUID

from wairu.sessions.context_retry_evidence import format_context_retry_stop
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_findings import member_finding_policy
from wairu.sessions.swarm_receipts import (
    operator_settlement_command,
    operator_settlement_offer,
    read_swarm,
    saved_worker_reply,
    unresolved_parent_members,
)
from wairu.sessions.swarm_retry import (
    SAVED_ACCOUNTING_REPLY,
    SAVED_ARGUMENT_REPAIR,
    SAVED_CAPACITY_REQUEST,
    SAVED_CONTEXT_PREFLIGHT,
    SAVED_CONTEXT_STOP,
    SAVED_DARWIN_PHASE,
    SAVED_DARWIN_TURN,
    SAVED_DRAFT_CHECK,
    SAVED_DRAFT_FEEDBACK,
    SAVED_DRAFT_REPAIR,
    SAVED_FINDING_CHECK,
    SAVED_FOCUSED_EDIT_REMINDER,
    SAVED_OPENAI_RESPONSE,
    SAVED_PROVIDER_RETRY,
    SAVED_READ_CHECK,
    SAVED_READ_FEEDBACK,
    SAVED_SYNTHESIS,
    SAVED_TOOL_REQUEST,
    SAVED_WORKER_COMPACTION,
    SAVED_WORKER_OPENING,
    SAVED_WORKER_TURN,
    SAVED_WORKTREE_FEEDBACK,
    WORKER_ACCOUNTING_PENDING,
    WORKER_DRAFT_VERIFIER_UNAVAILABLE,
    WORKER_FEEDBACK_PENDING,
    WORKER_OPENING_OVER_BUDGET,
    WORKER_REPLY_PENDING,
    WORKER_RETRY_SOURCE_CHANGED,
    batch_retries,
    can_refresh_writer_restart,
    can_restart_changed_writer,
    can_restart_rejected_reader,
    foreground_retry_mode,
    fresh_reader_reason,
    needs_replay_authority,
    retry_candidate,
    settled_missing_edit,
    settled_tool_rejection,
    swarm_recovery_command,
)
from wairu.sessions.swarm_submissions import operator_manifest
from wairu.sessions.swarm_worktrees import (
    member_worktrees,
    require_settled_writer_effects,
    writer_origin_has_turn,
)
from wairu.sessions.worktrees import UNCHECKED_REPAIR, Worktrees

_BLOCKERS = {
    "dispatch_paused": "Release the dispatch hold before recovery.",
    "coordinator_active": "The original coordinator still owns this batch.",
    "retry_queued": "A retry request is already waiting for the original owner.",
    "parent_settled": "The recorded parent turn already has this batch's result.",
    "parent_inactive": "This batch's original coding turn is no longer pending in its conversation.",
    "delegated": "Recover this batch through its original delegating worker.",
    "workflow": "Resume the original workflow to recover this review.",
    "goal": "Resume the original goal runner to recover these workers.",
    "tower": "Open the Tower roster to recover these writers.",
    "owner_unavailable": "This batch has no local recovery entry point.",
}
_FILE_OBSERVATIONS = {
    "before": "matches the original image",
    "installed": "verified installed image",
    "unconfirmed": "publication unconfirmed",
    "unavailable": "checkout or evidence unavailable",
}


def _worker_action(roster, member, *, findings_required=False):
    from wairu.sessions.swarm_required_paths import missing_partial_paths, partial_writer_waits_for_owner

    row = {"ordinal": member["ordinal"], "generation": member.get("generation", 1), "state": member["state"]}
    if failure := member.get("provider_failure"):
        row["provider_failure"] = failure
    if member.get("retained_completion"):
        return {**row, "action": None, "retry_unknown": False,
                "reason": "The finished worker's exact result is saved. It can be published offline."}
    result = member.get("result") or {}
    if result.get("state") == "withheld":
        return {**row, "action": None, "retry_unknown": False,
                "reason": "The owner withheld the saved writer report and kept the current checkout."}
    tools = result.get("tools_used")
    if row["state"] in {"failed", "cancelled", "stop_unconfirmed"} and tools and isinstance(tools, list):
        row["tools_used"] = [name for name in tools if isinstance(name, str) and name]
    if result.get("recovery_state") == WORKER_DRAFT_VERIFIER_UNAVAILABLE:
        return {**row, "action": None, "retry_unknown": False,
                "reason": "The pinned verifier could not run. Restore its launcher or select a working verifier profile."}
    seal = result.get("failed_draft")
    incomplete = result.get("incomplete_draft")
    missing = settled_missing_edit(member)
    missing_paths = missing_partial_paths(result)
    needs_owner = partial_writer_waits_for_owner(result)
    owner_question = {}
    if needs_owner:
        from wairu.sessions.signals import worker_escalation
        from wairu.sessions.swarm_view import clip_swarm_text

        owner_question = {"owner_input_required": True,
                          "owner_question": clip_swarm_text(worker_escalation(result["summary"]) or "", 512)}
    rejected = settled_tool_rejection(member)
    if rejected:
        batch = shlex.quote(roster["batch_id"])
        row["inspect_rejection"] = f"wairu swarm timeline {batch} --member {row['ordinal']} --tree"
    follow_rejected = rejected and not (member.get("required_reads") or findings_required)
    if roster.get("submission") == "operator" and (missing or missing_paths or seal or incomplete or follow_rejected):
        from wairu.sessions.swarm_follow_up import can_follow_review

        if member.get("agent_id") and can_follow_review(member, allow_failed_draft=True):
            if needs_owner:
                reason = "Answer the worker's escalation in the follow-up instruction. Its verified edits are saved."
            elif missing_paths:
                reason = "Finish the missing required file edits on the saved writer and preserve its verified changes."
            elif missing:
                reason = "The worker settled without the required edit. Give its saved conversation a new instruction."
            elif seal:
                reason = "The draft check failed. Follow the saved writer and recheck its next edit."
            elif incomplete:
                reason = "The check passed on an incomplete draft. Follow the saved writer to finish the assignment."
            else:
                reason = "The worker stopped after a rejected tool proposal. Follow its saved conversation with a new instruction."
            return {**row, "action": "follow", "worker_id": member["agent_id"],
                    "require_edit": bool(missing or missing_paths or seal or incomplete or member.get("required_edit")),
                    **({"required_edit_paths": missing_paths, "finish_partial": True} if missing_paths else {}),
                    **owner_question,
                    **({"verification_run": seal["failure"]["run"]} if seal else {}),
                    "reason": reason}
    if (missing_paths and not roster.get("submission")
            and not member.get("continued_as") and not member.get("stop_requested_at")
            and (result.get("worktree_checkpoint") or (needs_owner and incomplete))
            and result.get("transcript") and member.get("agent_id")):
        engine_grant = " Include --worker-engine darwin when granting the worktree again." if member.get("engine") == "darwin" else ""
        guidance = ("Reply to the worker's escalation in a new user turn and ask the assistant to continue" if needs_owner
                    else "In the original conversation, ask the assistant to continue")
        return {**row, "action": None, "worker_id": member["agent_id"], "required_edit_paths": missing_paths,
                **owner_question,
                "reason": (f"{guidance} worker {member['agent_id']} "
                           "with the remaining edits. Keep its original worktree and required file grant." + engine_grant)}
    if result.get("recovery_state") == WORKER_OPENING_OVER_BUDGET:
        return {**row, "action": None,
                "reason": "The saved opening exceeds the pinned model window. A fresh assignment can use a larger window."}
    stop = member.get("context_stop")
    if stop and member["state"] == "started" and member.get("dispatch_state") == SAVED_CONTEXT_STOP:
        return {**row, "action": "resume", "retry_unknown": False, "context_stop": stop, "reason": (
            f"{format_context_retry_stop(stop)}. Resume to record the terminal outcome from the saved stop."
        )}
    if ((stop and member["state"] == "failed")
            or (member.get("engine") == "darwin" and result.get("recovery_state") == "context_recovery_stopped")):
        batch = shlex.quote(roster["batch_id"])
        policy = member.get("engine_policy") or {}
        if stop:
            reason = f"{format_context_retry_stop(stop)}. A fresh assignment can use smaller input or a larger model window."
        elif policy.get("max_phase_input_tokens") and policy.get("retry_history_iterations"):
            reason = "Review the pinned input cap and retry excerpts before starting a fresh assignment."
        elif policy.get("max_phase_input_tokens"):
            reason = "Review the pinned input cap before starting a fresh assignment."
        else:
            reason = "A fresh assignment can use shorter retry excerpts or a model with a larger window."
        return {
            **row, "action": None,
            "reason": reason if stop else "The saved phase reached its context limit. " + reason,
            "inspect_context": f"wairu swarm timeline {batch} --member {row['ordinal']} --tree",
            **({"context_stop": stop} if stop else {}),
            **({
                "worktree_writes": result["worktree_writes"],
                "export_patch": (
                    f"wairu swarm diff {batch} {row['ordinal']} "
                    f"--generation {row['generation']} --patch"
                ),
            } if result.get("worktree_writes") else {}),
        }
    if can_restart_rejected_reader(roster, member):
        return {**row, "action": "restart", "retry_unknown": needs_replay_authority(member),
                "reason": "The worker stopped after a rejected tool proposal. Restart it under its original review grant."}
    if not retry_candidate(member):
        if member.get("continued_as"):
            reason = "The reviewer continued in another batch."
        elif member.get("stop_requested_at") is not None or member["state"] in {"cancelled", "stop_unconfirmed"}:
            reason = "The owner stopped this worker."
        elif rejected:
            reason = "The worker stopped after a rejected tool proposal. Inspect the saved failure before assigning new work."
        else:
            reason = "A result is already saved for this worker."
        return {**row, "action": None, "reason": reason}
    pending = member.get("pending_guarded_reply")
    buffered_attempt = member.get("pending_buffered_reply")
    pending_buffered = False
    from wairu.sessions.provider_replay import replay_change_labels

    changes = result.get("replay_changes") if result.get("recovery_state") == "provider_retry_changed" else None
    labels = replay_change_labels(changes)
    restart_reason = fresh_reader_reason(roster, member)
    if source := member.get("source_refusal"):
        from wairu.sessions.live_native_sources import format_worktree_source_refusal

        action = "resume"
        row["source_refusal"] = source
        reason = format_worktree_source_refusal(source)
    elif result.get("recovery_state") == WORKER_RETRY_SOURCE_CHANGED:
        action = "resume"
        reason = (result.get("error") or "A verified source changed before resend.").removeprefix(
            f"{WORKER_RETRY_SOURCE_CHANGED}: "
        )
    elif labels:
        action = "restart" if restart_reason else "resume"
        reason = f"The authorized resend differs in {labels}. Restore the original values to retry."
        if restart_reason:
            reason += " You can also restart this read-only worker with its saved assignment."
    elif restart_reason:
        action = "restart"
        reason = restart_reason
    elif member.get("dispatch_state") == SAVED_ACCOUNTING_REPLY or result.get("recovery_state") == WORKER_ACCOUNTING_PENDING:
        action = "resume"
        row["saved_accounting_reply"] = True
        reason = "The model reply is saved. Resume to verify the original charge and recover it."
    elif member.get("dispatch_state") == SAVED_OPENAI_RESPONSE:
        action = "resume"
        reason = "OpenAI accepted this worker's request. Resume to look up its original reply."
    elif member.get("dispatch_state") == SAVED_CAPACITY_REQUEST:
        action = "resume"
        if member.get("draft_dispatch_refused"):
            reason = "The checked draft could not be confirmed before dispatch. Restore it before resuming the unsent request."
        elif member.get("source_dispatch_refused"):
            reason = "The worktree source check stopped the request before dispatch. Restore the sampled source to resume."
        elif result.get("timed_out") is True:
            reason = "The worker's deadline expired before provider dispatch. Resume can queue the same input."
        else:
            reason = "The saved request was never sent. Resume can queue the same input."
    elif member.get("dispatch_state") == SAVED_CONTEXT_PREFLIGHT:
        action = "resume"
        preflight = row["context_preflight"] = member["context_preflight"]
        reason = (f"The model request was refused before send. It needed {preflight['required_input_tokens']:,} "
                  f"input tokens with {preflight['available_input_tokens']:,} available.")
    elif member.get("dispatch_state") == SAVED_PROVIDER_RETRY:
        action = "resume"
        reason = "The retry is authorized. Resume to continue from the saved request."
        if scope := member.get("transport_no_send"):
            row["transport_no_send"] = scope
            reason = "The provider request never left the client. Resume can retry the same saved input."
        if preflight := member.get("pool_input_preflight"):
            row["pool_input_preflight"] = preflight
            if "preparation_source" in preflight:
                reason = (f"Required input needed {preflight['input_tokens']:,} tokens with "
                          f"{preflight['input_limit']:,} available during preparation. Resume to check the remaining members.")
            else:
                reason = (f"The saved pool member refused {preflight['input_tokens']:,} estimated input tokens "
                          f"at a limit of {preflight['input_limit']:,} before transport. Resume to check the remaining members.")
    elif pending:
        action = "resume"
        reason = "Check the guarded attempt for a saved reply before authorizing another send."
    elif buffered_attempt or result.get("recovery_state") == "provider_outcome_unknown":
        action = "resume"
        pending_buffered = bool(roster.get("worker_checkpoint"))
        reason = "Check for a saved model reply before authorizing another send."
    elif (member.get("result") or {}).get("recovery_state") == WORKER_FEEDBACK_PENDING:
        action = "resume"
        reason = "The worker saved its reads before the journal became busy. Resume to deliver that feedback."
    elif (member.get("result") or {}).get("recovery_state") == WORKER_REPLY_PENDING:
        action = "resume"
        reason = "The provider reply is retained. Resume to record it and confirm its read evidence."
    elif (
        roster.get("submission") == "operator" and member.get("required_reads") and not member.get("worktree")
        and (member.get("result") or {}).get("error") == "required_read_evidence_missing"
    ):
        action = "resume"
        reason = "Resume from the saved reply with a turn to collect the missing required reads."
    elif (roster.get("submission") == "operator" and not member.get("worktree")
          and result.get("error") == "required_findings_failed"):
        action = "resume"
        reason = "Resume the original reviewer with one turn to correct the failed findings from its saved evidence."
    elif member.get("dispatch_state") == SAVED_DRAFT_CHECK:
        action = "resume"
        if member.get("draft_snapshot_refused"):
            reason = "The draft includes changes outside the approved repair. Restore the approved files and resume verification."
        else:
            reason = "The model reply is settled. Resume the isolated draft check and deliver its feedback."
    elif member.get("dispatch_state") == SAVED_DRAFT_FEEDBACK:
        action = "resume"
        reason = "The draft check settled before the worker sent its feedback to the provider."
    elif member.get("dispatch_state") == SAVED_READ_FEEDBACK:
        action = "resume"
        reason = "The read feedback is saved. The next model request remains unsent."
    elif member.get("dispatch_state") == SAVED_WORKTREE_FEEDBACK:
        action = "resume"
        if member.get("draft_edit_refused"):
            reason = "The checked draft changed before the approved edit. Restore the draft before resuming that approval."
        else:
            reason = "The next model request remains unsent. Resume to verify saved worktree effects and finish any pending local calls."
    elif member.get("dispatch_state") == SAVED_DRAFT_REPAIR:
        action = "resume"
        reason = "The failed check is saved. Continue with the next admitted repair iteration."
    elif member.get("dispatch_state") == SAVED_WORKER_COMPACTION:
        action = "resume"
        reason = "The worker saved its compacted context before opening the next model request."
    elif member.get("dispatch_state") == SAVED_WORKER_OPENING:
        action = "resume"
        reason = "The worker saved this turn before starting its model request."
    elif member.get("dispatch_state") == SAVED_DARWIN_PHASE:
        action = "resume"
        reason = "The Darwin phase is settled with no pending tool calls. Resume from the saved reply."
    elif member.get("result_settlement_pending") and member.get("dispatch_state") in {SAVED_DARWIN_TURN, SAVED_WORKER_TURN}:
        action = "resume"
        reason = "The worker finished and its delivery is pending. Resume from its saved result."
    elif member.get("dispatch_state") == SAVED_DARWIN_TURN:
        action = "resume"
        reason = "The Darwin turn is settled. Resume the worker from its saved result."
    elif member.get("dispatch_state") == SAVED_WORKER_TURN:
        action = "resume"
        reason = "Worker turn is settled. Resume from its saved result."
    elif member.get("dispatch_state") == SAVED_SYNTHESIS:
        action = "resume"
        if member.get("saved_verified_draft_cutoff"):
            reason = "The model reply was cut off after the draft passed. Resume to verify and deliver the saved draft."
        else:
            reason = ("The named draft check passed. Resume for the pending tools-disabled summary."
                      if member.get("worktree") else "The final reply is saved. Recover its pending tools-disabled summary retry.")
    elif member.get("dispatch_state") == SAVED_ARGUMENT_REPAIR:
        action = "resume"
        reason = "The previous proposal was rejected without effects. Resume for its saved argument correction."
    elif member.get("dispatch_state") == SAVED_FOCUSED_EDIT_REMINDER:
        action = "resume"
        reason = "The reply contained no edit. Resume with the original writer's remaining tool rounds."
    elif member.get("result_settlement_pending"):
        action = "resume"
        reason = "The coordinator could not record this worker's final result. Recover from its saved receipts."
    elif member.get("worktree"):
        action = "resume"
        reason = "Recover the worktree worker with its original effect receipts."
    elif member.get("dispatch_state") == SAVED_TOOL_REQUEST:
        action = "resume"
        reason = "A saved tool request can recover from its checkpoint."
    elif member.get("dispatch_state") == SAVED_READ_CHECK:
        action = "resume"
        reason = "The last reply left required reads pending. Recover the worker from that reply."
    elif member.get("dispatch_state") == SAVED_FINDING_CHECK:
        action = "resume"
        reason = "The last reply left required findings pending. Recover the worker from that reply."
    elif member.get("dispatch_state") == "before_first_request":
        action = "resume"
        reason = "The worker can continue before its first recorded request."
    elif member["state"] == "queued":
        action = "resume"
        reason = "The worker is queued. Recover its saved admission."
    else:
        action = "resume"
        reason = "The original worker attempt can be recovered."
    return {**row, "action": action, "reason": reason, "retry_unknown": needs_replay_authority(member),
            **({"replay_changes": changes} if labels else {}),
            **({"pending_guarded_reply": pending} if pending else {}),
            **({"pending_buffered_reply": True} if pending_buffered else {}),
            **({"buffered_attempt": buffered_attempt} if buffered_attempt else {})}


def _can_check_saved_reply(worker):
    return bool(worker.get("pending_guarded_reply") or worker.get("pending_buffered_reply"))


def _reply_recovery(worker):
    if worker.get("saved_accounting_reply"):
        return "saved"
    if _can_check_saved_reply(worker):
        return "unconfirmed"
    return None


def _parked_writer_instructions(member):
    from wairu.sessions.swarm_follow_up import can_follow_review

    pending = [message for message in member.get("messages", ()) if message["state"] not in ("delivered", "withdrawn")]
    if (not pending or not (member.get("result") or {}).get("failed_draft")
            or not member.get("agent_id")
            or not can_follow_review({**member, "messages": ()}, allow_failed_draft=True)):
        return []
    if any(message["state"] != "parked" or message.get("attempts")
           or message.get("source") or message.get("wake_id") for message in pending):
        return []
    return [message["sequence"] for message in pending]


def _checked_draft_recovery(journal, workspace, batch, member, worker, *, repair=False):
    from wairu.sessions.swarm_draft_recovery import recover_checked_draft

    try:
        draft = recover_checked_draft(
            journal, Path(workspace), batch, member["ordinal"], require_recoverable=True, repair=repair,
        )
    except (ValueError, OSError, sqlite3.Error):
        return None
    if draft["member_result"] != "failed" or draft["stream_origin"] != member.get("stream_origin"):
        return None
    check = draft["check"]
    pipeline = check.get("test_pipeline_runner")
    command = f"wairu swarm recover-draft {shlex.quote(batch)} {member['ordinal']} --run {shlex.quote(check['run'])}"
    if repair:
        command += " --repair"
    worker["checked_draft"] = {
        "run": check["run"], "state": check["state"], "generation": draft["generation"],
        "edit_receipt": draft["edit_receipt"], "inspect": command if repair else command + " --output",
        **({"test_pipeline_runner": pipeline} if pipeline else {}),
    }
    if worker["action"] is None:
        worker["action"] = "recover_draft"
        reason = ("The saved phase reached its context limit." if worker.get("inspect_context") else worker["reason"])
        worker["reason"] = reason + (" Recover the draft with a profile that preserves the test runner's exit."
                                     if pipeline else " Recover the checked draft without rerunning the writer.")
    destination = " --worktree <path>"
    if pipeline:
        destination += " --verifier-profile <profile>"
    return {"action": "recover_draft", "members": [member["ordinal"]], "retry_unknown": False,
            **({"repair": True} if repair else {}),
            "command": command + destination}


def _writer_restart_checkout(journal, workspace, batch, owner, opening, member, *, replacing):
    ordinal = member["ordinal"]
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if replacing:
                if writer_origin_has_turn(db, workspace, owner, batch, ordinal, member["stream_origin"]):
                    return None
            else:
                receipt = JournalWriter(journal, workspace, owner, "swarm", batch)
                require_settled_writer_effects(db, receipt, ordinal, member["stream_origin"])
        binding = member_worktrees(opening)[ordinal - 1]
        current = Worktrees(journal, Path(workspace)).worker_checkpoint(binding)
    except (ValueError, OSError):
        return None
    return current if not replacing or current != member["restart_checkpoint"] else None


def read_swarm_recovery(journal, workspace: str, batch: str, members=(), *, conversation: str | None = None) -> dict:
    try:
        batch = UUID(batch).hex
    except ValueError:
        raise ValueError("Use a complete swarm batch ID.") from None
    roster = read_swarm(journal, workspace, batch, inspect_interrupted=True, include_provider_failures=True)
    generation, cursor, owner = roster["generation"], roster["through_seq"], roster["session_id"]
    selected = set(members)
    if len(selected) != len(members) or selected - {worker["ordinal"] for worker in roster["members"]}:
        raise ValueError("Select each existing worker ordinal at most once.")
    positions = [worker for worker in roster["members"] if not selected or worker["ordinal"] in selected]
    submission = roster.get("submission")
    opening = (operator_manifest(journal, workspace, batch) if submission == "operator" and any(
        settled_tool_rejection(worker) or can_restart_changed_writer(roster, worker) for worker in positions
    ) else None)
    workers = [
        _worker_action(roster, worker, findings_required=member_finding_policy(opening or {}, worker["ordinal"]) is not None)
        for worker in positions
    ]
    resume_after_parent_result = roster.get("owner_resume_after_parent_result") is True and any(
        worker["action"] in {"resume", "restart"} for worker in workers
    )
    blockers = []
    if "dispatch_paused_at" in roster:
        blockers.append("dispatch_paused")
    if JournalWriter(journal, workspace, owner, "swarm", batch).claimed():
        blockers.append("coordinator_active")
    if any(row["state"] == "queued" and row["generation"] == generation
           for row in batch_retries(journal, workspace, batch)):
        blockers.append("retry_queued")
    if roster.get("coding_result_sealed") and not resume_after_parent_result:
        blockers.append("parent_settled")
    blockers.extend(label for key, label in (
        ("delegated_by", "delegated"), ("workflow", "workflow"), ("goal", "goal"),
    ) if roster.get(key))
    if submission == "tower":
        blockers.append("tower")
    parent_turn = None
    headless_parent = False
    darwin = None
    operator_conversation = None
    if submission == "operator":
        operation = "wairu swarm resume"
        if conversation:
            from wairu.sessions.operator_swarm_jobs import owned_operator_manifest
            from wairu.sessions.process_jobs import ProcessJobs

            if owned_operator_manifest(ProcessJobs(journal, workspace, conversation), batch, opening=opening):
                operator_conversation = conversation
                operation = "/swarm retry"
    else:
        local = foreground_retry_mode(journal, workspace, batch, owner)
        operation = f"/swarm {local}" if local else None
        if local == "recover":
            from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive
            from wairu.sessions.darwin_recording import DARWIN_RECORDING, find_darwin_recording
            from wairu.sessions.swarm_parent import coding_swarm_effects

            opening, *_ = journal.events(workspace, "swarm", batch, limit=1)
            parent_effect = opening["body"]["parent_effect"]
            parent_turn = parent_effect["turn"]
            if "darwin_invocation" in parent_effect:
                darwin = find_darwin_recording(parent_turn, include_interactive=True, journal=journal, workspace=workspace)
            if darwin is not None:
                headless_parent = darwin.writer.category == DARWIN_RECORDING
                if headless_parent:
                    operation = f"wairu-next --resume-turn {parent_turn} --swarm-retry"
                if "parent_settled" not in blockers:
                    darwin.load()
                    effect = darwin.extra.get("darwin_effect") or {}
                    if (not darwin.pending or effect.get("state") not in {"started", "unknown"}
                            or effect.get("swarm") != parent_effect):
                        blockers.append("parent_inactive")
            elif "darwin_invocation" in parent_effect:
                blockers.append("parent_inactive")
            else:
                parents = journal.events(workspace, "coding", parent_turn, limit=1)
                parent = parents[0]["body"] if parents else {}
                headless_parent = not parent.get("parent_session") and bool(parent.get("swarm_scope"))
                if headless_parent:
                    operation = f"wairu-next --resume-turn {parent_turn} --swarm-retry"
                    if not roster.get("coding_result_sealed"):
                        receipts = CodingReceipts(journal, workspace, parent_turn)
                        receipts.load()
                        if receipts.closed or not any(
                            effect["batch"] == batch for effect in coding_swarm_effects(receipts, pending=True)
                        ):
                            blockers.append("parent_inactive")
                elif not roster.get("coding_result_sealed") and pending_interactive(journal, workspace, owner) != parent_turn:
                    blockers.append("parent_inactive")
    if resume_after_parent_result:
        operation = "/swarm resume"
    settlement_conversation = operator_conversation
    if parent_turn and not headless_parent and conversation:
        from wairu.sessions.conversation_index import conversation_parent

        with journal.transaction() as db:
            if conversation_parent(db, workspace, parent_turn, include_darwin=darwin is not None) == conversation:
                settlement_conversation = conversation
    if operation is None and not any(code in blockers for code in {"tower", "delegated", "workflow", "goal"}):
        blockers.append("owner_unavailable")
    choices, alternate_drafts, withdrawals = [], [], []
    if "coordinator_active" not in blockers:
        stopped = {worker["ordinal"]: worker["generation"] for worker in workers
                   if worker["state"] == "stop_unconfirmed" and roster["members"][worker["ordinal"] - 1].get("worktree")}
        if stopped:
            from wairu.sessions.swarm_file_effects import stopped_file_effects

            observations = stopped_file_effects(journal, workspace, batch, cursor, stopped)
            for worker in workers:
                if observed := observations.get(worker["ordinal"]):
                    worker["file_observations"] = observed
        for worker in workers:
            member = roster["members"][worker["ordinal"] - 1]
            context_stop = bool(worker.get("inspect_context"))
            failed_writer = (
                (submission == "operator" or (member.get("result") or {}).get("recovery_state") == WORKER_DRAFT_VERIFIER_UNAVAILABLE)
                and member["state"] == "failed" and member.get("worktree")
                and worker["action"] in (None, "resume") and not member.get("continued_as")
                and "stop_requested_at" not in member
            )
            snapshot_refused = bool(member.get("draft_snapshot_refused") and member["state"] == "failed")
            if (member.get("draft_check") and (context_stop or failed_writer or snapshot_refused)
                    and (choice := _checked_draft_recovery(journal, workspace, batch, member, worker,
                                                         repair=snapshot_refused))):
                (choices if worker["action"] == "recover_draft" else alternate_drafts).append(choice)
            if failed_writer and submission == "operator" and not blockers and (sequences := _parked_writer_instructions(member)):
                if opening is None:
                    opening = operator_manifest(journal, workspace, batch)
                marker = (opening or {}).get("operator_submission")
                if marker and marker["version"] != 2:
                    worker["parked_instructions"] = sequences
                    for sequence in sequences:
                        command = (f"wairu swarm withdraw {batch} {sequence} --member {worker['ordinal']} "
                                   f"--generation {generation} --parent {shlex.quote(owner)}")
                        withdrawals.append({"action": "withdraw", "members": [worker["ordinal"]],
                                            "sequence": sequence, "retry_unknown": False, "command": command})
    if operation and not blockers:
        refreshable = set()
        writer_checkouts = {}
        if opening and not opening.get("continuations") and not opening.get("parent_effect"):
            for worker in workers:
                member = roster["members"][worker["ordinal"] - 1]
                if not can_restart_changed_writer(roster, member):
                    continue
                replacing = can_refresh_writer_restart(member)
                checkout = _writer_restart_checkout(journal, workspace, batch, owner, opening, member, replacing=replacing)
                if checkout is None:
                    continue
                writer_checkouts[worker["ordinal"]] = checkout
                if replacing:
                    refreshable.add(worker["ordinal"])
                    worker["reason"] = "The checkout changed after restart admission. No worker turn has opened in that origin."

        offline = operator_settlement_offer(roster)
        checked_members = {member["ordinal"] for member in positions
                           if (submission == "operator" or parent_turn) and roster["state"] == "open"
                           and member["state"] == "started" and member.get("generation", 1) == generation
                           and "stop_requested_at" not in member and member.get("saved_checked_draft")}
        retained_members = {member["ordinal"] for member in positions if member.get("retained_completion")}
        offered = set((offline or {}).get("recover_members", ())) | checked_members
        if selected:
            offered &= retained_members | checked_members
        ready_to_seal = parent_turn and not selected and not unresolved_parent_members(roster)
        if submission == "operator" and (offered or (not selected and offline)):
            recover_members = sorted(offered)
            for worker in workers:
                if worker["ordinal"] in recover_members:
                    member = roster["members"][worker["ordinal"] - 1]
                    if member.get("retained_completion"):
                        reason = "The finished worker's exact result is saved. Publish it offline."
                    elif worker["ordinal"] in checked_members:
                        reason = "The worker finished and its delivery is pending. Publish the saved draft offline."
                    else:
                        reason = f"{format_context_retry_stop(worker['context_stop'])}. Settle offline from the saved stop."
                    worker.update(action="settle", reason=reason)
            choices.insert(0, {
                "action": "settle", "members": recover_members, "retry_unknown": False,
                "command": operator_settlement_command(
                    batch, generation, cursor, repl=settlement_conversation is not None,
                    selection=recover_members if selected else (),
                ),
            })
        elif not resume_after_parent_result and (
            ready_to_seal or ((submission == "operator" or parent_turn) and roster["state"] == "open")
        ):
            saved_replies = [
                member["ordinal"] for member in positions if saved_worker_reply(member, generation)
            ]
            saved = {member["ordinal"] for member in positions if parent_turn and member.get("retained_completion")}
            if parent_turn:
                saved |= checked_members
                for worker in workers:
                    if worker["ordinal"] in checked_members:
                        worker.update(action="settle", retry_unknown=False,
                                      reason="The checked draft is saved. Publish it offline before resuming the parent.")
            if saved_replies or saved or ready_to_seal:
                recover_members = sorted(set(saved_replies) | saved)
                choices.insert(0, {
                    "action": "check_saved_reply" if saved_replies else "settle_parent",
                    "members": recover_members, "retry_unknown": False,
                    "command": operator_settlement_command(
                        batch, generation, cursor, repl=settlement_conversation is not None,
                        selection=recover_members if selected else (),
                    ),
                })
            if parent_turn and len(positions) == 1:
                [member] = positions
                if member.get("draft_check") and (member.get("retained_completion") or member["ordinal"] in checked_members):
                    command = "/swarm withhold" if settlement_conversation else "wairu swarm withhold"
                    ordinal = member["ordinal"]
                    choices.append({
                        "action": "withhold", "members": [ordinal], "retry_unknown": False,
                        "command": f"{command} {batch} --generation {generation} --at {cursor} --member {ordinal}",
                    })

        def command_for(ordinals, fresh, unknown, *, retry_unknown_members=(), checkout_sha256=None):
            if headless_parent and not resume_after_parent_result:
                selection = swarm_recovery_command("", batch, generation, cursor, ordinals, fresh, unknown,
                                                   retry_unknown_members=retry_unknown_members).strip()
                return f"{operation} {shlex.quote(selection)}"
            return swarm_recovery_command(operation, batch, generation, cursor, ordinals, fresh, unknown,
                                          retry_unknown_members=retry_unknown_members, checkout_sha256=checkout_sha256)

        for action, unknown in (("resume", False), ("resume", True), ("restart", False), ("restart", True)):
            matches = [worker for worker in workers if worker["ordinal"] not in refreshable and worker["action"] == action and (
                worker["retry_unknown"] == unknown or (action == "resume" and (
                    worker.get("buffered_attempt") or _can_check_saved_reply(worker)
                ))
            )]
            groups = [[worker["ordinal"] for worker in matches]]
            if action == "resume" and not unknown:
                groups = [[worker["ordinal"] for worker in matches if _reply_recovery(worker) == reply]
                          for reply in ("saved", None, "unconfirmed")]
            for ordinals in filter(None, groups):
                fresh = ordinals if action == "restart" else []
                choices.append({"action": action, "members": ordinals, "retry_unknown": unknown,
                                "command": command_for(ordinals, fresh, unknown)})
        scoped_retry = bool((parent_turn and not resume_after_parent_result)
                            or (operation in {"wairu swarm resume", "/swarm retry"} and submission == "operator"))
        if scoped_retry:
            ready = [w["ordinal"] for w in workers if w["ordinal"] not in refreshable
                     and w["action"] == "resume" and not w["retry_unknown"]]
            uncertain = [w["ordinal"] for w in workers if w["ordinal"] not in refreshable
                         and w["action"] == "resume" and w["retry_unknown"]]
            if ready and uncertain:
                ordinals = sorted(ready + uncertain)
                choices.append({
                    "action": "resume", "members": ordinals, "retry_unknown": True,
                    "retry_unknown_members": uncertain,
                    "command": command_for(ordinals, [], False, retry_unknown_members=uncertain),
                })
        for worker in workers:
            member = roster["members"][worker["ordinal"] - 1]
            if checkout := writer_checkouts.get(worker["ordinal"]):
                members = [worker["ordinal"]]
                digest = checkout["content_sha256"]
                replacing = worker["ordinal"] in refreshable
                carried = sum(message["state"] == "delivered" for message in member.get("messages", ()))
                queued = sum(message["state"] in {"parked", "queued"} for message in member.get("messages", ()))
                stop = member.get("unsent_source_stop") if member["state"] == "started" and not replacing else None
                choices.append({"action": "refresh_restart_checkout" if replacing else "restart_from_current",
                                "members": members, "retry_unknown": False, "checkout": checkout,
                                **({"superseded_origin": member["stream_origin"]} if replacing else {}),
                                **({"unsent_source_stop": stop} if stop else {}),
                                **({"carried_operator_instructions": carried} if carried else {}),
                                **({"queued_operator_instructions": queued} if queued else {}),
                                "command": command_for(members, members, False, checkout_sha256=digest)})
            if worker.get("replay_changes") and worker["action"] == "restart":
                members = [worker["ordinal"]]
                choices.append({"action": "resume", "after_restore": True, "members": members, "retry_unknown": True,
                                "command": command_for(members, [], True)})
            elif worker["action"] == "follow":
                command = f"wairu swarm follow {shlex.quote(worker['worker_id'])} <instruction>"
                if worker.get("finish_partial"):
                    command += " --finish-partial"
                elif worker["require_edit"]:
                    command += " --require-edit"
                if run := worker.get("verification_run"):
                    command += f" --verification {shlex.quote(run)} --recheck"
                choices.append({"action": "follow", "members": [worker["ordinal"]], "retry_unknown": False,
                                "command": command})
        actionable = [worker for worker in workers if worker["action"] in {"resume", "restart"}
                      and _reply_recovery(worker) is None]
        fresh = [worker["ordinal"] for worker in actionable if worker["action"] == "restart"]
        if 0 < len(fresh) < len(actionable):
            ordinals = [worker["ordinal"] for worker in actionable]
            unknown = any(worker["retry_unknown"] for worker in actionable)
            command = command_for(ordinals, fresh, unknown)
            choices.insert(0, {"action": "mixed", "members": ordinals, "restart_members": fresh,
                               "retry_unknown": unknown, "command": command})
        if (parent_turn and not selected and not resume_after_parent_result
                and roster.get("owner_recovery")):
            admitted = [worker["ordinal"] for worker in workers if worker["generation"] == generation
                        and worker["state"] in {"queued", "started"} and worker["action"]]
            if admitted:
                if darwin is None:
                    command = f"{'wairu-next' if headless_parent else 'wairu run'} --resume-turn {parent_turn}"
                elif headless_parent:
                    command = f"wairu-next --resume-turn {parent_turn} --swarm-retry {batch}"
                else:
                    command = f"/swarm recover {batch}"
                choices.insert(0, {"action": "resume_admission", "members": admitted,
                                   "command": command})
    if any(member.get("retained_completion") for member in roster["members"]):
        choices = [choice for choice in choices if choice["action"] not in {
            "resume", "restart", "restart_from_current", "refresh_restart_checkout", "mixed", "resume_admission",
        }]
    return {
        "schema": "wairu.swarm.recovery.v1", "batch_id": batch, "session_id": owner, "generation": generation,
        "through_seq": cursor, "blockers": blockers, "workers": workers,
        "choices": choices + alternate_drafts + withdrawals,
        **({"resume_after_parent_result": True} if resume_after_parent_result else {}),
        **({"parent_turn": parent_turn} if parent_turn else {}),
        **({"parent_surface": "headless"} if headless_parent else {}),
        **({"operator_conversation": operator_conversation} if operator_conversation else {}),
        **({"settlement_conversation": settlement_conversation} if settlement_conversation else {}),
        **({"workflow": roster["workflow"]} if "workflow" in roster else {}),
        **({"delegated_by": roster["delegated_by"]} if "delegated_by" in roster else {}),
        **({"goal": roster["goal"]} if "goal" in roster else {}),
    }


def format_swarm_recovery(report: dict) -> str:
    from wairu.sessions.provider_failure import format_provider_failure
    from wairu.sessions.swarm_view import clip_swarm_text

    lines = [f"Swarm recovery · {report['batch_id']} · generation {report['generation']} · journal #{report['through_seq']}"]
    lines.extend(_BLOCKERS[code] for code in report["blockers"])
    if report.get("resume_after_parent_result"):
        lines.append("The parent result is sealed. Retried member results appear in this Swarm's roster.")
    if (workflow := report.get("workflow")) and "parent_settled" not in report["blockers"]:
        lines.append(f"wairu workflow run {shlex.quote(workflow['run'])}")
    if (delegation := report.get("delegated_by")) and "parent_settled" not in report["blockers"]:
        lines.append(f"wairu swarm recovery {shlex.quote(delegation['root_batch'])} --text")
    if report.get("goal") and "parent_settled" not in report["blockers"]:
        session = shlex.quote(report["session_id"])
        lines.append(f"wairu goal status --session {session}")
        lines.append(f"Use the current revision with wairu goal run AT --session {session}.")
    for worker in report["workers"]:
        action = f" · {worker['action']}" if worker["action"] else ""
        pending = " · no confirmed model reply" if _can_check_saved_reply(worker) else ""
        unknown = " · another provider charge is possible" if worker.get("retry_unknown") else ""
        lines.append(f"Member {worker['ordinal']} · g{worker['generation']} · {worker['state']}{action}{pending}{unknown}")
        lines.append(f"  {worker['reason']}")
        if question := worker.get("owner_question"):
            lines.append(f"  Worker asks · {question}")
        if failure := worker.get("provider_failure"):
            route = f" · {failure['instance']}:{failure['model']}" if "instance" in failure and "model" in failure else ""
            lines.append(f"  Provider request{route} · g{failure['generation']} · model step {failure['step'] + 1}"
                         f" · receipt #{failure['attempt_sequence']} in turn {failure['turn_id']}")
            lines.append(f"  {format_provider_failure(failure['diagnosis'])}")
        if tools := worker.get("tools_used"):
            lines.append(f"  Tools executed · {clip_swarm_text(', '.join(tools), 512)}")
        for effect in worker.get("file_observations", ()):
            lines.append(f"  Current file observations · {effect['tool']} · effect #{effect['sequence']}")
            lines.extend(f"    {clip_swarm_text(image['path'], 512)} · {_FILE_OBSERVATIONS[image['state']]}"
                         for image in effect["files"])
        if stop := worker.get("context_stop"):
            limit = stop["retry_budget"]
            lines.append(f"  Model step {stop['step'] + 1} · receipt #{stop['sequence']}"
                         f" · retries {limit['used']} of {limit['limit']}")
        if sequences := worker.get("parked_instructions"):
            receipts = ", ".join(f"#{sequence}" for sequence in sequences)
            lines.append(f"  Parked instructions {receipts} block follow-up with the saved writer.")
        if command := worker.get("inspect_rejection"):
            lines.append(f"  {command}")
        if command := worker.get("inspect_context"):
            if writes := worker.get("worktree_writes"):
                lines.append(f"  Worktree edits recorded before the stop · {writes}")
            lines.append(f"  {command}")
        if draft := worker.get("checked_draft"):
            if draft["state"] == UNCHECKED_REPAIR:
                lines.append(f"  Approved repair awaiting verification · edit receipt #{draft['edit_receipt']}")
            else:
                lines.append(f"  Saved check {draft['state']} · edit receipt #{draft['edit_receipt']}")
            lines.append(f"  {draft['inspect']}")
            if draft["state"] == "timed_out":
                lines.append("  Recover the saved revision and run its verifier without resending to the model.")
                lines.append("  Add --verifier-profile FILE to pin a replacement profile in the new worktree.")
        elif patch := worker.get("export_patch"):
            lines.append(f"  Export confirmed edits · {patch}")
    pending_members = {worker["ordinal"] for worker in report["workers"] if _can_check_saved_reply(worker)}
    for choice in report["choices"]:
        if choice.get("after_restore"):
            lines.append("Restore the recorded settings before authorizing this resend. Another charge is possible.")
        elif choice["action"] in {"restart_from_current", "refresh_restart_checkout"}:
            if choice["action"] == "refresh_restart_checkout":
                lines.append(f"Replace the checkout for unused origin {choice['superseded_origin']} with the reviewed files.")
            else:
                lines.append("Start a fresh writer on the reviewed checkout. New provider requests may incur a charge.")
            if count := choice.get("carried_operator_instructions"):
                lines.append(f"Confirmed operator instructions carried into the new assignment · {count}")
            if count := choice.get("queued_operator_instructions"):
                lines.append(f"Operator instructions waiting in the inbox · {count}")
        elif choice["action"] == "resume_admission":
            lines.append("Continue the generation already admitted by the original coding turn.")
        elif choice["action"] == "settle":
            lines.append("Publish the saved results in this generation without starting a model client.")
        elif choice["action"] == "check_saved_reply":
            lines.append("Verify saved replies and publish completed results when their charges can be checked offline.")
        elif choice["action"] == "settle_parent":
            if choice["members"]:
                lines.append("Publish the finished workers to their original turn without starting a model client."
                             " Refresh recovery to continue unfinished work.")
            else:
                lines.append("Seal the saved report for the original turn without starting workers.")
        elif choice["action"] == "follow":
            lines.append("Replace <instruction> with a quoted instruction for the saved worker.")
        elif choice["action"] == "recover_draft":
            if choice.get("repair"):
                lines.append("Recover the approved edits at <path>, then run the returned verification command.")
            else:
                lines.append("Replace <path> with a new managed worktree path for the checked revision.")
        elif choice["action"] == "withdraw":
            lines.append("Withdraw this unsent instruction only if you intend to discard it. Refresh recovery to follow up.")
        elif choice["action"] == "withhold":
            lines.append("Keep the current checkout and omit this saved writer report from the parent turn.")
        elif allowed := choice.get("retry_unknown_members"):
            lines.append("Authorize a possible resend and charge for members " + ", ".join(map(str, allowed)) + ".")
        elif pending_members.intersection(choice["members"]):
            lines.append("Authorize another provider request and possible charge." if choice["retry_unknown"]
                         else "Resume to check for the saved reply without authorizing another send.")
        lines.append(choice["command"])
    if len(report["choices"]) > 1:
        lines.append("Refresh the recovery report after running one of these commands.")
    if report["choices"] and report.get("parent_surface") == "headless":
        lines.append("Use the original configuration and allowed tools when resuming.")
    if any(choice["command"].startswith("/") for choice in report["choices"]):
        conversation = report.get("settlement_conversation") or report.get("operator_conversation") or report["session_id"]
        lines.append(f"Run the slash command in conversation {conversation}.")
        if report.get("resume_after_parent_result"):
            lines.append("Enable the original Swarm grant with /swarm on in that conversation.")
        elif (turn := report.get("parent_turn")) and report["choices"][0]["action"] != "resume_admission":
            lines.append(f"Reopen the recorded parent with wairu run --resume-turn {turn}.")
    return clip_swarm_text("\n".join(lines), 32_768)


def parse_swarm_recovery_members(arguments: str) -> list[int]:
    fields = arguments.split()
    if len(fields) % 2 or any(flag != "--member" for flag in fields[::2]):
        raise ValueError("Use /recovery [--member N ...].")
    values = fields[1::2]
    if any(not value.isascii() or not value.isdecimal() or len(value) > 3 or int(value) < 1 for value in values):
        raise ValueError("Use a positive worker ordinal after --member.")
    return [int(value) for value in values]


def parse_swarm_recovery(arguments: str) -> tuple[str, list[int]]:
    fields = arguments.split()
    options = fields[1:]
    if not fields or len(options) % 2 or any(flag != "--member" for flag in options[::2]):
        raise ValueError("Use /swarm recovery BATCH [--member N ...].")
    values = options[1::2]
    if any(not value.isascii() or not value.isdecimal() or len(value) > 3 or int(value) < 1 for value in values):
        raise ValueError("Use a positive worker ordinal after --member.")
    return fields[0], [int(value) for value in values]
