"""Durable handoff of a selected retry to the original swarm parent."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from uuid import UUID

from wairu.plugins.line_reader import WORKFLOW_REVIEW_REVISION_CHANGED
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED
from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalConflict,
    JournalWriter,
    UninitializedJournal,
    contract_digest,
)
from wairu.sessions.swarm_required_paths import partial_writer_waits_for_owner, settled_partial_cutoff
from wairu.sessions.swarm_worktrees import MISSING_REQUIRED_EDIT
from wairu.sessions.tool_outcomes import TOOL_REJECTED

SAVED_TOOL_REQUEST = "saved_tool_request"
SAVED_READ_FEEDBACK = "saved_read_feedback"
SAVED_WORKTREE_FEEDBACK = "saved_worktree_feedback"
SAVED_CAPACITY_REQUEST = "saved_capacity_request"
SAVED_CONTEXT_PREFLIGHT = "saved_context_preflight"
SAVED_CONTEXT_STOP = "saved_context_stop"
SAVED_ACCOUNTING_REPLY = "saved_accounting_reply"
SAVED_OPENAI_RESPONSE = "saved_openai_response"
SAVED_PROVIDER_RETRY = "saved_provider_retry"
SAVED_SYNTHESIS = "saved_synthesis"
SAVED_ARGUMENT_REPAIR = "saved_argument_repair"
SAVED_FOCUSED_EDIT_REMINDER = "saved_focused_edit_reminder"
SAVED_READ_CHECK = "saved_read_check"
SAVED_FINDING_CHECK = "saved_finding_check"
SAVED_DRAFT_CHECK = "saved_draft_check"
SAVED_DRAFT_FEEDBACK = "saved_draft_feedback"
SAVED_DRAFT_REPAIR = "saved_draft_repair"
SAVED_DARWIN_PHASE = "saved_darwin_phase"
SAVED_DARWIN_TURN = "saved_darwin_turn"
SAVED_WORKER_COMPACTION = "saved_worker_compaction"
SAVED_WORKER_OPENING = "saved_worker_opening"
SAVED_WORKER_TURN = "saved_worker_turn"
WORKER_ACCOUNTING_PENDING = "budget_accounting_pending"
WORKER_FEEDBACK_PENDING = "worker_feedback_pending"
WORKER_REPLY_PENDING = "worker_reply_pending"
WORKER_BUDGET_WAIT = "worker_budget_wait"
WORKER_OPENING_OVER_BUDGET = "context_opening_over_budget"
WORKER_DRAFT_VERIFIER_UNAVAILABLE = "draft_verifier_unavailable"
WORKER_DRAFT_SNAPSHOT_CHANGED = "draft_snapshot_changed"
WORKER_RETRY_SOURCE_CHANGED = "worker_retry_source_changed"
WORKER_RESTART_CHECKOUT_CHANGED = "worker_restart_checkout_changed"
MIXED_CHECKPOINT_RESUME = 2
WORKTREE_CHECKPOINT_RESTART = 3
SCOPED_OWNER_RECOVERY = 2


def parse_retry_options(tokens: list[str], *, allow_cursor: bool = False, allow_restart_members: bool = False,
                        allow_unknown_members: bool = False, allow_checkout: bool = False) -> dict:
    options = {}
    members = []
    restart_members = []
    retry_unknown_members = []
    numbers = {"--generation": "generation"}
    if allow_cursor:
        numbers["--at"] = "reviewed_at"
    it = iter(tokens)
    for flag in it:
        if flag == "--retry-unknown" and "retry_unknown" not in options:
            options["retry_unknown"] = True
        elif flag == "--restart" and "restart" not in options:
            options["restart"] = True
        elif flag == "--checkout-sha256" and allow_checkout and "checkout_sha256" not in options:
            options["checkout_sha256"] = next(it, "")
        elif (flag == "--member" or (flag == "--restart-member" and allow_restart_members)
              or (flag == "--retry-unknown-member" and allow_unknown_members)
              or (flag in numbers and numbers[flag] not in options)):
            value = next(it, "")
            if not value.isascii() or not value.isdecimal() or len(value) > 19 or int(value) < 1:
                raise ValueError(f"{flag} requires a positive integer")
            if flag == "--member":
                members.append(int(value))
            elif flag == "--restart-member":
                restart_members.append(int(value))
            elif flag == "--retry-unknown-member":
                retry_unknown_members.append(int(value))
            else:
                options[numbers[flag]] = int(value)
        else:
            raise ValueError(f"Unexpected swarm resume option {flag}")
    if members:
        options["members"] = members
    if restart_members:
        fresh_worker_selection(members, options.get("restart", False), restart_members)
        options["restart_members"] = restart_members
    if retry_unknown_members:
        unknown_retry_selection(members, options.get("retry_unknown", False), retry_unknown_members)
        options["retry_unknown_members"] = retry_unknown_members
    if "reviewed_at" in options and not (members and "generation" in options):
        raise ValueError("Use --at with the reviewed --generation and at least one --member.")
    if "checkout_sha256" in options:
        validate_restart_checkout(
            options["checkout_sha256"], options.get("generation"), options.get("reviewed_at"), members,
            fresh_worker_selection(members, options.get("restart", False), restart_members),
            options.get("retry_unknown") or retry_unknown_members,
        )
    return options


def validate_restart_checkout(checkout_sha256, generation, cursor, members, fresh, resend):
    if checkout_sha256 is None:
        return
    if not isinstance(checkout_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", checkout_sha256):
        raise ValueError("--checkout-sha256 requires the checkout fingerprint shown by swarm recovery.")
    if generation is None or cursor is None or len(members or ()) != 1 or set(members) != set(fresh) or resend:
        raise ValueError("--checkout-sha256 requires one reviewed member restart without resend authorization.")


def fresh_worker_selection(members, restart, restart_members) -> set[int]:
    if restart_members:
        if (restart or not isinstance(members, list) or not members or not isinstance(restart_members, list)
                or any(type(ordinal) is not int or ordinal < 1 for ordinal in members)
                or any(type(ordinal) is not int or ordinal < 1 for ordinal in restart_members)
                or len(set(restart_members)) != len(restart_members) or set(restart_members) - set(members)):
            raise ValueError("Use --restart-member once for each fresh worker, with a matching --member and without --restart.")
        return set(restart_members)
    return set(members or ()) if restart else set()


def unknown_retry_selection(members, retry_unknown, retry_unknown_members) -> set[int]:
    if retry_unknown_members is None:
        return set()
    if (retry_unknown or not isinstance(members, list) or not isinstance(retry_unknown_members, list)
            or not retry_unknown_members or any(type(n) is not int or n < 1 for n in retry_unknown_members)
            or len(set(retry_unknown_members)) != len(retry_unknown_members)
            or any(n not in members for n in retry_unknown_members)):
        raise ValueError("Use --retry-unknown-member once per matching --member without --retry-unknown.")
    return set(retry_unknown_members)


def validate_unknown_retry_members(body, opening):
    if "retry_unknown_members" not in body:
        return ()
    operator = opening.get("operator_submission")
    owner = body.get("owner_recovery")
    standalone = operator and not operator.get("tower") and not opening.get("parent_effect")
    scoped_owner = isinstance(owner, dict) and owner.get("version") == SCOPED_OWNER_RECOVERY
    if ((not standalone and not scoped_owner) or body.get("retry_unknown") is not False
            or "retry_read_timeout" in body):
        raise ValueError("Per-member resend authority requires an operator-reviewed swarm generation")
    selected = unknown_retry_selection(body.get("ordinals"), False, body["retry_unknown_members"])
    if sorted(selected) != body["retry_unknown_members"]:
        raise ValueError("Invalid per-member retry authority in the saved swarm generation")
    return body["retry_unknown_members"]


def member_can_retry_unknown(admission, member):
    return admission.get("retry_unknown") is True or member in admission.get("retry_unknown_members", ())


def swarm_recovery_command(operation, batch, generation, cursor, members, fresh, retry_unknown, *,
                           retry_unknown_members=(), checkout_sha256=None):
    command = f"{operation} {batch} --generation {generation} --at {cursor}"
    command += "".join(f" --member {ordinal}" for ordinal in members)
    if fresh:
        command += " --restart" if len(fresh) == len(members) else "".join(
            f" --restart-member {ordinal}" for ordinal in fresh
        )
    if checkout_sha256 is not None:
        command += f" --checkout-sha256 {checkout_sha256}"
    if retry_unknown:
        return command + " --retry-unknown"
    return command + "".join(f" --retry-unknown-member {ordinal}" for ordinal in retry_unknown_members)


def resumed_fresh_members(body, checkpoint_version, *, guarded=False) -> set[int]:
    marker = body.get("worker_checkpoint")
    if "worktree_restart" in body:
        ordinals = body.get("ordinals")
        if ((checkpoint_version != 1 and not guarded) or marker != WORKTREE_CHECKPOINT_RESTART
                or body.get("restart") is not True or "restart_members" in body
                or not isinstance(ordinals, list) or len(ordinals) != 1
                or type(ordinals[0]) is not int or ordinals[0] < 1):
            raise ValueError("Invalid managed writer restart protocol")
        return set(ordinals)
    if "restart_members" in body:
        selected, restart_members = body.get("ordinals"), body["restart_members"]
        if (checkpoint_version != 1 or marker != MIXED_CHECKPOINT_RESUME or body.get("restart")
                or not isinstance(selected, list) or not isinstance(restart_members, list) or not restart_members
                or len(restart_members) >= len(selected)):
            raise ValueError("Invalid mixed buffered worker recovery receipt")
        return fresh_worker_selection(selected, False, restart_members)
    if marker != checkpoint_version:
        raise ValueError("The resumed batch changed its buffered worker checkpoint protocol")
    return set(body["ordinals"]) if body.get("restart") else set()


def foreground_retry_mode(journal, workspace, batch, parent):
    """Find the original local recovery entry point for an owned root batch."""
    with journal.transaction() as db:
        opening = db.execute("""
            SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            WHERE s.workspace=? AND s.category='swarm' AND s.id=? AND s.parent=? AND e.kind='batch.opened'
        """, (workspace, batch, parent)).fetchone()
    if opening is None:
        return None
    manifest = json.loads(opening["body"])
    effect = manifest.get("parent_effect") or {}
    if manifest.get("session_id") != parent or manifest.get("operator_submission"):
        return None
    if any(key in effect for key in ("root_batch", "workflow", "goal")):
        return None
    return "recover" if "turn" in effect else "resume"


def needs_replay_authority(member):
    if (member.get("result") or {}).get("recovery_state") == WORKER_RETRY_SOURCE_CHANGED:
        return False
    if member.get("transport_no_send") or member.get("draft_dispatch_refused") or member.get("source_dispatch_refused"):
        return False
    if member.get("pending_buffered_reply") or (member.get("engine") == "darwin" and member.get("pending_guarded_reply")):
        return True
    boundary = member.get("dispatch_state")
    if boundary in {SAVED_ACCOUNTING_REPLY, SAVED_OPENAI_RESPONSE, SAVED_CONTEXT_PREFLIGHT, SAVED_CONTEXT_STOP,
                    SAVED_DRAFT_FEEDBACK, SAVED_DRAFT_REPAIR, SAVED_READ_FEEDBACK, SAVED_WORKTREE_FEEDBACK,
                    SAVED_FOCUSED_EDIT_REMINDER}:
        return False
    if boundary == SAVED_SYNTHESIS and member.get("worktree"):
        return False
    if (member.get("result") or {}).get("timed_out") is True and boundary not in {
        SAVED_CAPACITY_REQUEST, SAVED_PROVIDER_RETRY, SAVED_DARWIN_TURN, SAVED_WORKER_TURN,
    }:
        return True
    if boundary == SAVED_DRAFT_CHECK:
        return False
    if member.get("sent_messages") or (member["state"] == "started" and boundary not in {
        "before_first_request", SAVED_CAPACITY_REQUEST, SAVED_PROVIDER_RETRY, SAVED_TOOL_REQUEST, SAVED_SYNTHESIS,
        SAVED_ARGUMENT_REPAIR, SAVED_READ_CHECK, SAVED_FINDING_CHECK, SAVED_WORKER_COMPACTION, SAVED_WORKER_OPENING,
        SAVED_DARWIN_PHASE, SAVED_DARWIN_TURN, SAVED_WORKER_TURN,
    }):
        return True
    # A restart carries earlier instructions in the assignment. Retry
    # authority follows delivery attempts in the active origin.
    first_generation = member["stream_origin"] if member.get("restart_checkpoint") else 1
    latest = max(
        (
            (msg["sequence"], attempts) for msg in member.get("messages", ())
            if (attempts := [attempt for attempt in msg["attempts"] if attempt["generation"] >= first_generation])
        ),
        key=lambda candidate: (candidate[1][-1]["generation"], candidate[0]),
        default=None,
    )
    return latest is not None and any(
        attempt["state"] != "budget_denied" for attempt in latest[1]
    )


def settled_missing_edit(member: dict) -> bool:
    result = member.get("result") or {}
    return member["state"] == "failed" and result.get("error") in MISSING_REQUIRED_EDIT


def settled_tool_rejection(member: dict) -> bool:
    result = member.get("result") or {}
    return (
        member["state"] == "failed" and "stream_origin" in member
        and result.get("error") == TOOL_REJECTED and not result.get("recovery_state")
    )


def settled_context_stop(member: dict) -> bool:
    return member["state"] == "failed" and bool(member.get("context_stop"))


def retry_candidate(member: dict, *, fresh_reader=False) -> bool:
    result = member.get("result") or {}
    recovery = result.get("recovery_state")
    return (
        member["state"] in {"queued", "failed", "started"}
        and not member.get("continued_as")
        and not member.get("retained_completion")
        and "stop_requested_at" not in member
        and recovery not in {WORKER_OPENING_OVER_BUDGET, WORKER_DRAFT_VERIFIER_UNAVAILABLE}
        and result.get("error") not in {RANKED_SEARCH_REVOKED, WORKFLOW_REVIEW_REVISION_CHANGED}
        and not (member.get("engine") == "darwin" and recovery == "context_recovery_stopped")
        and not settled_context_stop(member)
        and not settled_missing_edit(member)
        and not partial_writer_waits_for_owner(result)
        and not settled_partial_cutoff(result)
        and (fresh_reader or not settled_tool_rejection(member))
    )


def can_restart_rejected_reader(roster: dict, member: dict) -> bool:
    return bool(
        roster.get("worker_checkpoint") and not member.get("worktree")
        and settled_tool_rejection(member) and retry_candidate(member, fresh_reader=True)
    )


def fresh_reader_reason(roster: dict, member: dict) -> str | None:
    if not roster.get("worker_checkpoint") or member.get("worktree"):
        return None
    state = (member.get("result") or {}).get("recovery_state")
    if state == "provider_retry_changed":
        return "The original request input or provider configuration changed. Restart this read-only worker with its saved assignment."
    if state == "history_changed" and member.get("pending_buffered_reply"):
        return "The saved session differs from the original request. Restore that session or restart this read-only worker."
    if state in {"worker_source_changed", "worker_read_unverifiable"}:
        return "Saved reads need fresh evidence. Start a new child session."
    return None


def can_refresh_writer_restart(member: dict) -> bool:
    return bool(
        member.get("restart_checkpoint") and retry_candidate(member)
        and not (member.get("pending_buffered_reply") or member.get("pending_guarded_reply"))
        and (member["state"] in {"queued", "started"}
             or (member.get("result") or {}).get("recovery_state") == WORKER_RESTART_CHECKOUT_CHANGED)
    )


def can_restart_changed_writer(roster: dict, member: dict) -> bool:
    source_stopped = (
        roster["state"] != "open" and member["state"] == "failed"
        and (member.get("result") or {}).get("recovery_state") == WORKER_RETRY_SOURCE_CHANGED
    )
    unsent_source_stop = (
        member["state"] == "started" and (source_stop := member.get("unsent_source_stop"))
        and source_stop["generation"] == member.get("generation", 1)
        and not (member.get("pending_buffered_reply") or member.get("pending_guarded_reply"))
    )
    return bool(
        roster.get("submission") == "operator" and (roster.get("worker_checkpoint") == 1 or roster.get("worker_transport"))
        and not any(roster.get(field) for field in ("peer_messages", "peer_group", "wake_request"))
        and member.get("worktree") and not member.get("source_id")
        and retry_candidate(member) and (source_stopped or unsent_source_stop or can_refresh_writer_restart(member))
        and all(
            message["state"] == "withdrawn"
            or (message["state"] in {"delivered", "parked", "queued"}
                and not (message.get("source") or message.get("wake_id")))
            for message in member.get("messages", ())
        )
    )


def select_retry_members(roster, members, retry_unknown, *, fresh_members=(), retry_unknown_members=()):
    if any(member.get("retained_completion") for member in roster["members"]):
        raise ValueError("Use swarm recovery to settle the retained worker results before retrying")
    selected = [
        member for member in roster["members"]
        if (retry_candidate(member)
            or (member["ordinal"] in fresh_members and can_restart_rejected_reader(roster, member)))
        and (retry_unknown or member["ordinal"] in retry_unknown_members
             or roster.get("worker_transport") or roster.get("worker_stream")
             or (member["ordinal"] in fresh_members and can_refresh_writer_restart(member))
             or member.get("pending_buffered_reply") or not needs_replay_authority(member))
    ]
    if members is not None:
        if (
            not isinstance(members, list)
            or not members
            or any(type(n) is not int or n < 1 for n in members)
            or len(set(members)) != len(members)
        ):
            raise ValueError("Select each positive member ordinal at most once")
        requested = set(members)
        if any(member["ordinal"] in requested and settled_missing_edit(member) for member in roster["members"]):
            raise ValueError("A required edit settled without changes. Use swarm recovery to find its follow-up command.")
        if any(member["ordinal"] in requested and partial_writer_waits_for_owner(member.get("result") or {})
               for member in roster["members"]):
            raise ValueError("The worker is waiting for an answer. Use swarm recovery to continue its saved draft.")
        if any(member["ordinal"] in requested and settled_partial_cutoff(member.get("result") or {})
               for member in roster["members"]):
            raise ValueError("The worker settled at its output limit. Use swarm recovery to continue its saved draft.")
        ineligible = requested.difference(m["ordinal"] for m in selected)
        if ineligible:
            if any(member["ordinal"] in ineligible and settled_context_stop(member) for member in roster["members"]):
                raise ValueError("A selected worker reached a terminal context stop. Use swarm recovery to inspect its saved work.")
            if any(member["ordinal"] in ineligible and settled_tool_rejection(member) for member in roster["members"]):
                raise ValueError("A selected worker settled after a rejected tool proposal. Use swarm recovery to continue.")
            raise ValueError(
                f"Ineligible swarm members: {sorted(ineligible)}. Inspect the roster before retrying."
            )
        selected = [m for m in selected if m["ordinal"] in requested]
    if not selected:
        raise ValueError("No eligible members to resume. Use swarm recovery to inspect the recorded outcomes.")
    if any(row["ordinal"] in fresh_members and row.get("dispatch_state") == SAVED_OPENAI_RESPONSE for row in selected):
        raise ValueError("Resume the accepted OpenAI response before restarting its worker.")
    if not retry_unknown and any(
        row["ordinal"] in fresh_members and row["ordinal"] not in retry_unknown_members
        and row.get("pending_buffered_reply") and not can_restart_changed_writer(roster, row)
        for row in selected
    ):
        raise ValueError("Use --retry-unknown to restart a worker with an unconfirmed provider request.")
    return selected


def _guarded_reply_state(receipt, member, pending, budget):
    from wairu.sessions.spending import BudgetLedger

    owner = f"swarm/{receipt.id}/generation/{pending['generation']}/member/{member['ordinal']}"
    ledger = BudgetLedger(receipt.journal, receipt.workspace)
    with receipt.journal.transaction() as db:
        return ledger.native_request_reply_state_in(db, budget, owner, pending["turn_id"], pending["attempt_sequence"])


async def require_saved_worker_replies(client, receipt, members, *, guarded_budget=None):
    """Check saved-only recovery before admitting another worker generation."""
    from wairu.sessions.coding_archive import read_bound_saved_completion
    from wairu.sessions.coding_receipts import UnsettledTurn

    missing = []
    ready = []
    problems = []
    for member in members:
        ordinal = member["ordinal"]
        darwin = member.get("engine") == "darwin"
        guarded = member.get("pending_guarded_reply") if guarded_budget and not member.get("engine") else None
        pending = guarded or member.get("pending_buffered_reply")
        if not pending:
            ready.append(ordinal)
            continue
        seq = pending["attempt_sequence"]
        stream = pending["turn_id"]
        events = await asyncio.to_thread(
            receipt.journal.events, receipt.workspace, "swarm-turn", stream, after=seq - 1, limit=1,
        )
        if not events or (event := events[0])["seq"] != seq or event["kind"] != "attempt.started":
            raise JournalConflict("The recorded worker request changed. Review the swarm before resuming.")
        body = event["body"]
        binding = body.get("completion")
        if body.get("step") != pending["step"] or not binding:
            raise JournalConflict("The recorded worker request changed. Review the swarm before resuming.")
        if guarded or darwin:
            openings = await asyncio.to_thread(
                receipt.journal.events, receipt.workspace, "swarm-turn", stream, limit=1,
            )
            opening = openings[0]["body"] if openings and openings[0]["kind"] == "turn.opened" else {}
            worker = opening.get("worker", {})
            if (worker.get("batch") != receipt.id or worker.get("member") != ordinal
                    or worker.get("origin") != member.get("stream_origin")):
                raise JournalConflict("The recorded worker request changed. Review the swarm before resuming.")
            if darwin:
                from wairu.sessions.swarm_darwin import darwin_phase_session

                step = pending["step"]
                identity = body.get("darwin_input")
                engine = worker.get("engine")
                descriptor = engine.get("descriptor") if isinstance(engine, dict) else None
                if (
                    type(step) is not int or step < 0 or not isinstance(descriptor, dict)
                    or descriptor.get("engine") != "darwin" or not isinstance(identity, dict)
                    or identity.get("request_id") != f"{stream}/model/{step + 1}"
                ):
                    raise JournalConflict("The recorded Darwin phase changed. Review the swarm before resuming.")
                session_id = darwin_phase_session(stream, step)
            else:
                session_id = opening.get("llmcore_session_id")
                if (opening.get("budget_id") != guarded_budget or body.get("worker_generation") != guarded["generation"]
                        or binding.get("spend") is not True or not session_id):
                    raise JournalConflict("The recorded worker request changed. Review the swarm before resuming.")
        else:
            session_id = member["result"]["session_id"]
        try:
            reply = await read_bound_saved_completion(client, binding, session_id)
        except UnsettledTurn as exc:
            detail = f"Worker {ordinal} ({exc.state}) · {exc}."
            if exc.state == "history_changed":
                detail += " Restore its original session or store."
                if not guarded and not member.get("worktree"):
                    detail += f" To start a read-only child afresh, use --member {ordinal} --restart-member {ordinal} --retry-unknown."
            problems.append(detail)
        else:
            staged = reply is None and guarded and await asyncio.to_thread(
                _guarded_reply_state, receipt, member, guarded, guarded_budget,
            )
            (ready if reply is not None or staged else missing).append(ordinal)
    if missing:
        workers = ", ".join(map(str, missing))
        label = "worker" if len(missing) == 1 else "workers"
        flags = " ".join(f"--retry-unknown-member {ordinal}" for ordinal in missing)
        problems.append(f"No saved provider reply for {label} {workers}. "
                        f"Select the workers with --member and add {flags} to authorize a resend.")
    if problems:
        if ready:
            flags = " ".join(f"--member {ordinal}" for ordinal in ready)
            problems.append(f"Resume the ready workers with {flags}.")
        raise ValueError("\n".join(problems))


def worker_retry_timeout(resume, opening):
    """Validate the one-attempt transport override recorded by an operator."""
    if "retry_read_timeout" not in resume:
        return None
    pin = resume["retry_read_timeout"]
    submission = opening.get("operator_submission") or {}
    if (
        not isinstance(pin, dict) or pin.keys() != {"member", "turn_id", "attempt_sequence", "seconds"}
        or type(pin["member"]) is not int or not 1 <= pin["member"] <= len(opening["items"])
        or resume.get("ordinals") != [pin["member"]] or resume.get("retry_unknown") is not True
        or resume.get("restart") or resume.get("restart_members")
        or not submission or submission.get("tower") or opening.get("parent_effect")
        or opening.get("budget_id") or not opening.get("worker_checkpoint")
        or type(pin["seconds"]) is not int or not 0 < pin["seconds"] <= 2**31 - 1
        or type(pin["attempt_sequence"]) is not int or pin["attempt_sequence"] <= 1
        or not isinstance(turn := pin["turn_id"], str) or len(turn) != 32 or UUID(turn).hex != turn
    ):
        raise ValueError("Invalid recorded Swarm read-timeout retry")
    return pin


def bind_worker_retry_timeout(journal, workspace, batch, member, seconds):
    """Pin the exact unanswered request before admitting the resumed generation."""
    from wairu.sessions.swarm_timeline import (
        replay_worker_turn, swarm_batch_events, swarm_reader, swarm_worker_turns,
    )

    ordinal, origin = member["ordinal"], member.get("stream_origin", 1)
    with journal.transaction() as db:
        db.execute("BEGIN")
        owner = swarm_reader(journal, db, workspace, batch)
        _, opening, _, starts = swarm_batch_events(db, owner, ordinal)
        turns = swarm_worker_turns(journal, db, owner, opening, starts, ordinal, {})
        matching = [turn for turn in turns if turn[1] == origin]
        if matching:
            _, _, iteration, stream, _, worker = matching[-1]
            turn = replay_worker_turn(worker, iteration, opening, member.get("generation", 1))
            turn.load_in(db)
            attempt = turn.recoverable_provider_attempt
            pending = turn.pending_provider_retry
            if (attempt and turn._supports_retry_timeout(seconds)
                    and (turn.provider_retry_eligible or (pending and pending.get("source") is None
                         and pending.get("http_read_timeout", seconds) == seconds))):
                pin = {"member": ordinal, "turn_id": stream, "attempt_sequence": attempt["sequence"], "seconds": seconds}
                return worker_retry_timeout({
                    "retry_read_timeout": pin, "ordinals": [ordinal], "retry_unknown": True,
                }, opening)
    raise ValueError("No unanswered direct Lite worker request supports an HTTP read-timeout override")


def _exists(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_retry_requests'"
    ).fetchone() is not None


def _initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_retry_requests (
        id TEXT PRIMARY KEY, batch TEXT NOT NULL REFERENCES streams(id),
        workspace TEXT NOT NULL, parent TEXT NOT NULL, generation INTEGER NOT NULL,
        reviewed_at INTEGER NOT NULL, members TEXT NOT NULL, retry_unknown INTEGER NOT NULL,
        requested_at REAL NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
        admitted_generation INTEGER, detail TEXT
    )""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS swarm_retry_queue
        ON swarm_retry_requests(batch,generation) WHERE state='queued'""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_retry_parent
        ON swarm_retry_requests(workspace,parent,state,requested_at,id)""")


def _parent_effect(db, batch):
    opening = db.execute(
        "SELECT json_extract(body, '$.parent_effect') AS effect FROM events "
        "WHERE stream=? AND seq=1 AND kind='batch.opened'",
        (batch,),
    ).fetchone()
    return json.loads(opening["effect"]) if opening and opening["effect"] is not None else {}


def _receipt(db, row):
    effect = _parent_effect(db, row["batch"])
    coding_turn = effect.get("turn") if "root_batch" not in effect else None
    return {
        **dict(row),
        "members": json.loads(row["members"]),
        "retry_unknown": bool(row["retry_unknown"]),
        **({"coding_turn": coding_turn} if coding_turn is not None else {}),
    }


def _read(journal, sql, parameters):
    try:
        with journal.transaction() as db:
            return [_receipt(db, row) for row in db.execute(sql, parameters)] if _exists(db) else []
    except (FileNotFoundError, UninitializedJournal):
        return []


def read_retry(journal, workspace, parent, request_id):
    rows = _read(
        journal,
        "SELECT * FROM swarm_retry_requests WHERE workspace=? AND parent=? AND id=?",
        (workspace, parent, UUID(request_id).hex),
    )
    if not rows:
        raise ValueError("Unknown retry request in this parent session and workspace")
    return rows[0]


def batch_retries(journal, workspace, batch):
    return _read(
        journal,
        """SELECT * FROM swarm_retry_requests WHERE workspace=? AND batch=?
           ORDER BY requested_at DESC,id DESC LIMIT 10""",
        (workspace, batch),
    )


def next_retry(journal, workspace, parent):
    rows = _read(
        journal,
        """SELECT * FROM swarm_retry_requests WHERE workspace=? AND parent=? AND state='queued'
           ORDER BY requested_at,id LIMIT 1""",
        (workspace, parent),
    )
    return rows[0] if rows else None


def validate_owner_recovery(body, opening):
    effect = opening.get("parent_effect") or {}
    marker = body.get("owner_recovery")
    if (not isinstance(marker, dict) or marker.keys() != {"version", "effect_sha256"}
            or type(marker["version"]) is not int or marker["version"] not in (1, SCOPED_OWNER_RECOVERY)
            or not effect.get("turn") or any(key in effect for key in ("goal", "workflow", "root_batch"))
            or marker["effect_sha256"] != contract_digest(effect)
            or "retry_request" in body
            or type(body.get("retry_unknown")) is not bool
            or type(deadline := body.get("generation_deadline")) not in (int, float)
            or not 0 < deadline or not math.isfinite(deadline)):
        raise JournalConflict("Invalid recorded owner swarm recovery")
    if marker["version"] == SCOPED_OWNER_RECOVERY:
        if not validate_unknown_retry_members(body, opening):
            raise JournalConflict("The recorded owner recovery has no scoped resend grant")
    elif "restart_members" not in body or "retry_unknown_members" in body:
        raise JournalConflict("Invalid recorded owner swarm recovery")
    resumed_fresh_members(body, (opening.get("worker_checkpoint") or {}).get("version"))
    return effect


def parent_retry_admission(db, workspace, parent, batch, *, workflow_member=None):
    """Bind the current root generation to its admitted command and journal order."""
    row = db.execute(
        """SELECT e.seq, e.rowid AS occurrence, e.kind, e.body FROM events e
           JOIN streams s ON s.id=e.stream
           WHERE s.workspace=? AND s.parent=? AND s.category='swarm' AND s.id=?
             AND e.kind IN ('batch.opened','batch.resumed') ORDER BY e.seq DESC LIMIT 1""",
        (workspace, parent, batch),
    ).fetchone()
    admission = json.loads(row["body"]) if row else {}
    if workflow_member is not None:
        if (row and row["kind"] == "batch.resumed" and admission.get("retry_unknown") is True
                and admission["ordinals"] == [workflow_member]):
            return admission, row["occurrence"]
        return None
    if "owner_recovery" in admission:
        opening = db.execute("SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (batch,)).fetchone()
        if opening is None or row["kind"] != "batch.resumed":
            raise JournalConflict("The owner recovery has no original batch admission")
        validate_owner_recovery(admission, json.loads(opening["body"]))
        return admission, row["occurrence"]
    if not (request := admission.get("retry_request")):
        return None
    if not _exists(db) or not db.execute(
        """SELECT 1 FROM swarm_retry_requests
           WHERE id=? AND workspace=? AND parent=? AND batch=? AND state='admitted'
             AND generation=? AND admitted_generation=? AND reviewed_at=? AND members=? AND retry_unknown=?""",
        (request, workspace, parent, batch, admission["generation"] - 1, admission["generation"],
         row["seq"] - 1, json.dumps(admission["ordinals"]), admission["retry_unknown"]),
    ).fetchone():
        raise JournalConflict("The swarm generation has no matching admitted retry receipt")
    return admission, row["occurrence"]


def coordinator_available(journal, workspace, batch):
    try:
        with JournalWriter(journal, workspace, "", "swarm", batch).claim():
            return True
    except CoordinatorBusy:
        return False


def request_retry(
    journal, workspace, parent, batch, generation, cursor, members, retry_unknown, request_id, *, turn_id=None,
):
    from wairu.sessions.swarm_parent import require_parent_effect
    from wairu.sessions.swarm_receipts import read_swarm

    writer = JournalWriter(journal, workspace, parent, "swarm", batch)
    request_id = UUID(request_id).hex
    batch = writer.id
    # An acknowledgement can be lost while a parent is already working.
    def previous(db):
        row = db.execute("SELECT * FROM swarm_retry_requests WHERE id=?", (request_id,)).fetchone()
        if row is None:
            return None
        receipt = _receipt(db, row)
        if (
            (row["workspace"], row["parent"], row["batch"], row["generation"], row["reviewed_at"])
            != (workspace, parent, batch, generation, cursor)
            or receipt["members"] != sorted(members)
            or receipt["retry_unknown"] != retry_unknown
            or (turn_id is not None and receipt.get("coding_turn") != turn_id)
        ):
            raise JournalConflict("Retry request ID already has a different meaning")
        return receipt

    with journal.transaction() as db:
        if _exists(db) and (receipt := previous(db)):
            return receipt

    with writer.claim(), journal.transaction(write=True) as db:
        _initialize(db)
        if receipt := previous(db):
            return receipt
        roster = read_swarm(journal, workspace, batch)
        if "workflow" in roster:
            raise ValueError("Resume this review through its original workflow")
        effect = _parent_effect(db, batch)
        if "goal" in effect:
            raise ValueError("Resume this writer through its original goal runner")
        if "root_batch" in effect:
            raise ValueError("Request recovery through the original root swarm")
        if turn_id is not None and effect.get("turn") != turn_id:
            raise JournalConflict("The batch belongs to a different recorded turn")
        if roster["session_id"] != parent:
            raise ValueError("Retry belongs to a different parent session")
        if (roster["generation"], roster["through_seq"]) != (generation, cursor):
            raise JournalConflict("Stale swarm cursor. Inspect the current roster before retrying.")
        if effect:
            require_parent_effect(db, writer, effect)
            if db.execute(
                "SELECT 1 FROM events WHERE stream=? AND kind='batch.closed' "
                "AND json_type(body, '$.coding_result') IS NOT NULL",
                (batch,),
            ).fetchone():
                raise JournalConflict("The swarm has already sealed its parent result")
        selected = select_retry_members(roster, members, retry_unknown)
        if db.execute(
            "SELECT 1 FROM swarm_retry_requests WHERE batch=? AND generation=? AND state='queued'",
            (batch, generation),
        ).fetchone():
            raise JournalConflict("This generation already has a queued retry request")
        db.execute(
            """INSERT INTO swarm_retry_requests
                (id,batch,workspace,parent,generation,reviewed_at,members,retry_unknown,requested_at)
                VALUES (?,?,?,?,?,?,?,?,?)""",
            (request_id, batch, workspace, parent, generation, cursor,
             json.dumps([m["ordinal"] for m in selected]), retry_unknown, time.time()),
        )
        return previous(db)


def admit_retry(db, *, batch, generation, request, workspace, parent, cursor, ordinals, retry_unknown):
    """Join the handoff receipt to the exact transaction that admits the generation."""
    if request is not None:
        result = db.execute(
            """UPDATE swarm_retry_requests SET state='admitted', admitted_generation=?
               WHERE id=? AND batch=? AND generation=? AND state='queued'
               AND workspace=? AND parent=? AND reviewed_at=? AND members=? AND retry_unknown=?""",
            (generation, request["id"], batch, generation - 1,
             workspace, parent, cursor, json.dumps(ordinals), retry_unknown),
        )
        if result.rowcount != 1:
            raise JournalConflict("Retry request is no longer queued")
    if _exists(db):
        db.execute(
            """UPDATE swarm_retry_requests SET state='superseded'
               WHERE batch=? AND generation<? AND state='queued'""",
            (batch, generation),
        )


def decline_retry(journal, request, detail):
    with journal.transaction(write=True) as db:
        db.execute(
            """UPDATE swarm_retry_requests SET state='declined',detail=?
               WHERE id=? AND state='queued'""",
            (detail, request["id"]),
        )


def supersede_queued_retries(db, batch):
    """The original parent has a sealed result, so no queued retry can run."""
    if _exists(db):
        db.execute(
            "UPDATE swarm_retry_requests SET state='superseded' WHERE batch=? AND state='queued'", (batch,),
        )
