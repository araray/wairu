"""Read a payload-free operator snapshot of recorded swarm work."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from time import monotonic, sleep, time

from wairu.host.job_access import plain_output
from wairu.plugins.patch_files import PATCH_FILES
from wairu.sessions.context_retry_evidence import (
    counted_context_input,
    format_context_retry_stop,
    native_context_api,
    native_context_api_label,
    project_context_retry_stop,
)
from wairu.sessions.journal import JournalWriter, UninitializedJournal
from wairu.sessions.live_response import LIVE_BOUNDARY
from wairu.sessions.managed_accounting import format_openrouter_reply_state
from wairu.sessions.recorded_http import format_wire_transfer
from wairu.sessions.recorded_provider import (
    format_client_timing,
    format_dispatch_timing,
    format_prepared_change,
    format_prepared_context,
    format_provider_phase,
    format_stream_activity,
    provider_activity_in,
    read_first_stream_text_in,
)
from wairu.sessions.spending import BudgetLedger, format_budget_denial
from wairu.sessions.swarm_evidence import check_required_reads, format_nested_read_targets, read_evidence_summary
from wairu.sessions.swarm_findings import finding_progress
from wairu.sessions.swarm_inbox import _stopped
from wairu.sessions.swarm_live import _ATTEMPT_GENERATION, latest_worker_turn, roster_worker
from wairu.sessions.swarm_reads import pending_required_read_proofs_in, required_read_proofs_in
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import SAVED_CAPACITY_REQUEST
from wairu.sessions.swarm_tool_activity import (
    proposal_rejection_label,
    worker_proposal_rejection,
    worker_tool_result_state,
)
from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_TOOLS
from wairu.sessions.tool_inventory_receipts import _event_body
from wairu.sessions.tool_outcomes import TOOL_REJECTED, TOOL_STALLED, TOOL_STALL_CONTINUATIONS
from wairu.sessions.trace_context import PUBLIC_TOOLS

_TOOL_STAGES = {"approval.requested": "awaiting_approval", "effect.started": "running"}
_PHASES = {
    "model_request": "model attempt pending", "tools": "tool group", "between_requests": "between requests",
    "draft_check": "worktree verification",
    "finalizing": "finalizing result", "recovery": "recovery boundary", "prior_generation": "earlier generation",
    "context_recovery": "context recovery", "tool_rejection": "tool proposal rejected", "last_tool_group": "last tool group",
}
_PENDING_LIMIT = 8
_REJECTION = """(json_type(body,'$.tool_rejection')='object'
                 OR json_type(body,'$.darwin_reply.proposal_rejection')='object')"""


def _tool_group(db, turn, boundary, *, through):
    step, sequence = boundary["step"], boundary["seq"]
    proposed = db.execute("""
        SELECT json_extract(item.value,'$.id') AS call_id,json_extract(item.value,'$.name') AS name
        FROM events e JOIN json_each(e.body,'$.calls') item
        WHERE e.stream=? AND e.seq=? ORDER BY item.key
    """, (turn, sequence)).fetchall()
    names = {row["call_id"]: row["name"] for row in proposed}
    calls = {call_id: {"tool": name if isinstance(name, str) and name in PUBLIC_TOOLS else "other",
                       "stage": "proposed", "at": sequence} for call_id, name in names.items()}
    for event in db.execute("""
        SELECT seq,kind,CASE WHEN kind='tool.result' THEN json_extract(body,'$.result.call_id')
                             ELSE json_extract(body,'$.call_id') END AS call_id,
               json_extract(body,'$.approved') AS approved,digest,
               CASE WHEN kind='tool.result' THEN body END AS body
        FROM events WHERE stream=? AND seq>? AND seq<=? AND json_extract(body,'$.step')=?
            AND kind IN ('approval.requested','approval.decided','effect.started','tool.result')
        ORDER BY seq
    """, (turn, sequence, through, step)):
        call_id = event["call_id"]
        if (call := calls.get(call_id)) is None:
            continue
        if event["kind"] != "tool.result":
            stage = _TOOL_STAGES.get(event["kind"])
            call.update(stage=stage or ("approved" if event["approved"] == 1 else "denied"), at=event["seq"])
            continue
        try:
            body = _event_body(event, label="worker tool result")
            if body["result"]["tool_name"] != names[call_id] or type(body["executed"]) is not bool:
                raise ValueError("Worker tool result differs from its proposal")
            if body.get("pending") is not None:
                call.update(stage="awaiting_result", at=event["seq"])
                continue
            outcome = worker_tool_result_state(body, denied=call["stage"] == "denied")
        except (KeyError, TypeError, ValueError):
            call.update(stage="receipt_unavailable", at=event["seq"])
        else:
            call.update(stage="settled", at=event["seq"], state=outcome)
    pending = [call for call in calls.values() if call["stage"] != "settled"]
    pending.sort(key=lambda call: call["stage"] not in {"running", "awaiting_approval"})
    saved = [{"tool": call["tool"], "at": call["at"], "state": call["state"]}
             for call in calls.values() if call["stage"] == "settled"]
    outcomes = dict(Counter(result["state"] for result in saved))
    return {"phase": "tools" if pending else "between_requests", "calls": len(calls),
            "settled": len(saved), "saved_results": saved[:_PENDING_LIMIT],
            "outcomes": outcomes, "pending": pending[:_PENDING_LIMIT], "pending_total": len(pending)}


def _settled_proposal_in(db, turn_id, through, *, after=0, step=None, include_calls=False):
    return db.execute(f"""
        SELECT seq, kind, json_extract(body,'$.step') AS step, digest,
               CASE WHEN {_REJECTION} THEN body END AS body
        FROM events
        WHERE stream=? AND seq>? AND seq<=? AND kind IN ('attempt.settled','attempt.reconciled')
          AND (? IS NULL OR json_extract(body,'$.step')=?)
          AND ({_REJECTION} OR (? AND json_array_length(body,'$.calls')>0))
        ORDER BY seq DESC LIMIT 1
    """, (turn_id, after, through, step, step, include_calls)).fetchone()


def _rejection_details(row, *, darwin_repair_of=None):
    if row is None or row["body"] is None or type(row["step"]) is not int:
        return None
    if proposal := worker_proposal_rejection(_event_body(row, label="worker tool proposal")):
        return {
            "proposal_at": row["seq"], "step": row["step"], "reason": proposal.reason,
            "repair": proposal.repair_mode == "lite" or (
                proposal.repair_mode == "darwin" and darwin_repair_of == row["step"] + 1
            ),
            **({"code": proposal.code} if proposal.code else {}),
            **({"tool": proposal.tool} if proposal.tool else {}),
        }
    return None


def _preceding_tool_activity(db, turn_id, request_at, step, darwin_repair_of):
    if not step:
        return {}
    prior = _settled_proposal_in(db, turn_id, request_at - 1, step=step - 1, include_calls=True)
    if prior is None:
        return {}
    if rejection := _rejection_details(prior, darwin_repair_of=darwin_repair_of):
        return {"previous_tool_rejection": rejection}
    return {"previous_tool_group": _tool_group_summary(db, turn_id, prior, through=request_at - 1)}


def _tool_group_summary(db, turn_id, proposal, *, through):
    group = _tool_group(db, turn_id, proposal, through=through)
    return {"proposal_at": proposal["seq"], "step": proposal["step"],
            **{key: group[key] for key in ("calls", "settled", "outcomes", "saved_results")}}


def _terminal_tool_activity(db, turn_id, through, reason):
    details = {}
    if reason in TOOL_STALL_CONTINUATIONS:
        receipt = db.execute("""
            SELECT seq, kind, body, digest FROM events
            WHERE stream=? AND kind='tools.stalled' AND seq<=? ORDER BY seq DESC LIMIT 1
        """, (turn_id, through)).fetchone()
        try:
            body = _event_body(receipt, label="worker tool stall") if receipt is not None else None
        except (ValueError, TypeError):
            body = None
        if isinstance(body, dict) and body.get("reason", TOOL_STALLED) == reason:
            details["tool_stall"] = {"reason": reason, "at": receipt["seq"]}
        else:
            details["tool_stall_unavailable"] = True
    proposal = _settled_proposal_in(db, turn_id, through, include_calls=True)
    if proposal is not None and proposal["body"] is None:
        group = _tool_group_summary(db, turn_id, proposal, through=through)
        if details or group["settled"] < group["calls"] or group["outcomes"].keys() - {"succeeded", "reused"}:
            details["previous_tool_group"] = group
    if details:
        return {"phase": "last_tool_group", **details}
    return None


def _context_stop_in(db, turn_id, boundary):
    if boundary["kind"] != "context.retry.stopped" and boundary["recovery_state"] != "context_recovery_stopped":
        return None
    return db.execute("""
        SELECT e.seq,e.at,json_extract(e.body,'$.step') AS step,
               json_extract(e.body,'$.code') AS code,json_extract(e.body,'$.reason') AS reason,
               json_type(e.body,'$.not_sent') AS not_sent
        FROM events e
        WHERE e.stream=? AND e.seq<=? AND e.kind='context.retry.stopped'
          AND NOT EXISTS (
              SELECT 1 FROM events a WHERE a.stream=e.stream AND a.seq>e.seq AND a.seq<=?
                AND a.kind='attempt.started'
          )
        ORDER BY e.seq DESC LIMIT 1
    """, (turn_id, boundary["seq"], boundary["seq"])).fetchone()


def _context_activity_in(db, fields, stop):
    turn_id, sequence, step = fields["turn_id"], fields["at"], fields.get("step")
    rejected = db.execute("""
        SELECT seq,json_extract(body,'$.rejection.input_tokens') AS input_tokens,
               json_extract(body,'$.rejection.counted_input_tokens') AS counted_input_tokens,
               json_extract(body,'$.rejection.input_bytes') AS input_bytes,
               json_extract(body,'$.rejection.api') AS api,
               json_extract(body,'$.rejection.provider') AS provider,
               json_extract(body,'$.rejection.context_window') AS context_window,
               json_extract(body,'$.rejection.input_limit') AS input_limit,
               json_type(body,'$.request_not_sent') AS not_sent
        FROM events
        WHERE stream=? AND seq<=? AND kind='attempt.context_rejected' AND json_extract(body,'$.step')=?
        ORDER BY seq DESC LIMIT 1
    """, (turn_id, sequence, step)).fetchone()
    result = {**fields, "phase": "context_recovery"}
    if rejected is not None:
        result.update({key: rejected[key] for key in ("input_tokens", "input_bytes", "context_window")
                       if type(rejected[key]) is int and rejected[key] > 0})
        proof = dict(rejected)
        if api := native_context_api(proof):
            result["context_api"] = api
        if rejected["not_sent"] == "true" and type(rejected["input_limit"]) is int and rejected["input_limit"] >= 0:
            result["input_limit"] = rejected["input_limit"]
            if count := counted_context_input(proof):
                result["counted_input_tokens"] = count
    retry = db.execute("""
        SELECT seq FROM events WHERE stream=? AND kind='context.retry.prepared' AND seq<=?
          AND (? OR json_extract(body,'$.rejection_sequence')=?) ORDER BY seq DESC LIMIT 1
    """, (turn_id, stop["seq"] if stop else fields["through_seq"], stop is not None,
          rejected["seq"] if rejected is not None else None)).fetchone()
    if retry is not None:
        result["context_retry_sequence"] = retry["seq"]
    if stop is not None:
        result["context_retry_stop"] = project_context_retry_stop(
            stop["code"], stop["reason"], not_sent=stop["not_sent"] == "true",
        )
        if rejected is not None:
            result["context_rejection_sequence"] = rejected["seq"]
    return result


def worker_activity_in(db, worker, check_source=None, *, only_terminal_diagnostic=False):
    turn = latest_worker_turn(db, worker)
    if turn is None and not (check_source or {}).get("check_base"):
        return None
    # The baseline can settle before the worker creates its first turn stream.
    turn_id = turn["id"] if turn is not None else worker.turn_id(0)
    boundary = db.execute(LIVE_BOUNDARY, (turn_id,)).fetchone() if turn is not None else None
    stop = _context_stop_in(db, turn_id, boundary) if boundary is not None else None
    tool_stop = boundary["tool_stop"] if boundary is not None else None
    if only_terminal_diagnostic and stop is None and (boundary is None or boundary["kind"] != "turn.closed"):
        return None
    if check_source and (boundary is None or boundary["kind"] in {"attempt.settled", "attempt.reconciled"}):
        from wairu.sessions.swarm_draft_checks import _BASE_STEP, draft_check_activity_in

        step = _BASE_STEP if boundary is None else boundary["step"]
        if type(step) is int and (check := draft_check_activity_in(db, worker, turn_id, step, check_source)):
            return {"turn_id": turn_id, "through_seq": turn["tail"] if turn is not None else 0,
                    "phase": "draft_check", "draft_check": check, "recorded_at": check["timing"]["started_at"],
                    **({"at": boundary["seq"] if boundary is not None else 1} if turn is not None else {}),
                    **({"step": step} if step >= 0 else {})}
    if boundary is None:
        return None
    activity = stop if stop is not None else boundary
    sequence = activity["seq"]
    common = {"turn_id": turn_id, "through_seq": turn["tail"], "at": sequence, "recorded_at": activity["at"]}
    step = activity["step"]
    if type(step) is int and step >= 0:
        common["step"] = step
    owner = db.execute(_ATTEMPT_GENERATION, (turn_id, sequence)).fetchone()
    if owner is None or owner[0] != worker.generation:
        return {**common, "phase": "prior_generation"} if owner is not None and not only_terminal_diagnostic else None
    kind = boundary["kind"]
    if kind == "attempt.context_rejected" or stop is not None:
        return _context_activity_in(db, common, stop)
    if kind == "attempt.started" and "step" in common:
        provider = provider_activity_in(db, turn_id, attempt_sequence=sequence, step=step)
        visible = read_first_stream_text_in(db, turn_id, [sequence]).get(sequence)
        previous = _preceding_tool_activity(db, turn_id, sequence, step, boundary["darwin_repair_of"])
        staged = {}
        if worker.budget:
            ledger = BudgetLedger(worker.journal, worker.workspace)
            staged = ledger.native_request_reply_state_in(
                db, worker.budget, worker.owner(owner[0]), turn_id, sequence,
            )
        return {**common, "phase": "model_request",
                **({"context_retry_sequence": retry} if type(retry := boundary["context_retry_sequence"]) is int and retry > 0 else {}),
                **({"streaming": boundary["streaming"] == 1} if boundary["streaming"] in (0, 1) else {}),
                **provider,
                **staged,
                **previous,
                **({"first_visible_ms": visible // 1_000_000} if visible is not None else {})}
    if kind in ("attempt.settled", "attempt.reconciled") and "step" in common:
        if rejection := _rejection_details(_settled_proposal_in(db, turn_id, sequence, after=sequence - 1)):
            return {**common, "phase": "tool_rejection", "tool_rejection": rejection}
        return {**common, **_tool_group(db, turn_id, boundary, through=turn["tail"])}
    if kind == "turn.closed":
        if tool_stop == TOOL_REJECTED and (rejection := _rejection_details(_settled_proposal_in(db, turn_id, sequence - 1))):
            return {**common, "phase": "tool_rejection", "tool_rejection": rejection, "turn_stopped": True}
        if only_terminal_diagnostic:
            details = _terminal_tool_activity(db, turn_id, sequence - 1, tool_stop)
            return {**common, **details} if details else None
        return {**common, "phase": "finalizing"}
    return {**common, "phase": "recovery"}


def _worker_read_coverage(db, member, worker, activity, *, active):
    required = member.get("required_reads")
    if not required:
        return None
    if evidence := (member.get("result") or {}).get("read_evidence"):
        return {"confirmed": read_evidence_summary(evidence)["covered"], "awaiting_confirmation": 0,
                "total": len(required), "sealed": True}
    proofs = required_read_proofs_in(db, worker) if worker is not None else []
    confirmed = read_evidence_summary(check_required_reads(required, proofs))["covered"]
    waiting = 0
    if active and confirmed < len(required) and activity and activity["phase"] == "model_request":
        request = db.execute("""
            SELECT json_extract(body,'$.observe_results') FROM events
            WHERE stream=? AND seq=? AND kind='attempt.started'
              AND json_type(body,'$.observe_results')='array'
        """, (activity["turn_id"], activity["at"])).fetchone()
        pending = pending_required_read_proofs_in(db, worker, request[0]) if request else []
        if pending:
            observed = read_evidence_summary(check_required_reads(required, [*proofs, *pending]))
            waiting = observed["covered"] - confirmed
    return {"confirmed": confirmed, "awaiting_confirmation": waiting, "total": len(required), "sealed": False}


def _worker_finding_progress(db, member, worker):
    if not (required := member.get("required_findings")):
        return None
    if report := (member.get("result") or {}).get("finding_evidence"):
        return {"state": "settled", **finding_progress(report)}
    if worker is not None:
        closed = db.execute("""
            SELECT t.id, json_extract(o.body,'$.worker.iteration') AS iteration, e.kind, e.body, e.digest
            FROM streams t JOIN events o ON o.stream=t.id AND o.seq=1 AND o.kind='turn.opened'
            JOIN events e ON e.stream=t.id AND e.kind='turn.closed'
            WHERE t.workspace=? AND t.parent=? AND t.category='swarm-turn'
              AND json_extract(o.body,'$.worker.batch')=?
              AND json_extract(o.body,'$.worker.member')=?
              AND json_extract(o.body,'$.worker.origin')=?
              AND json_type(e.body,'$.finding_evidence')='object'
            ORDER BY iteration DESC LIMIT 1
        """, (worker.workspace, worker.parent, worker.batch, worker.member, worker.origin)).fetchone()
        if closed is not None:
            iteration = closed["iteration"]
            if type(iteration) is not int or iteration < 0 or closed["id"] != worker.turn_id(iteration):
                raise ValueError("Finding check differs from its recorded worker identity")
            report = _event_body(closed, label="worker finding check")["finding_evidence"]
            return {"state": "last_checked", **finding_progress(report)}
    return {"state": "pending", "required": required, "cited": 0, "verified": 0, "issue_counts": {}}


def _writer_receipt_counts(db, turn, through):
    counts = Counter({"requests": 0, "reads": 0, "edits": 0})
    rows = db.execute("""
        SELECT kind, json_extract(body,'$.result.tool_name') AS tool, count(*) AS count
        FROM events WHERE stream=? AND seq<=? AND (
            kind='attempt.started' OR (kind='tool.result' AND json_type(body,'$.executed')='true'
                AND json_type(body,'$.result.success')='true' AND json_extract(body,'$.pending') IS NULL)
        ) GROUP BY kind, tool
    """, (turn, through))
    edit_tools = WORKTREE_EDITS | {PATCH_FILES}
    for row in rows:
        if row["kind"] == "attempt.started":
            counts["requests"] += row["count"]
        elif row["tool"] in edit_tools:
            counts["edits"] += row["count"]
        elif row["tool"] in WORKTREE_TOOLS:
            counts["reads"] += row["count"]
    return dict(counts)


def observe_swarm_workers(journal, workspace, roster, *, members=()):
    """Join current roster positions to generation-bound worker checkpoints."""
    batch, parent = roster["batch_id"], roster["session_id"]
    open_batch = roster["state"] == "open"
    coordinator = JournalWriter(journal, workspace, parent, "swarm", batch)
    active = open_batch and coordinator.claimed()
    result = {"coordinator_active": active, "observation": "observed" if open_batch else "settled", "workers": {}}
    with journal.transaction() as db:
        db.execute("BEGIN")
        header = db.execute("SELECT tail FROM streams WHERE id=? AND workspace=? AND parent=? AND category='swarm'",
                            (batch, workspace, parent)).fetchone()
        if header is None or header["tail"] != roster["through_seq"]:
            return {**result, "observation": "roster_advanced"}
        for member in roster["members"]:
            ordinal = member["ordinal"]
            if members and ordinal not in members:
                continue
            historical = not active or member.get("generation", 1) != roster["generation"]
            worker, activity = None, None
            if "stream_origin" in member:
                visible = not member.get("retained_completion") and member["state"] in {"started", "stop_unconfirmed"} and (
                    historical or (member["state"] == "started" and not _stopped(db, batch, ordinal, roster["generation"]))
                )
                needs_proofs = member.get("required_reads") and not (member.get("result") or {}).get("read_evidence")
                failed = member["state"] == "failed"
                needs_findings = member.get("required_findings") and not (member.get("result") or {}).get("finding_evidence")
                writer = member.get("required_edit") is True
                if visible or needs_proofs or failed or needs_findings or writer:
                    worker = roster_worker(journal, workspace, roster, member)
                    if (visible or failed) and (activity := worker_activity_in(
                        db, worker, member.get("draft_check"), only_terminal_diagnostic=failed,
                    )):
                        if historical or failed:
                            activity["historical"] = True
                        result["workers"][ordinal] = activity
                    if writer and not (activity and activity["phase"] == "prior_generation"):
                        if activity:
                            turn, through = activity["turn_id"], activity["through_seq"]
                        elif latest := latest_worker_turn(db, worker):
                            turn, through = latest["id"], latest["tail"]
                        else:
                            turn, through = None, 0
                        if through:
                            receipts = _writer_receipt_counts(db, turn, through)
                            result.setdefault("writer_receipts", {})[ordinal] = receipts
                            if activity:
                                activity["writer_receipts"] = receipts
            if coverage := _worker_read_coverage(db, member, worker, activity, active=active and not historical):
                result.setdefault("read_coverage", {})[ordinal] = coverage
            if findings := _worker_finding_progress(db, member, worker):
                result.setdefault("finding_progress", {})[ordinal] = findings
    result["coordinator_active"] = active and coordinator.claimed()
    if not result["coordinator_active"]:
        for coverage in result.get("read_coverage", {}).values():
            coverage["awaiting_confirmation"] = 0
    if not result["coordinator_active"] and result["workers"]:
        result["observation"] = "historical"
    return result


def swarm_watch_snapshot(journal, workspace, batch, members=()):
    from wairu.sessions.swarm_view import BETWEEN_PROVIDER_SLOTS, _provider_activity

    roster = read_swarm(journal, workspace, batch)
    if any(not 1 <= ordinal <= len(roster["members"]) for ordinal in members):
        raise ValueError("Choose worker ordinals from this swarm")
    activity = observe_swarm_workers(journal, workspace, roster, members=members)
    live = activity["coordinator_active"] and activity["observation"] == "observed"
    routing = _provider_activity(roster, time()) if live else {}
    peer_waits = {wait["member"]: wait for route in roster.get("routes", ())
                  for wait in route.get("peer_budget_waiters", ())} if routing else {}
    rows = []
    for member in roster["members"]:
        ordinal = member["ordinal"]
        if members and ordinal not in members:
            continue
        row = {"member": ordinal, "generation": member.get("generation", 1), "state": member["state"]}
        if member.get("retained_completion"):
            row["retained_completion"] = True
        if wait := member.get("budget_wait"):
            row["budget_wait"] = wait
        if (member.get("result") or {}).get("output_truncated") is True:
            row["output_truncated"] = True
        if member.get("dispatch_state") == SAVED_CAPACITY_REQUEST and (
            (member.get("result") or {}).get("timed_out") is True
            or (member["state"] == "started" and roster["state"] == "timed_out" and row["generation"] == roster["generation"])
        ):
            row["deadline_scope"] = "route_queue"
        if "stop_requested_at" in member:
            row["stop_requested_at"] = member["stop_requested_at"]
        if data := activity["workers"].get(ordinal):
            row["activity"] = data
        if coverage := activity.get("read_coverage", {}).get(ordinal):
            row["read_coverage"] = coverage
        if findings := activity.get("finding_progress", {}).get(ordinal):
            row["finding_progress"] = findings
        if receipts := activity.get("writer_receipts", {}).get(ordinal):
            row["writer_receipts"] = receipts
        if live and row["generation"] == roster["generation"]:
            if ordinal in routing:
                phase, detail = routing[ordinal]
                if phase != "waiting for budget" or member["state"] == "started":
                    row["scheduling"] = {"state": phase, "detail": detail}
                    if phase == "waiting for budget":
                        row["peer_budget_wait"] = peer_waits[ordinal]
            elif (roster.get("dispatch_control") and member["state"] == "started"
                  and not member.get("retained_completion") and not member.get("result_settlement_pending")):
                row["scheduling"] = {"state": BETWEEN_PROVIDER_SLOTS, "detail": "no route ticket observed"}
        rows.append(row)
    return {"schema": "wairu.swarm.watch.v1", "batch_id": batch, "generation": roster["generation"],
            "through_seq": roster["through_seq"], "state": roster["state"], "members": rows,
            "coordinator_active": activity["coordinator_active"], "observation": activity["observation"],
            **({"nested_read_targets": roster["nested_read_targets"]} if "nested_read_targets" in roster else {})}


def _wait_for_batch(journal, workspace, batch, seconds):
    deadline = monotonic() + seconds
    while True:
        try:
            with journal.transaction() as db:
                if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category='swarm'",
                              (batch, workspace)).fetchone():
                    return
        except (FileNotFoundError, UninitializedJournal):
            pass
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise ValueError("Timed out waiting for this swarm to be admitted in the workspace.")
        sleep(min(0.2, remaining))


def watch_swarm(journal, workspace, batch, emit, *, members=(), once=False, recorded_captures=False, wait_for_start=None):
    if wait_for_start is not None:
        _wait_for_batch(journal, workspace, batch, wait_for_start)
    previous = None
    trace_watch = None
    if recorded_captures:
        from wairu.sessions.swarm_trace_watch import SwarmTraceWatch

        def emit_trace(record):
            emit({"schema": "wairu.swarm.watch.v1", "batch_id": batch, **record})

        trace_watch = SwarmTraceWatch(journal, workspace, batch, members, emit_trace)
    while True:
        snapshot = swarm_watch_snapshot(journal, workspace, batch, members)
        if snapshot != previous:
            emit(snapshot)
        terminal = snapshot["state"] != "open" and snapshot["observation"] != "roster_advanced"
        trace_active = trace_watch and trace_watch.poll(drain=once or terminal)
        if once or (terminal and not trace_active):
            return
        previous = snapshot
        sleep(1)


def _format_proposal_rejection(rejection):
    code = rejection.get("code", rejection["reason"])
    if code == "output_limit":
        return "tool proposal reached its output limit"
    label = proposal_rejection_label(code)
    return f"{rejection['tool']} · {label}" if "tool" in rejection else label


def format_worker_activity(row):
    context_stop = row.get("context_retry_stop")
    phase = "context retry stopped" if context_stop else _PHASES[row["phase"]]
    if row["phase"] == "model_request":
        observed = row.get("provider_phase")
        if row.get("stream_drain") or observed == "schedule_releasing" or row.get("provider_outcome") == "returned":
            phase = "settling provider call"
        elif row.get("exchange") and row.get("http_outcome") == "unconfirmed":
            phase = "HTTP exchange observed"
        elif row.get("exchange"):
            phase = "HTTP exchange ended"
        elif observed == "resolved":
            phase = "route resolved, awaiting dispatch evidence"
    if check := row.get("draft_check"):
        label = "Baseline check" if check["scope"] == "base" else "Draft check"
        details = [f"{label} {check['check']}", check["state"].replace("_", " ")]
        if (duration := check["timing"].get("duration_ms")) is not None:
            details.append(f"{duration / 1000:.2f} s")
        if generation := check.get("generation"):
            details.append(f"check generation {generation}")
        if count := check.get("source_excerpt_count"):
            details.append(f"source excerpts {count}")
        if receipts := row.get("writer_receipts"):
            details.append(_writer_receipt_summary(receipts))
        return phase, " · ".join(details)
    details = [f"{phase[:1].upper()}{phase[1:]} · journal #{row['at']}"]
    if stall := row.get("tool_stall"):
        details = [f"Tool loop stopped at journal #{stall['at']}", stall["reason"].replace("_", " ")]
    elif row.get("tool_stall_unavailable"):
        details.append("Tool stall receipt unavailable")
    if proposal := row.get("tool_rejection"):
        details = [f"Rejected tool proposal at journal #{proposal['proposal_at']}", _format_proposal_rejection(proposal)]
        if row.get("turn_stopped"):
            details.append(f"turn closed at journal #{row['at']}")
        elif proposal["repair"]:
            details.append("correction requested")
    if retry := row.get("context_retry_sequence"):
        details.append(f"context retry #{retry}")
    if row["phase"] == "context_recovery":
        if context_stop:
            if context_stop["code"] != "unspecified" or context_stop["request_not_sent"]:
                details.append(format_context_retry_stop(context_stop))
            if rejection := row.get("context_rejection_sequence"):
                details.append(f"context rejection #{rejection}")
        if count := row.get("counted_input_tokens"):
            details.append(f"{count:,} provider-counted input tokens rejected")
        elif estimate := row.get("input_tokens"):
            details.append(f"{estimate:,} estimated input tokens rejected")
        if size := row.get("input_bytes"):
            details.append(f"{size:,} native input bytes")
        if api := native_context_api_label(row.get("context_api")):
            details.append(api)
        if "input_limit" in row:
            limit_label = "input token allowance · generation not sent" if count else "estimated token limit · before send"
            details.append(f"{row['input_limit']:,} {limit_label}")
        if limit := row.get("context_window"):
            details.append(f"{limit:,} token window")
    if row["phase"] == "model_request":
        if route := ":".join(part for key in ("instance", "model") if (part := row.get(key))):
            details.append(route)
        if "streaming" in row:
            details.append("streaming" if row["streaming"] else "buffered")
        if observed := row.get("provider_phase"):
            details.append(format_provider_phase(observed))
        if accounting := row.get("openrouter_native_reply"):
            details.append(format_openrouter_reply_state(accounting))
        elif row.get("card_native_reply"):
            details.append("verified reply retained for settlement")
        if (outcome := row.get("provider_outcome")) and outcome != "unconfirmed":
            details.append(f"route {outcome.replace('_', ' ')}")
        details.extend(format_dispatch_timing(row.get("dispatch_timing")))
        details.extend(format_client_timing(row))
        details.extend(format_stream_activity(row.get("stream_activity")))
        if context := row.get("prepared_context"):
            details.extend(format_prepared_context(context))
        if change := format_prepared_change(row.get("context_change")):
            details.append(change)
        if exchange := row.get("exchange"):
            details.append(f"exchange {exchange}")
        if code := row.get("status_code"):
            details.append(f"HTTP {code}")
        if code := row.get("stream_error_code"):
            details.append(f"stream error {code}")
        details.extend(format_wire_transfer(row.get("http_transfer"), outcome=row.get("http_outcome")))
        if (visible := row.get("first_visible_ms")) is not None:
            details.append(f"first text {visible:,} ms")
        if rejection := row.get("previous_tool_rejection"):
            if rejection["repair"]:
                details.append("inline correction admitted")
            details.append(f"{_format_proposal_rejection(rejection)} at journal #{rejection['proposal_at']}")
    elif "calls" in row:
        details.append(f"{row['settled']}/{row['calls']} tools settled")
        counts = Counter((call["tool"], call["stage"]) for call in row["pending"])
        details.extend(f"{count} {tool} {stage.replace('_', ' ')}" for (tool, stage), count in counts.items())
        if (remaining := row["pending_total"] - len(row["pending"])):
            details.append(f"{remaining} more pending")
        details.extend(_tool_result_label(result) for result in row.get("saved_results", ())
                       if result.get("state") not in (None, "succeeded", "reused"))
    if previous := row.get("previous_tool_group"):
        details.append(f"{previous['settled']}/{previous['calls']} preceding tool results recorded")
        details.extend(_tool_result_label(result) for result in previous["saved_results"])
        if previous["settled"] > len(previous["saved_results"]):
            details.extend(f"{count} {state}" for state, count in previous.get("outcomes", {}).items())
    else:
        details.extend(f"{count} {state}" for state, count in row.get("outcomes", {}).items())
    if receipts := row.get("writer_receipts"):
        details.append(_writer_receipt_summary(receipts))
    return phase, " · ".join(details)


def _tool_result_label(result):
    label = f"{result['tool']} result #{result['at']}"
    return f"{label} {state}" if (state := result.get("state")) else label


def _writer_receipt_summary(receipts):
    return (f"Writer turn · requests {receipts['requests']} · "
            f"read receipts {receipts['reads']} · edit receipts {receipts['edits']}")


def format_read_coverage(coverage):
    label = f"Required reads {coverage['confirmed']}/{coverage['total']} confirmed"
    if waiting := coverage["awaiting_confirmation"]:
        label += f" · {waiting} awaiting confirmation"
    if coverage["sealed"]:
        label += " · sealed"
    return label


def format_finding_progress(progress):
    if progress["state"] == "pending":
        return f"Findings awaiting checks · {progress['required']} required"
    label = "Last checked findings" if progress["state"] == "last_checked" else "Findings"
    counts = f"{progress['verified']}/{progress['required']} verified · {progress['cited']} cited"
    if expanded := progress.get("expanded_citations"):
        counts += f" · {expanded} expanded"
    issues = [f"{count} {code.replace('_', ' ')}" for code, count in progress["issue_counts"].items()]
    return " · ".join([f"{label} {counts}", *issues])


def format_swarm_watch(snapshot):
    from wairu.sessions.swarm_view import provider_scheduling_label

    coordinator = "coordinator active" if snapshot["coordinator_active"] else "coordinator idle"
    lines = [f"Swarm {snapshot['batch_id'][:8]} · generation {snapshot['generation']} · "
             f"{snapshot['state']} · {coordinator} · through #{snapshot['through_seq']}"]
    if snapshot["observation"] == "roster_advanced":
        lines.append("Roster advanced during the observation")
    if targets := snapshot.get("nested_read_targets"):
        lines.extend(format_nested_read_targets(targets))
    for member in snapshot["members"]:
        waiting = member.get("budget_wait")
        state = "waiting for budget" if waiting else member["state"]
        label = f"  Member {member['member']} · g{member['generation']} · {state}"
        if member.get("output_truncated"):
            label += " · output limit reached"
        if member.get("deadline_scope") == "route_queue":
            label += " · timed out in the route queue before dispatch"
        if coverage := member.get("read_coverage"):
            label += " · " + format_read_coverage(coverage)
        if findings := member.get("finding_progress"):
            label += " · " + format_finding_progress(findings)
        if member.get("retained_completion"):
            label += " · result saved, awaiting publication"
        elif (member["state"] == "started" and not snapshot["coordinator_active"]
              and not (waiting or member.get("deadline_scope"))):
            label += " · result unconfirmed"
        if "stop_requested_at" in member:
            requested = datetime.fromtimestamp(member["stop_requested_at"], timezone.utc).isoformat(timespec="milliseconds")
            label += f" · stop requested at {requested}"
        if scheduled := member.get("scheduling"):
            label += f" · {provider_scheduling_label(scheduled['state'])} · {scheduled['detail']}"
        if row := member.get("activity"):
            _, detail = format_worker_activity(row)
            last_observed = row.get("historical") or not snapshot["coordinator_active"]
            label += " · " + ("Last observed · " if last_observed else "") + detail
        elif receipts := member.get("writer_receipts"):
            label += " · " + _writer_receipt_summary(receipts)
        lines.append(label)
        if waiting:
            lines.append(f"    Request #{waiting['attempt_sequence']} · {format_budget_denial(waiting['denial'])}")
    return plain_output("\n".join(lines))
