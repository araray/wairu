"""Inspect the roster and worker turn receipts from one local journal snapshot."""

from __future__ import annotations

import json
import re
import shlex
import sqlite3
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from uuid import UUID

from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
from wairu.sessions.journal import JournalWriter, SessionJournal, UninitializedJournal, contract_digest, default_journal
from wairu.sessions.recorded_provider import provider_outcomes_for_turn_in, provider_summary
from wairu.sessions.saved_text_reads import SAVED_TEXT_READ_TOOL, inherited_saved_text_roster
from wairu.sessions.spending import format_usd
from wairu.sessions.swarm_continuations import continuation_records
from wairu.sessions.swarm_control import member_stops_in
from wairu.sessions.swarm_history_inputs import inspect_copied_inputs, inspect_handoff_inputs
from wairu.sessions.swarm_member_limits import check_member_timeout
from wairu.sessions.swarm_nested import nested_child_in, nested_parent_start
from wairu.sessions.swarm_parent import coding_parent_start, darwin_parent_start, workflow_parent_start
from wairu.sessions.swarm_retry import validate_unknown_retry_members, worker_retry_timeout
from wairu.sessions.swarm_roles import manifest_roles
from wairu.sessions.swarm_routes import manifest_routes
from wairu.sessions.swarm_streams import (
    GUARDED_PEER_EFFECTS,
    GUARDED_WAKE_INPUTS,
    GUARDED_WORKER_INPUTS,
    GUARDED_WORKER_TRANSPORT,
    OPERATOR_WORKER_STREAM,
    RecordedWorker,
)
from wairu.sessions.swarm_findings import finding_counts, member_finding_policy, valid_finding_report
from wairu.sessions.swarm_submissions import admitted_draft_check, operator_admission
from wairu.sessions.swarm_worktrees import (
    WorkerCheckout,
    member_worktrees,
    recorded_worktree_restart,
    required_edit_baseline,
    required_edit_members,
)
from wairu.sessions.tool_inventory_receipts import (
    TOOL_OUTPUT_PAGE,
    ToolReceiptNotFound,
    _event_body,
    read_tool_receipt_in,
    verified_research_findings_in,
)
from wairu.sessions.tool_outcomes import output_limited_answer
from wairu.sessions.trace_timeline import (
    format_timeline_capture,
    format_timeline_entry,
    project_coding_timeline,
    project_timeline_capture,
    read_timeline_capture,
    timeline_sequences,
)
from wairu.sessions.trace_worker_inputs import (
    MAX_FEEDBACK,
    format_worker_inbox_delivery,
    worker_history_positions,
    worker_input_origin,
)
from wairu.sessions.trace_worker_handoff import prepared_handoff_sources, saved_numbered_quote_sources
from wairu.sessions.worktrees import UNCHECKED_REPAIR

_BATCH_LABELS = {
    "batch.opened": "Roster admitted",
    "batch.resumed": "Selected assignments resumed",
    "member.started": "Member started",
    "member.result": "Member result recorded",
    "batch.closed": "Generation closed",
}
_BATCH_OUTCOMES = {"completed", "partial", "timed_out", "cancelled", "failed"}
_WORKER_SPEND_STOPS = {
    "worker_cost_limit": "Observed worker spending threshold reached",
    "worker_cost_unavailable": "Worker fee and estimate unavailable",
}


def _batch_timeline(rows, opening, batch):
    size = len(opening["items"])
    generation = 1
    admitted = dict.fromkeys(range(1, size + 1), 1)
    writer_origins = {}
    results, starts = {}, {}
    entries = []
    for row in rows:
        sequence, kind, body = row["seq"], row["kind"], row["body"]
        if kind not in _BATCH_LABELS:
            raise ValueError("Unknown swarm timeline receipt")
        if kind == "batch.resumed":
            generation += 1
        if body.get("generation", generation) != generation:
            raise ValueError("Swarm timeline receipt has a different generation")
        entry = {"sequence": sequence, "kind": kind, "generation": generation}
        if kind in ("batch.opened", "batch.resumed") and "member_timeout_seconds" in body:
            check_member_timeout(body["member_timeout_seconds"])
            entry["member_timeout_seconds"] = body["member_timeout_seconds"]
        if kind == "batch.opened":
            entry["roster_size"] = size
        elif kind == "batch.resumed":
            ordinals = body.get("ordinals")
            if (not isinstance(ordinals, list) or not ordinals
                or any(type(ordinal) is not int or ordinal not in admitted for ordinal in ordinals)
                or len(set(ordinals)) != len(ordinals)):
                raise ValueError("Invalid resumed swarm roster")
            entry.update(selected_members=ordinals, retry_unknown=body.get("retry_unknown") is True,
                         restart=body.get("restart") is True)
            if allowed := validate_unknown_retry_members(body, opening):
                entry["retry_unknown_members"] = allowed
            if timeout := worker_retry_timeout(body, opening):
                entry["retry_read_timeout"] = timeout
            if "restart_members" in body or "worktree_restart" in body:
                from wairu.sessions.swarm_retry import resumed_fresh_members

                checkpoint = opening.get("worker_checkpoint", {})
                entry["restart_members"] = sorted(resumed_fresh_members(
                    body, checkpoint.get("version"), guarded=opening.get("worker_transport") == GUARDED_WORKER_TRANSPORT,
                ))
                if restart := recorded_worktree_restart(opening, body, member_worktrees(opening)):
                    entry["worktree_restart"] = {**restart, "origin": generation}
                    writer_origins[restart["member"]] = generation
            if "owner_recovery" in body:
                from wairu.sessions.swarm_retry import validate_owner_recovery

                validate_owner_recovery(body, opening)
                entry["owner_recovery"] = True
            for ordinal in ordinals:
                admitted[ordinal] = generation
                results.pop(ordinal, None)
            entry["retained_results"] = [
                {"member": ordinal, "generation": result["generation"], "sequence": result["sequence"]}
                for ordinal, result in sorted(results.items())
            ]
        elif kind in ("member.started", "member.result"):
            ordinal = body.get("ordinal")
            if type(ordinal) is not int or admitted.get(ordinal) != generation:
                raise ValueError("Swarm member receipt is outside the admitted roster")
            entry["member"] = ordinal
            if kind == "member.started":
                writer_origin = writer_origins.get(ordinal)
                if writer_origin is not None and body.get("stream_origin") != writer_origin:
                    raise ValueError("The managed writer started outside its restarted origin")
                if "deadline" in body:
                    deadline = body["deadline"]
                    if type(deadline) not in (int, float) or not 0 < deadline < 253402300800:
                        raise ValueError("Invalid recorded reviewer deadline")
                    entry["deadline"] = deadline
                if "stream_origin" in body:
                    origin = body["stream_origin"]
                    if (
                        type(origin) is not int or not 1 <= origin <= generation
                        or (origin != generation and origin != writer_origin
                            and starts.get((ordinal, origin), {}).get("origin") != origin)
                    ):
                        raise ValueError("Invalid recorded worker origin")
                    entry["origin"] = origin
                starts[ordinal, generation] = entry
            else:
                if start := starts.get((ordinal, generation)):
                    entry["start_sequence"] = start["sequence"]
                result = body["result"]
                entry["outcome"] = (
                    "cancelled" if result.get("cancelled") else "completed" if result["ok"] else "failed"
                )
                if entry["outcome"] == "failed" and result.get("timed_out") is True:
                    entry["outcome"] = "timed_out"
                if entry["outcome"] == "failed" and isinstance(error := result.get("error"), str):
                    reason, colon, _ = error.partition(": ")
                    if colon and reason in _WORKER_SPEND_STOPS:
                        entry["spend_stop"] = reason
                if "recovered_context_stop" in body:
                    recovered = body["recovered_context_stop"]
                    if (not isinstance(recovered, dict) or recovered.keys() != {"turn_id", "sequence"}
                            or not isinstance(stream := recovered["turn_id"], str) or UUID(stream).hex != stream
                            or type(recovered["sequence"]) is not int or recovered["sequence"] <= 1
                            or entry["outcome"] != "failed" or result.get("recovery_state") != "context_recovery_stopped"):
                        raise ValueError("Invalid recovered Swarm context stop")
                    entry["recovered_context_stop"] = recovered
                if "retained_completion" in body:
                    pin = body["retained_completion"]
                    if (not isinstance(pin, dict) or pin.keys() != {"start_sequence", "settled_from"}
                            or entry.get("start_sequence") != pin["start_sequence"] or not start or "origin" not in start
                            or type(pin["settled_from"]) is not int or not start["sequence"] <= pin["settled_from"] < sequence
                            or entry["outcome"] != "completed" or result.get("recovery_state")):
                        raise ValueError("Invalid recovered Swarm completion")
                    entry["retained_completion"] = pin
                if "withheld_completion" in body:
                    pin = body["withheld_completion"]
                    if (not isinstance(pin, dict)
                            or set(pin) - {"worker_close"} != {"start_sequence", "reviewed_at", "source_sha256", "verification_run"}
                            or not start or start.get("origin") is None or pin["start_sequence"] != start["sequence"]
                            or type(pin["reviewed_at"]) is not int or pin["reviewed_at"] != sequence - 1
                            or not isinstance(pin["source_sha256"], str)
                            or not re.fullmatch(r"[0-9a-f]{64}", pin["source_sha256"])
                            or not isinstance(pin["verification_run"], str)
                            or not re.fullmatch(r"[0-9a-f]{32}", pin["verification_run"])
                            or result.get("state") != "withheld" or result.get("cancelled") is not True
                            or result.get("ok") is not False or "retained_completion" in body):
                        raise ValueError("Invalid withheld Swarm completion")
                    if "worker_close" in pin:
                        close = pin["worker_close"]
                        if (not isinstance(close, dict) or close.keys() != {"turn_id", "sequence"}
                                or not isinstance(turn_id := close["turn_id"], str) or UUID(turn_id).hex != turn_id
                                or type(close["sequence"]) is not int or close["sequence"] <= 1):
                            raise ValueError("Invalid withheld worker turn reference")
                    entry["withheld_completion"] = pin
                results[ordinal] = entry
        elif kind == "batch.closed":
            if body.get("state") in _BATCH_OUTCOMES:
                entry["outcome"] = body["state"]
            if "settled_from" in body:
                cursor = body["settled_from"]
                if type(cursor) is not int or not 0 < cursor < sequence or entry.get("outcome") not in {"completed", "partial"}:
                    raise ValueError("Invalid offline Swarm settlement cursor")
                if entry["outcome"] == "completed" and not any(
                    result["generation"] == generation and result.get("retained_completion", {}).get("settled_from") == cursor
                    for result in results.values()
                ):
                    raise ValueError("Completed offline settlement lacks its retained worker result")
                entry["settled_from"] = cursor
            if body.get("coding_result") is not None:
                result = body["coding_result"]
                if (not isinstance(result, dict) or result.get("generation") != generation
                    or result.get("batch_id") != batch or type(result.get("ok")) is not bool):
                    raise ValueError("Invalid sealed swarm generation")
                entry["parent_result_sealed"] = True
            if "parent_sealed_from" in body:
                cursor = body["parent_sealed_from"]
                if (type(cursor) is not int or not 0 < cursor < sequence or not opening.get("parent_effect")
                        or not entry.get("parent_result_sealed") or "settled_from" in body
                        or entry.get("outcome") not in {"completed", "partial"}):
                    raise ValueError("Invalid offline Swarm parent seal cursor")
                entry["parent_sealed_from"] = cursor
        entries.append(entry)
    return entries, starts


def swarm_worker_turns(journal, db, receipt, manifest, starts, member, captures, *, turn_id=None, before_event=None):
    """Resolve worker streams against their original admitted batch positions."""
    from wairu.sessions.swarm_darwin import member_engine
    from wairu.sessions.swarm_memory import member_memory
    from wairu.sessions.tower_surveys import worker_context

    size = len(manifest["items"])
    routes = manifest_routes(manifest) or [None] * size
    worktrees = member_worktrees(manifest) or [None] * size
    sources = continuation_records(manifest)
    roles = manifest_roles(manifest) or [None] * size
    started_origins = {(ordinal, entry["origin"]) for (ordinal, _), entry in starts.items() if "origin" in entry}
    turns = []
    for row in db.execute(
        """SELECT s.id, e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
           WHERE s.workspace=? AND s.category='swarm-turn' AND s.parent=? AND e.kind='turn.opened'
             AND json_extract(e.body,'$.worker.batch')=?
             AND (? IS NULL OR json_extract(e.body,'$.worker.member')=?)
             AND (? IS NULL OR s.id=?) AND (? IS NULL OR e.rowid<?)""",
        (receipt.workspace, receipt.parent, receipt.id, member, member, turn_id, turn_id, before_event, before_event),
    ):
        opening = json.loads(row["body"])
        binding = opening["worker"]
        ordinal, origin, iteration = (binding.get(key) for key in ("member", "origin", "iteration"))
        if (
            not all(type(value) is int for value in (ordinal, origin, iteration))
            or iteration < 0 or not 1 <= ordinal <= size
            or (ordinal, origin) not in started_origins
        ):
            raise ValueError("Worker turn has no matching swarm admission")
        forked = ordinal <= len(sources) if sources else bool(manifest.get("fork"))
        worker = RecordedWorker(
            journal, receipt.workspace, receipt.parent, receipt.id, ordinal, origin, origin,
            manifest.get("budget_id"), routes[ordinal - 1], forked=forked,
            wake_inputs=manifest.get("guarded_wake_inputs") == GUARDED_WAKE_INPUTS,
            task_board=manifest.get("task_board"),
            tower_context=worker_context(manifest.get("operator_submission", {}).get("tower"), ordinal),
            required_reads=tuple(manifest["member_required_reads"][ordinal - 1]) if "member_required_reads" in manifest else (),
            finding_policy=member_finding_policy(manifest, ordinal),
            native_stream=manifest.get("worker_checkpoint", {}).get("transport") == OPERATOR_WORKER_STREAM,
            engine=member_engine(manifest, ordinal),
        )
        worktree = worktrees[ordinal - 1]
        if (
            row["id"] != worker.turn_id(iteration) or opening.get("llmcore_session_id") != worker.session
            or opening.get("budget_id") != worker.budget or binding != worker.turn_identity(iteration, worktree)
            or opening.get("compaction") != (
                None if worker.engine else (manifest.get("worker_compaction") or {}).get("policy")
            )
        ):
            raise ValueError("Worker turn differs from its recorded identity")
        trace_inputs = worker_input_origin(
            manifest, opening, roles[ordinal - 1], sources[ordinal - 1] if ordinal <= len(sources) else None,
        ) if row["id"] in captures else None
        if trace_inputs is not None and (memory := member_memory(manifest, ordinal)) is not None:
            trace_inputs["private_memory_count"] = len(memory["pins"])
        turns.append((ordinal, origin, iteration, row["id"], trace_inputs, worker))
    return sorted(turns, key=lambda turn: turn[:4])


def _worker_events(journal, db, receipt, manifest, starts, member, captures):
    events, summaries = [], []
    worktrees = member_worktrees(manifest) or [None] * len(manifest["items"])
    for ordinal, origin, iteration, stream, trace_inputs, worker in swarm_worker_turns(
        journal, db, receipt, manifest, starts, member, captures,
    ):
        selected = captures.pop(stream, ())
        prefix = trace_inputs.get("prefix") if trace_inputs else None
        if prefix and prefix["source"] == "continued_worker" and any(
            mark.get("worker_input_basis", {}).get("history_positions") for _, _, marks in selected for mark in marks
        ):
            try:
                copied = inspect_copied_inputs(db, worker, manifest, worker_history_positions(prefix["messages"]))
            except (KeyError, TypeError, ValueError, sqlite3.Error):
                copied = {"entries": [], "unavailable": True}
            if copied is not None:
                trace_inputs["copied_inputs"] = copied
        needed = set().union(*(timeline_sequences(marks) for _, _, marks in selected))
        rows = journal.replay_in(db, receipt.workspace, "swarm-turn", stream)
        worker_turn = worker.turn(iteration)
        entries, receipts, tail, verified_worker = _project_worker(rows, starts, needed, db, receipt, worker_turn, manifest)
        if (opening := entries.get(1)) and (copied := _copied_opening_inputs(db, worker, manifest, iteration)) is not None:
            opening["copied_inputs"] = copied
        root = Path(worktrees[ordinal - 1]["path"] if worktrees[ordinal - 1] else receipt.workspace)
        quotes = saved_numbered_quote_sources(verified_worker, root) if selected and verified_worker is not None else None
        saved_sources = {span["saved_text"]["receipt"]: span for _, span in quotes.values()} if quotes else None
        sources = partial(prepared_handoff_sources, db, worker, root, receipts, cache={}, turn_id=stream, saved_quotes=quotes)
        for number, report, marks in selected:
            scope = report["worker"]
            start = starts.get((ordinal, scope["generation"]), {})
            if (
                (scope["member"], scope["origin"], scope["iteration"]) != (ordinal, origin, iteration)
                or start.get("origin") != origin or scope["after"] > tail
            ):
                raise ValueError("Worker capture differs from the admitted turn or generation")
            summary = project_timeline_capture(
                number, report, marks, entries, receipts, input_origin=trace_inputs,
                source_root=root, handoff_sources=sources, saved_sources=saved_sources,
            )
            summaries.append({**summary, "worker": scope, "batch_start_sequence": start["sequence"]})
        events.extend({**entry, "member": ordinal, "origin": origin, "iteration": iteration, "turn_id": stream}
                      for entry in entries.values())
    if captures:
        raise ValueError("Worker capture has no matching turn in this swarm selection")
    return events, sorted(summaries, key=lambda summary: summary["number"])


def _request_admission(starts, worker, body):
    generation = body.get("worker_generation")
    start = starts.get((worker.member, generation), {}) if type(generation) is int else {}
    if start.get("origin") != worker.origin:
        raise ValueError("Worker request is outside its admitted generation")
    return start


def replay_worker_turn(worker, iteration, manifest, generation):
    """Restore the recorded worker policy for a journal read without opening its checkout."""
    from wairu.sessions.deferred_tools import member_tool_schema
    from wairu.sessions.swarm_memory import member_memory
    from wairu.sessions.swarm_required_paths import assigned_required_paths, retained_path_edits

    worktrees = member_worktrees(manifest)
    binding = worktrees[worker.member - 1] if worktrees else None
    roles = manifest_roles(manifest)
    role = roles[worker.member - 1] if roles else None
    parent = manifest.get("parent_effect") or {}
    edit_required = worker.member in required_edit_members(manifest)
    checkout = WorkerCheckout(
        None, binding, edit_baseline=required_edit_baseline(manifest, worker.member, binding),
        required_edit_paths=assigned_required_paths(manifest, worker.member),
        retained_edits=retained_path_edits(manifest, worker.member),
    ) if binding else None
    return replace(
        worker, generation=generation, checkout=checkout,
        draft_check=admitted_draft_check(manifest, worker.member),
        continued_draft_check=str(worker.member) in manifest.get("continued_draft_checks", {}),
        required_edit_retry_turns=manifest.get("required_edit_retry_turns", 0) if edit_required else 0,
        required_edit_read_limit_turns=manifest.get("required_edit_read_limit_turns", 0) if edit_required else 0,
        required_edit_count_uncapped_turns=manifest.get("required_edit_count_uncapped_turns", False) and edit_required,
        required_edit_focus_read_rounds=manifest.get("required_edit_focus_read_rounds") if edit_required else None,
        steering=manifest.get("guarded_inputs") == GUARDED_WORKER_INPUTS or bool(
            manifest.get("worker_checkpoint") and manifest.get("steering") == 1
        ),
        peer_effects=manifest.get("guarded_peer_effects") == GUARDED_PEER_EFFECTS,
        compaction=None if worker.engine else manifest.get("worker_compaction"),
        nested_reviewers=manifest.get("nested_reviewers"),
        nested_read_policy=manifest.get("nested_read_policy"),
        nested_findings_policy=manifest.get("nested_findings_policy"),
        nested_depth=manifest.get("nested_depth"), nested_parent=parent if "root_batch" in parent else None,
        nested_compaction=manifest.get("nested_compaction"), nested_peers=manifest.get("nested_peers"),
        nested_peer_group=manifest.get("nested_peer_group"), nested_peer_wakes=manifest.get("nested_peer_wakes"),
        role_reader_tools=tuple(role["reader_tools"]) if role and "reader_tools" in role else None,
        owner_memory=member_memory(manifest, worker.member), generation_budget=manifest.get("worker_generation_budget"),
        memory_absence_notice=manifest.get("memory_absence_notice"),
        tool_schema=member_tool_schema(manifest["worker_tool_schema"], worker.member) if "worker_tool_schema" in manifest else None,
    ).turn(iteration)


def resolve_worker_tool_turn_in(journal, db, workspace, batch, turn_id, *, member=None, research_conversation=None):
    owner = swarm_reader(journal, db, workspace, batch)
    _, manifest, _, starts = swarm_batch_events(db, owner, member)
    if research_conversation is not None:
        from wairu.sessions.swarm_parent import require_foreground_swarm

        require_foreground_swarm(db, owner, manifest, research_conversation)
    turns = swarm_worker_turns(journal, db, owner, manifest, starts, member, {}, turn_id=turn_id)
    if not turns:
        raise ToolReceiptNotFound("No matching recorded worker turn in this swarm.")
    [(ordinal, origin, iteration, _, _, worker)] = turns
    generation = max(g for (m, g), start in starts.items() if m == ordinal and start.get("origin") == origin)
    return replay_worker_turn(worker, iteration, manifest, generation), starts


def require_worker_result_admission(db, turn, starts, sequence):
    for row in db.execute("SELECT body FROM events WHERE stream=? AND kind='attempt.started' AND seq<=?",
                          (turn.id, sequence)):
        _request_admission(starts, turn.worker, json.loads(row["body"]))


def read_swarm_tool_receipt(journal, workspace, batch, turn_id, sequence, *, output=False, offset=0, limit=TOOL_OUTPUT_PAGE):
    """Read a worker's exact native tool result in its original batch."""
    batch, turn_id = UUID(batch).hex, UUID(turn_id).hex
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            turn, starts = resolve_worker_tool_turn_in(journal, db, workspace, batch, turn_id)
            worker = turn.worker
            result = read_tool_receipt_in(db, turn, sequence, output=output, offset=offset, limit=limit,
                                          research_scope=batch)
            require_worker_result_admission(db, turn, starts, sequence)
            return {**result, "worker": {
                "batch": batch, "member": worker.member, "origin": worker.origin, "iteration": turn.iteration,
            }}
    except (FileNotFoundError, UninitializedJournal):
        raise ToolReceiptNotFound("No recorded swarm journal in this workspace.") from None


def read_swarm_research_findings(journal, workspace, batch, member=None, *, conversation=None):
    """Discover findings from an operator Swarm or the caller's foreground Swarm."""
    from wairu.sessions.council_research import operator_research_batch
    from wairu.sessions.swarm_parent import require_foreground_swarm

    batch = UUID(batch).hex
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            owner = swarm_reader(journal, db, workspace, batch)
            is_operator = operator_research_batch(db, workspace, batch)
            if not is_operator and conversation is None:
                raise ValueError("Select an operator Swarm in this workspace.")
            _, manifest, _, starts = swarm_batch_events(db, owner, member)
            scope = batch
            if not is_operator:
                require_foreground_swarm(db, owner, manifest, conversation)
                scope = f"session/{batch}"
            latest_generation = {
                (ordinal, start["origin"]): generation for (ordinal, generation), start in starts.items()
                if "origin" in start
            }
            observations = []
            for ordinal, origin, iteration, stream, _, worker in swarm_worker_turns(
                journal, db, owner, manifest, starts, member, {},
            ):
                turn = replay_worker_turn(worker, iteration, manifest, latest_generation[ordinal, origin])
                recorded = verified_research_findings_in(db, turn, scope)
                if recorded:
                    require_worker_result_admission(db, turn, starts, recorded[-1][1])
                for position, sequence, tool, reference in recorded:
                    observation = {"member": ordinal, "origin": origin, "iteration": iteration, "turn_id": stream,
                                   "receipt": sequence, "tool": tool, "claim_status": reference["claim_status"]}
                    if selector := reference.get("council_selector"):
                        observation["council_selector"] = selector
                    observations.append((position, reference["job_id"], reference["claim_id"], observation))
    except (FileNotFoundError, UninitializedJournal):
        raise ToolReceiptNotFound("No recorded swarm journal in this workspace.") from None
    findings = {}
    for _, job, claim, observation in sorted(observations, key=lambda item: item[0], reverse=True):
        findings.setdefault((job, claim), []).append(observation)
    return {"schema": "wairu.swarm.research_findings.v1", "batch_id": batch, "member": member, "findings": [
        {"job_id": job, "claim_id": claim, "observations": history}
        for (job, claim), history in findings.items()
    ]}


def format_swarm_research_findings(report):
    findings = report["findings"]
    lines = [f"Recorded research findings · {len(findings)} · batch {report['batch_id']}"]
    if report["member"] is not None:
        lines.append(f"Member {report['member']}")
    for finding in findings:
        lines.extend(("", f"Finding {finding['claim_id']} · job {finding['job_id']}"))
        for entry in finding["observations"]:
            status = entry["claim_status"].replace("_", " ")
            lines.append(f"  {status} · member {entry['member']} · {entry['tool']} · "
                         f"turn {entry['turn_id']} · receipt #{entry['receipt']}")
            if selector := entry.get("council_selector"):
                lines.append(f"    --cite-receipt {selector}")
    return "\n".join(lines)


def swarm_research_findings_command(arguments, *, conversation):
    usage = "Usage: /swarm research-findings BATCH [--member N] [--json]"
    fields = shlex.split(arguments)
    json_output = fields[-1:] == ["--json"]
    if json_output:
        fields.pop()
    if len(fields) == 1:
        member = None
    elif len(fields) == 3 and fields[1] == "--member" and fields[2].isascii() and fields[2].isdecimal():
        member = int(fields[2])
    else:
        raise ValueError(usage)
    report = read_swarm_research_findings(
        default_journal(), str(Path.cwd().resolve()), fields[0], member, conversation=conversation,
    )
    return json.dumps(report, indent=2) if json_output else format_swarm_research_findings(report)


def _project_worker(rows, starts, needed, db, owner, worker_turn, manifest):
    from wairu.sessions.swarm_darwin import (
        valid_darwin_budget, valid_darwin_context, valid_darwin_limit_reason, validate_argument_editor_opening,
    )
    from wairu.sessions.swarm_draft_checks import (
        base_check_at,
        draft_check_at,
        valid_draft_repair_pin,
    )
    from wairu.sessions.turn_usage import valid_model_usage
    from wairu.sessions.worktree_verifiers import _verifier_events

    turn = worker_turn.id
    worker = worker_turn.worker
    observed = {}
    children = {}
    archived = {}
    deliveries = {}
    draft_checks = {}
    draft_repairs = {}
    draft_completion_at = None
    limit_reasons = {}
    darwin_argument_stops = {}
    reverted_edits = []
    findings = {}
    finding_carry = None
    draft_source = admitted_draft_check(manifest, worker.member)
    phases = {}
    skipped = {}
    reused_reads = {}
    reopens_text = manifest.get("worker_compaction", {}).get("policy", {}).get("rolling_reopen_text_reads")
    previous_cut = None
    legacy_roster = False
    inherited_instructions = 0
    argument_editor = None

    def bound_rows():
        nonlocal previous_cut, legacy_roster, inherited_instructions, finding_carry, draft_completion_at, argument_editor
        for row in rows:
            if row["kind"] == "turn.opened" and "darwin_argument_editor" in row["body"]:
                generation = max(g for (ordinal, g), start in starts.items()
                                 if ordinal == worker.member and start["origin"] == worker.origin)
                replayed = replay_worker_turn(worker, worker_turn.iteration, manifest, generation)
                validate_argument_editor_opening(replayed, db, row["body"])
                argument_editor = {**row["body"]["darwin_argument_editor"],
                                   "source_turn": worker.turn_id(worker_turn.iteration - 1)}
            if row["kind"] == "turn.opened" and isinstance(selection := row["body"].get("inherited_operator_instructions"), list):
                inherited_instructions = len(selection)
            if row["kind"] == "turn.opened" and "finding_carry" in row["body"]:
                carry = row["body"]["finding_carry"]
                if not worker_turn._valid_finding_carry(carry):
                    raise ValueError("Invalid findings carry in the worker timeline")
                finding_carry = {"turn": carry["turn"], "sequence": carry["sequence"], "retained": len(carry["accepted"])}
            if reopens_text and row["kind"] == WORKER_COMPACTION_EVENT:
                legacy_roster = legacy_roster or inherited_saved_text_roster(previous_cut, row["body"]) is not None
                previous_cut = row["body"]
            if worker.engine is not None and row["kind"] in {"attempt.started", "attempt.settled"}:
                phases[row["seq"]] = row["body"]
            if row["kind"] == "tool.result" and (blocker := row["body"].get("darwin_blocked_by")):
                skipped[row["seq"]] = blocker
            if row["kind"] == "tool.result" and (reuse := row["body"].get("darwin_reused_read")):
                reused_reads[row["seq"]] = (reuse, row["body"]["result"]["success"])
            if row["kind"] == "attempt.started":
                observed[row["seq"]] = _request_admission(starts, worker, row["body"])
                if row["body"].get("guarded_input"):
                    try:
                        deliveries[row["seq"]] = worker_turn.trace_input_delivery(db, row["body"], limit=MAX_FEEDBACK)
                    except (AttributeError, KeyError, TypeError, ValueError, sqlite3.Error):
                        deliveries[row["seq"]] = {"status": "unavailable"}
            if row["kind"] == "effect.started" and (effect := (row["body"].get("proof") or {}).get("nested_review")):
                child = nested_child_in(db, owner, effect, member=worker.member, origin=worker.origin, turn=turn, start=row["seq"])
                if child:
                    children[row["seq"]] = child
            if draft_source and row["kind"] == "tool.result":
                body = row["body"]
                if check := draft_check_at(db, owner.workspace, turn, body["step"], body["result"]["call_id"], draft_source,
                                           timing=True):
                    draft_checks[row["seq"]] = check
            if draft_source and row["kind"] == "turn.closed" and (repair := row["body"].get("draft_repair")):
                if not valid_draft_repair_pin(repair, allow_timeout=True) or (check := draft_checks.get(repair["edit_receipt"])) is None:
                    raise ValueError("Draft repair has no matching edit in the worker timeline")
                if any(repair[key] != value for key, value in check.items() if key not in {"timing", "source_excerpt_count"}):
                    raise ValueError("Draft repair differs from the worker timeline's selected check")
                draft_repairs[row["seq"]] = (repair, row["body"].get("darwin_host_handoff"),
                                             row["body"].get("output_truncated"))
            if row["kind"] == "turn.closed" and (report := row["body"].get("finding_evidence")):
                if not worker.finding_policy or not valid_finding_report(report, worker.finding_policy, row["body"]["response"]):
                    raise ValueError("Invalid required findings in the worker timeline")
                findings[row["seq"]] = {
                    **finding_counts(report),
                    "issues": [{"id": item["id"], "issue": item["issue"]}
                               for item in report["findings"] if "issue" in item],
                    **({"finding_report_from_stop": True} if row["body"].get("finding_report_from_stop") is True else {}),
                    **({"finding_report_after_read_stall": row["body"]["finding_report_after_read_stall"]}
                       if "finding_report_after_read_stall" in row["body"] else {}),
                }
            if row["kind"] == "turn.closed" and row["body"].get("required_edit_reverted") is True:
                reverted_edits.append(row["seq"])
            if row["kind"] == "turn.closed" and "verified_draft_completion" in row["body"]:
                draft_completion_at = row["seq"]
            if (worker.engine is not None and row["kind"] == "turn.closed"
                    and valid_darwin_limit_reason(reason := row["body"].get("darwin_limit_reason"))):
                limit_reasons[row["seq"]] = reason
            if worker.engine is not None and row["kind"] == "turn.closed" and "darwin_argument_stop_at" in row["body"]:
                source = row["body"]["darwin_argument_stop_at"]
                if type(source) is not int or source >= row["seq"]:
                    raise ValueError("Invalid Darwin argument stop sequence in the timeline")
                rejection = phases.get(source, {}).get("darwin_reply", {}).get("proposal_rejection", {})
                if rejection.get("status") != "invalid_tool_arguments":
                    raise ValueError("Darwin argument stop is missing its rejected proposal in the timeline")
                darwin_argument_stops[row["seq"]] = source
            try:
                evidence = _handoff_evidence(db, worker, manifest, turn, row["kind"], row["body"])
            except (KeyError, TypeError, ValueError, sqlite3.Error):
                evidence = {"entries": [], "unavailable": True}
            if evidence is not None:
                archived[row["seq"]] = evidence
            yield row

    from wairu.sessions.swarm_index import INDEX_READER

    entries, receipts, tail = project_coding_timeline(bound_rows(), needed, extra_tool_labels=(INDEX_READER,))
    if inherited_instructions:
        entries[1]["inherited_operator_instruction_count"] = inherited_instructions
    if argument_editor:
        entries[1]["darwin_argument_editor"] = argument_editor
    for sequence, reason in limit_reasons.items():
        entries[sequence]["darwin_limit_reason"] = reason
    for sequence, source in darwin_argument_stops.items():
        entries[sequence]["darwin_argument_stop_at"] = source
    for sequence, body in phases.items():
        entry = entries[sequence]
        operation = body["darwin_input"]["operation"]
        entry["darwin_phase"] = operation
        if entry["kind"] == "attempt.started" and valid_darwin_context(context := body.get("darwin_context"), operation):
            entry["darwin_context"] = context
        if type(context_retry := body.get("darwin_context_retry")) is int and context_retry < sequence:
            rejected = entries.get(context_retry, {})
            if rejected.get("kind") == "attempt.context_rejected":
                entry["darwin_context_retry"] = context_retry
                prior = phases.get(rejected.get("original_attempt_sequence"), {})
                omitted = len(prior.get("observe_results", ())) - len(body.get("observe_results", ()))
                if omitted > 0:
                    entry["darwin_omitted_read_pairs"] = omitted
        if entry["kind"] == "attempt.started" and valid_darwin_budget(budget := body.get("darwin_budget")):
            entry["darwin_budget"] = budget
        if entry["kind"] == "attempt.started" and type(available := body.get("darwin_spend_available")) is int and available >= 0:
            entry["darwin_spend_available"] = available
        if entry["kind"] == "attempt.settled" and valid_model_usage(usage := body.get("model_usage")):
            entry["darwin_usage"] = {
                "source": usage["source"],
                **{key: usage["fields"][key] for key in ("prompt_tokens", "completion_tokens",
                                                        "cached_tokens", "cache_write_tokens", "reasoning_tokens")
                   if key in usage["fields"]},
            }
            entry["original_attempt_sequence"] = body["attempt_sequence"]
        if len(body.get("calls", ())) > 1:
            entry["darwin_native_calls"] = len(body["calls"])
        if reused := body.get("darwin_reply", {}).get("reused_call_ids"):
            entry["darwin_reused_calls"] = len(reused)
        if rejection := body.get("darwin_reply", {}).get("proposal_rejection"):
            entry["darwin_proposal_rejection"] = {
                **rejection, **({"issue": body["darwin_proposal_issue"]} if "darwin_proposal_issue" in body else {}),
            }
        if "darwin_repair_of" in body:
            entry["darwin_repair_of"] = body["darwin_repair_of"]
        if body.get("darwin_tool_limit"):
            entry["darwin_tool_limit"] = True
        if redirected := body.get("darwin_read_redirect"):
            entry["darwin_read_redirect"] = [
                {"receipt": receipt, "range": index} for receipt, index in redirected
            ]
        if context := body.get("darwin_redirect_context"):
            entry["darwin_redirect_context"] = context
        if source := body.get("darwin_edit_correction_source"):
            entry["darwin_edit_correction_source"] = source
        if tools := body.get("darwin_reserved_edit_tools"):
            entry["darwin_reserved_edit_tools"] = tools
        if group := body.get("darwin_read_group"):
            entry["darwin_read_group"] = {
                "calls": len(group), "ranges": sum(len(call["arguments"]["ranges"]) for call in group),
            }
        if evidence := body.get("darwin_edit_evidence"):
            entry["darwin_edit_evidence"] = {
                "content_sha256": evidence["content_sha256"],
                "files": len(evidence["files"]),
                "read_backs": sum("read" in file for file in evidence["files"]),
            }
        if revisions := body.get("darwin_revision_context"):
            entry["darwin_revision_context"] = {
                "files": len(revisions["files"]),
                "ranges": sum(len(file["reads"]) for file in revisions["files"]),
                "content_sha256": revisions["content_sha256"],
                **({"draft_check": revisions["draft_check"]} if "draft_check" in revisions else {}),
            }
            if repeat := revisions.get("repeated_read"):
                entry["darwin_revision_context"]["repeated_read"] = {
                    "receipt": repeat["receipt"], "previous_receipt": repeat["previous_receipt"],
                    "excerpt_chars": len(repeat["excerpt"]), "excerpt_clipped": repeat["excerpt_clipped"],
                }
        if (entry["kind"] == "attempt.started"
                and isinstance(sources := body.get("darwin_live_source_revisions"), dict) and sources):
            entry["darwin_live_sources"] = {
                "files": len(sources),
                "missing": sum(revision == "missing" for revision in sources.values()),
                "reused": "owner_retry_sequence" in body,
            }
        if body.get("darwin_provider_recovered") is True:
            entry["original_attempt_sequence"] = body["attempt_sequence"]
            entry["provider_reply_recovered"] = True
    for sequence, blocker in skipped.items():
        entries[sequence].update(outcome="not_dispatched", darwin_blocked_by=blocker)
    for sequence, (references, current) in reused_reads.items():
        entries[sequence].update(
            outcome="reused" if current else "stale",
            darwin_reused_read=[{"receipt": receipt, "range": index} for receipt, index in references],
        )
    verified_worker = None
    if reopens_text:
        targets = [entry for entry in entries.values() if entry["kind"] == "tool.result"
                   and entry.get("tool") == SAVED_TEXT_READ_TOOL and entry.get("outcome") == "succeeded"]
        if targets or legacy_roster:
            generation = max(g for (ordinal, g), start in starts.items()
                             if ordinal == worker.member and start["origin"] == worker.origin)
            replayed = replay_worker_turn(worker, worker_turn.iteration, manifest, generation)
            try:
                replayed.load_in(db, through=tail)
            except ValueError:
                pages = {}
            else:
                verified_worker = replayed
                pages = {page["result_sequence"]: page for page in replayed.saved_text_pages.values()}
                for sequence, restored in replayed.restored_saved_text_reads.items():
                    if entry := entries.get(sequence):
                        entry["restored_saved_text_reads"] = restored
                        entry["saved_text_read_count"] += restored
            for entry in targets:
                if page := pages.get(entry["sequence"]):
                    entry["saved_text_page"] = page
                else:
                    entry["saved_text_page_unavailable"] = True
    diagnostics = provider_outcomes_for_turn_in(db, turn)
    for sequence, start in observed.items():
        entries[sequence].update(generation=start["generation"], batch_start_sequence=start["sequence"])
        if summary := diagnostics.get(sequence):
            entries[sequence]["provider_diagnostics"] = provider_summary(summary)
    for sequence, child in children.items():
        entries[sequence]["nested_batch"] = child
    for sequence, evidence in archived.items():
        entries[sequence]["archived_inputs"] = evidence
    for sequence, evidence in deliveries.items():
        entries[sequence]["inbox_delivery"] = evidence
    for sequence, check in draft_checks.items():
        entries[sequence]["draft_check_timing"] = check.pop("timing")
        if count := check.pop("source_excerpt_count", 0):
            entries[sequence]["draft_check_source_excerpts"] = count
        entries[sequence]["draft_check"] = check
    for sequence, (repair, host_handoff, output_truncated) in draft_repairs.items():
        entries[sequence]["draft_repair"] = repair
        if host_handoff:
            entries[sequence]["darwin_host_handoff"] = True
        if output_truncated:
            entries[sequence]["output_truncated"] = True
    for sequence, report in findings.items():
        entries[sequence]["required_findings"] = report
    if draft_completion_at is not None:
        generation = max(g for (ordinal, g), start in starts.items()
                         if ordinal == worker.member and start["origin"] == worker.origin)
        replayed = replay_worker_turn(worker, worker_turn.iteration, manifest, generation)
        replayed.load_in(db, through=draft_completion_at)
        entries[draft_completion_at]["verified_draft_completion"] = replayed.closed["verified_draft_completion"]
        if replayed.closed.get("lite_verified_draft_cutoff") is True:
            entries[draft_completion_at]["lite_verified_draft_cutoff"] = True
        if replayed.closed.get("darwin_verified_draft_stop") is True:
            entries[draft_completion_at]["darwin_verified_draft_stop"] = True
            phase = replayed.steps.get(max(replayed.steps, default=-1), {})
            if output_limited_answer(phase):
                entries[draft_completion_at]["darwin_verified_draft_cutoff"] = True
    if finding_carry is not None:
        entries[1]["finding_carry"] = finding_carry
    for sequence in reverted_edits:
        entries[sequence]["required_edit_reverted"] = True
    fresh = manifest.get("fresh_draft_checks", {}).get(str(worker.member), {})
    if worker_turn.iteration == 0 and fresh.get("check_base"):
        if base := base_check_at(db, owner.workspace, turn, fresh, timing=True):
            entries[1]["base_check_timing"] = base.pop("timing")
            entries[1]["base_check"] = base
        else:
            binding = member_worktrees(manifest)[worker.member - 1]
            assignment = _verifier_events(db, journal=worker.journal, binding=binding, pin=fresh)[0]["body"]
            recovered = assignment.get("recovered_draft")
            if recovered and recovered["state"] != UNCHECKED_REPAIR:
                entries[1]["recovered_base_check"] = {key: recovered[key] for key in (
                    "batch_id", "member", "generation", "turn_id", "edit_receipt", "run", "check", "state", "draft_commit",
                )}
    return entries, receipts, tail, verified_worker


def _handoff_evidence(db, worker, manifest, turn, kind, body):
    if kind == "context.pressure" and (pin := body.get("handoff")):
        return inspect_handoff_inputs(db, worker, manifest, pin, publishing_turn=turn)
    if kind == "turn.opened" and (pin := body.get("history_handoff")):
        return inspect_handoff_inputs(db, worker, manifest, pin)
    return None


def _copied_opening_inputs(db, worker, manifest, iteration):
    if iteration != 0:
        return None
    try:
        return inspect_copied_inputs(db, worker, manifest)
    except (KeyError, TypeError, ValueError, sqlite3.Error):
        return {"entries": [], "unavailable": True}


def timeline_inbox_address(event, receipt):
    address = {"member": event["member"], "turn_id": event["turn_id"], "at": event["sequence"],
               "receipt": receipt["sequence"], "expected": contract_digest(receipt)}
    if "prefix_position" in receipt and "copied_inputs" in event:
        address["prefix_position"] = receipt["prefix_position"]
    elif archived := event.get("archived_inputs"):
        address["handoff"] = archived["handoff_sequence"]
    return address


def read_timeline_inbox_text(journal: SessionJournal, workspace: str, batch: str, event: dict, receipt: dict) -> str:
    """Read the text behind a displayed request or handoff receipt."""
    try:
        return read_timeline_inbox(journal, workspace, batch, **timeline_inbox_address(event, receipt))["text"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Inbox receipt could not be verified") from exc


def read_timeline_inbox(journal, workspace, batch, *, member, turn_id, at, receipt, expected,
                        handoff=None, prefix_position=None):
    """Verify the exact occurrence and read its message in one scoped snapshot."""
    if handoff is not None and prefix_position is not None:
        raise ValueError("Select either a handoff or a copied prefix position")
    label = "Archived inbox" if handoff is not None else "Copied inbox" if prefix_position is not None else "Inbox"
    unavailable = f"{label} receipt could not be verified"
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            batch_scope = swarm_reader(journal, db, workspace, batch)
            _, manifest, _, starts = swarm_batch_events(db, batch_scope, member)
            [turn_record] = swarm_worker_turns(journal, db, batch_scope, manifest, starts, member, {}, turn_id=turn_id)
            _, _, iteration, _, _, worker = turn_record
            row = db.execute("SELECT kind,body FROM events WHERE stream=? AND seq=?", (turn_id, at)).fetchone()
            if row is None:
                raise ValueError(unavailable)
            kind, body = row["kind"], json.loads(row["body"])
            if handoff is not None:
                evidence = _handoff_evidence(db, worker, manifest, turn_id, kind, body)
                if not evidence or evidence["handoff_sequence"] != handoff:
                    raise ValueError(unavailable)
            elif prefix_position is not None:
                if kind != "turn.opened" or at != 1:
                    raise ValueError(unavailable)
                evidence = _copied_opening_inputs(db, worker, manifest, iteration)
                if not evidence:
                    raise ValueError(unavailable)
            else:
                if kind != "attempt.started" or not body.get("guarded_input"):
                    raise ValueError(unavailable)
                _request_admission(starts, worker, body)
                evidence = worker.turn(iteration).trace_input_delivery(db, body, limit=MAX_FEEDBACK)
            [entry] = [item for item in evidence["entries"] if item["sequence"] == receipt
                       and (prefix_position is None or item.get("prefix_position") == prefix_position)]
            if contract_digest(entry) != expected:
                raise ValueError(unavailable)
            message = db.execute(
                "SELECT text FROM swarm_messages WHERE batch=? AND member=? AND seq=?",
                (entry.get("batch_id", batch), entry.get("member", member), receipt),
            ).fetchone()
            if message is None:
                raise ValueError(unavailable)
            return {"receipt": entry, "text": message["text"]}
    except (AttributeError, FileNotFoundError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
        raise ValueError(unavailable) from exc


read_archived_inbox = read_timeline_inbox
read_archived_inbox_text = read_timeline_inbox_text


def read_swarm_captures(captures, *, registered=()):
    from wairu.sessions.trace_follow import TraceSourceChanged

    selected = defaultdict(lambda: defaultdict(list))
    unavailable = defaultdict(list)
    runs = set()
    sources = [(path, None) for path in captures] + [(item.path, item.binding) for item in registered]
    for number, (path, binding) in enumerate(sources, 1):
        try:
            report, marks = read_timeline_capture(path, binding=binding)
        except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
            if binding is None:
                raise
            worker = binding.worker
            state = ("changed" if isinstance(exc, TraceSourceChanged) else
                     "missing" if isinstance(exc, FileNotFoundError) else "unavailable")
            unavailable[worker["batch"], worker["member"]].append({
                "number": number, "run": binding.run_id, "path": str(path), "source_state": state, "worker": worker,
            })
            continue
        if binding is not None:
            report["registered_path"] = str(path)
        worker = report.get("worker")
        if not worker:
            raise ValueError("Choose private worker captures")
        if report["run"] in runs:
            raise ValueError("Choose each worker capture once")
        runs.add(report["run"])
        selected[worker["batch"], worker["member"]][report["turn_id"]].append((number, report, marks))
    return selected, unavailable


def read_registered_swarm_captures(db, workspace, positions):
    from wairu.sessions.trace_catalog import worker_captures_in

    limit = 256
    sources = []
    for batch, member in positions:
        members = (member,) if member is not None else ()
        sources.extend(worker_captures_in(db, workspace, batch, members=members, limit=limit + 1 - len(sources)))
        if len(sources) > limit:
            break
    selected, unavailable = read_swarm_captures((), registered=reversed(sources[:limit]))
    return selected, unavailable, len(sources) > limit


def swarm_reader(journal, db, workspace, batch):
    row = db.execute(
        "SELECT parent FROM streams WHERE id=? AND workspace=? AND category='swarm'", (batch, workspace),
    ).fetchone()
    if row is None:
        raise ValueError("Unknown swarm in this workspace")
    return JournalWriter(journal, workspace, row["parent"], "swarm", batch)


def swarm_batch_events(db, receipt, member, *, through=None):
    """Read validated roster events once for this journal snapshot."""
    batch, workspace, journal = receipt.id, receipt.workspace, receipt.journal
    rows = list(journal.replay_in(db, workspace, "swarm", batch, through=through))
    if not rows or rows[0]["kind"] != "batch.opened":
        raise ValueError("Missing swarm admission record")
    manifest = rows[0]["body"]
    if not isinstance(manifest.get("items"), list) or not manifest["items"]:
        raise ValueError("Invalid swarm admission roster")
    size = len(manifest["items"])
    if member is not None and (type(member) is not int or not 1 <= member <= size):
        raise ValueError("Unknown member in this swarm")
    roster, starts = _batch_timeline(rows, manifest, batch)
    for entry in roster:
        pin = entry.get("withheld_completion") or {}
        if close := pin.get("worker_close"):
            start = starts[entry["member"], entry["generation"]]
            source = db.execute("""
                SELECT saved.digest
                  FROM streams s
                  JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
                  JOIN events saved ON saved.stream=s.id AND saved.seq=? AND saved.kind='turn.closed'
                  JOIN events withheld ON withheld.stream=? AND withheld.seq=? AND withheld.rowid>saved.rowid
                 WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
                   AND json_extract(opening.body,'$.worker.batch')=?
                   AND json_extract(opening.body,'$.worker.member')=? AND json_extract(opening.body,'$.worker.origin')=?
            """, (close["sequence"], batch, entry["sequence"], close["turn_id"], workspace, receipt.parent,
                  batch, entry["member"], start["origin"])).fetchone()
            if source is None or source["digest"] != pin["source_sha256"]:
                raise ValueError("The withheld worker turn differs from its saved close")
    marker = manifest.get("operator_submission", {})
    if checks := {**manifest.get("fresh_draft_checks", {}), **manifest.get("continued_draft_checks", {})}:
        operator_admission(manifest, workspace)
        selected = [{"member": ordinal, "check": checks[str(ordinal)]["check"],
                     **({"check_base": True} if checks[str(ordinal)].get("check_base") else {})}
                    for ordinal in range(1, size + 1)
                    if (member is None or member == ordinal) and str(ordinal) in checks]
        if selected:
            roster[0]["draft_checks"] = selected
    if "verification" in marker:
        operator = operator_admission(manifest, workspace)
        roster[0]["verification_feedback"] = operator["verification"]
        if seal := operator.get("draft_failure"):
            publisher = operator["source_pins"][0]["source_id"].split("/", 1)[0]
            roster[0]["draft_failure_feedback"] = {**seal["failure"], "turn_id": seal["turn"], "batch_id": publisher}
    elif "member_verifications" in marker:
        operator = operator_admission(manifest, workspace)
        checks = []
        for position, check in sorted(operator["member_verifications"].items(), key=lambda pair: int(pair[0])):
            ordinal = int(position)
            if member is not None and member != ordinal:
                continue
            feedback = {"member": ordinal, "verification_feedback": check["verification"], "recheck": bool(check.get("recheck"))}
            if seal := check.get("draft_failure"):
                publisher = operator["source_pins"][ordinal - 1]["source_id"].split("/", 1)[0]
                feedback["draft_failure_feedback"] = {**seal["failure"], "turn_id": seal["turn"], "batch_id": publisher}
            checks.append(feedback)
        if checks:
            roster[0]["member_verifications"] = checks
    return rows, manifest, roster, starts


def _stop_requests(rows, roster, starts, requests, member):
    """Join owner requests to original coordinates without assigning a journal sequence to a stop."""
    if not requests:
        return []
    admissions, results, closes = {}, {}, {}
    for row, entry in zip(rows, roster, strict=True):
        generation, kind = entry["generation"], entry["kind"]
        if kind in {"batch.opened", "batch.resumed"}:
            admitted = (range(1, entry["roster_size"] + 1) if kind == "batch.opened" else entry["selected_members"])
            admissions[generation] = entry["sequence"], admitted, row["body"].get("member_control") == 1
        elif kind == "member.result":
            results[generation, entry["member"]] = entry, bool(row["body"]["result"].get("recovery_state"))
        elif kind == "batch.closed":
            closes.setdefault(generation, entry["sequence"])

    report = []
    for (generation, ordinal), requested_at in sorted(requests.items()):
        if member is not None and member != ordinal:
            continue
        sequence, admitted, enabled = admissions.get(generation, (None, (), False))
        if (not enabled or ordinal not in admitted or type(requested_at) not in (int, float)
                or not 0 < requested_at < 253402300800):
            raise ValueError("Swarm stop receipt is outside its recorded admission")
        start, close, successor = starts.get((ordinal, generation)), closes.get(generation), admissions.get(generation + 1)
        entry = {"generation": generation, "member": ordinal, "requested_at": requested_at,
                 "admission_sequence": sequence, "state": "requested"}
        if start:
            entry["start_sequence"] = start["sequence"]
        if close is not None:
            entry["close_sequence"] = close
        if successor:
            entry["successor_sequence"] = successor[0]
        if saved := results.get((generation, ordinal)):
            result, uncertain = saved
            outcome = result["outcome"]
            state = ("acknowledged" if outcome == "cancelled" else
                     "unconfirmed" if uncertain and outcome in {"failed", "timed_out"} else "result_recorded")
            entry.update(state=state, result_sequence=result["sequence"], result_outcome=outcome)
        elif close is not None or successor:
            entry["state"] = "unconfirmed" if start else "no_start_recorded"
        report.append(entry)
    return report


def replay_coding_swarm_in(db, turn, effect):
    """Follow a coding effect through committed batch and worker rows in insertion order."""
    if effect["turn"] != turn.id:
        raise ValueError("Swarm effect belongs to a different coding turn")
    batch = effect["batch"]
    if db.execute("SELECT 1 FROM streams WHERE id=?", (batch,)).fetchone() is None:
        return  # The parent may have stopped before the batch opened.
    receipt = swarm_reader(turn.journal, db, turn.workspace, batch)
    _, manifest, _, starts = swarm_batch_events(db, receipt, None)
    if manifest.get("parent_effect") != effect:
        raise ValueError("Swarm admission differs from the recorded coding effect")
    coding_parent_start(db, receipt, effect, opened=manifest)
    turns = swarm_worker_turns(turn.journal, db, receipt, manifest, starts, None, {})
    yield from swarm_generation_events_in(db, batch, turns)


def swarm_generation_events_in(db, batch, turns, *, worker_kinds=None):
    """Associate a worker receipt with its active generation at journal commit."""
    workers = {stream: (worker, iteration) for _, _, iteration, stream, _, worker in turns}
    query = "SELECT stream, seq, kind, body, digest FROM events WHERE stream IN (SELECT value FROM json_each(?))"
    args = [json.dumps([batch, *workers])]
    if worker_kinds is not None:
        query += (" AND ((stream=? AND kind IN ('batch.resumed','member.started'))"
                  " OR (stream<>? AND kind IN (SELECT value FROM json_each(?))))")
        args.extend((batch, batch, json.dumps(worker_kinds)))
    generations = {}
    generation = 1
    for row in db.execute(query + " ORDER BY rowid", args):
        kind, at = row["kind"], row["seq"]
        body = _event_body(row, label="swarm") if worker_kinds is not None else json.loads(row["body"])
        if row["stream"] == batch:
            generation = body.get("generation", generation + (kind == "batch.resumed"))
            if kind == "batch.resumed":
                generations.clear()
            elif kind == "member.started" and "stream_origin" in body:
                generations[body["ordinal"], body["stream_origin"]] = generation
            yield None, None, generation, kind, body, at
        else:
            worker, iteration = workers[row["stream"]]
            admitted = generations.get((worker.member, worker.origin))
            if admitted is None or (kind == "attempt.started" and body.get("worker_generation") != admitted):
                raise ValueError("Worker receipt is outside its admitted generation")
            yield worker, iteration, admitted, kind, body, at


def swarm_timeline_in(db, receipt, member, selected, *, unavailable=()):
    """Project an admitted roster and worker turns in the caller's read transaction."""
    batch, journal = receipt.id, receipt.journal
    rows, manifest, roster, starts = swarm_batch_events(db, receipt, member)
    stops = _stop_requests(rows, roster, starts, member_stops_in(db, receipt.workspace, batch), member)
    workers, summaries = _worker_events(journal, db, receipt, manifest, starts, member, selected)
    tower_events = None
    if (manifest.get("operator_submission") or {}).get("version") == 2:
        from wairu.sessions.tower_timeline import tower_timeline_in

        tower_events = tower_timeline_in(db, receipt, manifest, rows, member)
    parent = None
    if effect := manifest.get("parent_effect"):
        if "goal" in effect:
            from wairu.sessions.goal_rounds import goal_round_verification_in, require_goal_effect

            round_ = require_goal_effect(db, receipt, effect, opened=manifest)
            parent = {"kind": "goal", "id": effect["goal"], "round": effect["ordinal"], "start_sequence": effect["at"]}
            if baseline := round_.get("baseline"):
                parent["baseline"] = {key: baseline[key] for key in ("id", "head", "state", "checks")}
            if repair := round_.get("repair_after"):
                parent["repair_after"] = {**repair, "failed_verification": round_["feedback"]["id"]}
            if verification := goal_round_verification_in(db, receipt, effect):
                parent["candidate_verification"] = verification
        elif "workflow" in effect:
            parent = workflow_parent_start(db, receipt, effect, manifest)
        elif "root_batch" in effect:
            parent = nested_parent_start(db, receipt, effect)
        elif "darwin_invocation" in effect:
            parent = {"kind": "darwin", "turn_id": effect["turn"], "effect": effect["darwin_invocation"],
                      "start_sequence": darwin_parent_start(db, receipt, effect, opened=manifest)}
        else:
            parent = {"kind": "coding", "turn_id": effect["turn"], "step": effect["step"],
                      "start_sequence": coding_parent_start(db, receipt, effect)}
    return {
        "schema": "wairu.swarm.timeline.v1", "batch_id": batch, "journal_tail": roster[-1]["sequence"],
        "member": member, "parent": parent, "captures": sorted([*summaries, *unavailable], key=lambda item: item["number"]),
        "batch_events": [entry for entry in roster if member is None or entry.get("member", member) == member],
        "worker_events": workers,
        **({"tower_events": tower_events} if tower_events is not None else {}),
        **({"stop_requests": stops} if stops else {}),
    }


def inspect_swarm_timeline(
    journal: SessionJournal, workspace: str, batch: str, member: int | None = None, *, captures=(), recorded_captures=False,
) -> dict:
    """Return safe metadata ordered within the batch and each admitted worker turn."""
    grouped, unavailable = read_swarm_captures(captures)
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            receipt = swarm_reader(journal, db, workspace, batch)
            limited = False
            if recorded_captures and not captures:
                grouped, unavailable, limited = read_registered_swarm_captures(db, workspace, [(batch, member)])
            selected = defaultdict(list)
            for (captured_batch, ordinal), turns in grouped.items():
                if captured_batch != batch or (member is not None and ordinal != member):
                    raise ValueError("Choose private worker captures from this swarm and member selection")
                for stream, observations in turns.items():
                    selected[stream].extend(observations)
            report = swarm_timeline_in(db, receipt, member, selected,
                                       unavailable=[source for sources in unavailable.values() for source in sources])
            if limited:
                report["captures_limited"] = True
            return report
    except (FileNotFoundError, sqlite3.Error) as exc:
        raise ValueError("Recorded swarm journal unavailable in this workspace") from exc


def inspect_local_swarm_timeline(batch: str, member: int | None = None, *, captures=()) -> dict:
    return inspect_swarm_timeline(default_journal(), str(Path.cwd().resolve()), batch, member,
                                  captures=captures, recorded_captures=True)


def swarm_result_event_index(report, ref):
    """Locate the exact result in the timeline's display order, including any captures."""
    if (report.get("schema") != "wairu.swarm.timeline.v1" or report.get("batch_id") != ref.batch
            or report.get("member") != ref.ordinal):
        raise ValueError("Timeline scope differs from the worker result")
    for index, row in enumerate(report["batch_events"], start=len(report["captures"])):
        if (row["kind"], row["sequence"], row["generation"], row.get("member")) == (
            "member.result", ref.receipt, ref.generation, ref.ordinal,
        ):
            return index
    raise ValueError("The exact worker result is unavailable in the timeline")


def inspect_swarm_timeline_command(args: str) -> dict:
    usage = "Usage: /swarm timeline BATCH [--member N] [--capture FILE ...]"
    parts = shlex.split(args)
    if not parts or len(parts) % 2 != 1:
        raise ValueError(usage)
    member, captures = None, []
    for option, value in zip(parts[1::2], parts[2::2], strict=True):
        if option == "--capture":
            captures.append(Path(value))
        elif option == "--member" and member is None and value.isascii() and value.isdecimal():
            member = int(value)
        else:
            raise ValueError(usage)
    return inspect_local_swarm_timeline(parts[0], member, captures=captures)


def swarm_timeline_title(report):
    selected = f" · member {report['member']}" if report["member"] is not None else ""
    captures = f" · {len(report['captures'])} captures" if report["captures"] else ""
    if report.get("captures_limited"):
        captures += " · older captures omitted"
    label = "Tower" if "tower_events" in report else "Swarm"
    return f"{label} timeline{selected}{captures} · batch through #{report['journal_tail']}"


def format_swarm_batch_entry(entry, parent):
    title = f"Batch #{entry['sequence']} · {_BATCH_LABELS[entry['kind']]} · generation {entry['generation']}"
    for field, label in (("member", "member "), ("origin", "origin "), ("outcome", "")):
        if field in entry:
            value = entry[field].replace("_", " ") if field == "outcome" else entry[field]
            title += f" · {label}{value}"
    lines = [title]
    if recovered := entry.get("recovered_context_stop"):
        lines.append(f"  Recovered offline from worker context stop #{recovered['sequence']}")
    if withheld := entry.get("withheld_completion"):
        lines.append(f"  Owner withheld the saved report · review #{withheld['reviewed_at']}")
        lines.append(f"  Original verification {withheld['verification_run']}")
        if close := withheld.get("worker_close"):
            lines.append(f"  Saved worker turn {close['turn_id']} · journal #{close['sequence']}")
    if cursor := entry.get("settled_from"):
        lines.append(f"  Settled offline from batch receipt #{cursor}")
    if cursor := entry.get("parent_sealed_from"):
        lines.append(f"  Sealed the parent result from batch receipt #{cursor}")
    if entry["kind"] == "batch.opened" and parent and (repair := parent.get("repair_after")):
        lines.append(f"  Repair after unchanged goal round {repair['ordinal']} · verification {repair['verification']}")
        lines.append(f"  Original failed verification {repair['failed_verification']}")
    if entry["kind"] == "batch.closed" and parent and (verification := parent.get("candidate_verification")):
        if verification["generation"] == entry["generation"]:
            from wairu.sessions.worktree_verifiers import format_verifier_counters

            lines.append(f"  Goal candidate checks · {verification['state']} · goal journal #{verification['sequence']}")
            lines.append(f"  Verification {verification['id']} · head {verification['head']}")
            lines.append(f"  Checked content SHA-256 · {verification['content_sha256']}")
            for check in verification["checks"]:
                counters = check.get("counters")
                counts = f" · {format_verifier_counters(counters)}" if counters else ""
                lines.append(f"    {check['name']} · {check['state']}{counts}")
    if "roster_size" in entry:
        lines.append(f"  Roster · {entry['roster_size']} members")
        if parent and parent["kind"] == "coding":
            lines.append(f"  Coding turn {parent['turn_id']} · step {parent['step']} · "
                         f"journal #{parent['start_sequence']}")
        elif parent and parent["kind"] == "darwin":
            lines.append(f"  Darwin turn {parent['turn_id']} · effect {parent['effect']} · "
                         f"journal #{parent['start_sequence']}")
        elif parent and parent["kind"] == "goal":
            lines.append(f"  Verified goal {parent['id']} · round {parent['round']} · journal #{parent['start_sequence']}")
            if baseline := parent.get("baseline"):
                lines.append(f"  Goal baseline {baseline['id']} · {baseline['state']} · {baseline['head']}")
        elif parent and parent["kind"] == "worker":
            lines.extend((
                f"  Delegated by member {parent['member']} · origin {parent['origin']} · "
                f"batch {parent.get('parent_batch', parent['root_batch'])}",
                f"  Worker turn {parent['turn_id']} · step {parent['step']} · journal #{parent['start_sequence']}",
            ))
            if "depth" in parent:
                lines.append(f"  Nested depth {parent['depth']} · root {parent['root_batch']}")
        elif parent:
            lines.extend((
                f"  Workflow {parent['run_id']} · step {parent['step']}",
                f"  Workflow approval #{parent['approval_sequence']} · step start #{parent['start_sequence']}",
            ))
    if "selected_members" in entry:
        lines.append("  Selected members · " + ", ".join(map(str, entry["selected_members"])))
        if entry["retry_unknown"]:
            lines.append("  Owner allowed retry of unknown outcomes")
        elif allowed := entry.get("retry_unknown_members"):
            lines.append("  Owner allowed retry of unknown outcomes · members " + ", ".join(map(str, allowed)))
        if timeout := entry.get("retry_read_timeout"):
            lines.append(f"  HTTP read timeout · {timeout['seconds']} s · member {timeout['member']} · "
                         f"original attempt #{timeout['attempt_sequence']}")
        if restart := entry.get("worktree_restart"):
            lines.append(f"  Member {restart['member']} starts on the current checkout · origin {restart['origin']} · "
                         f"previous origin {restart['previous_origin']}")
            if "supersedes_checkpoint" in restart:
                lines.append("  Replaced the checkout before the earlier origin opened a worker turn")
            if stop := restart.get("unsent_source_stop"):
                lines.append(f"  Source stop before dispatch · turn {stop['turn_id']} · request #{stop['attempt_sequence']}")
            if operator_inputs := restart.get("operator_inputs"):
                lines.append(f"  Carried operator instructions · {len(operator_inputs)}")
        elif entry["restart"]:
            lines.append("  Selected workers restart with a new stream origin")
        elif members := entry.get("restart_members"):
            lines.append("  Fresh worker origins · " + ", ".join(map(str, members)))
        if entry.get("owner_recovery"):
            lines.append("  Original coding turn can reopen this admission after interruption")
        for result in entry["retained_results"]:
            lines.append(f"  Retained member {result['member']} · generation {result['generation']} · "
                         f"batch #{result['sequence']}")
    if "start_sequence" in entry:
        lines.append(f"  Member start · batch #{entry['start_sequence']}")
    if stop := _WORKER_SPEND_STOPS.get(entry.get("spend_stop")):
        lines.append(f"  {stop}")
    for draft in entry.get("draft_checks", ()):
        when = "at the base and after edits" if draft.get("check_base") else "after edits"
        lines.append(f"  Member {draft['member']} · run {draft['check']} {when}")
    for check in entry.get("member_verifications", [entry]):
        if "member" in check and "verification_feedback" in check:
            lines.append(f"  Member {check['member']}" + (" · recheck after edits" if check.get("recheck") else ""))
        if draft := check.get("draft_failure_feedback"):
            lines.extend((
                f"  Failed draft check {draft['check']} · edit #{draft['edit_receipt']}",
                f"  Checked draft {draft['draft_commit']}",
                f"  Inspect · wairu swarm receipt {draft['batch_id']} {draft['turn_id']} {draft['edit_receipt']} --output",
            ))
        elif failure := check.get("verification_feedback"):
            lines.extend((
                f"  Failed check {failure['check']} · receipt #{failure['seq']}",
                f"  Checked commit {failure['head']}",
                f"  Inspect · wairu worktree verification {failure['assignment']} {failure['run']}",
            ))
    if timeout := entry.get("member_timeout_seconds"):
        lines.append(f"  Reviewer time limit · {timeout:,} seconds")
    if deadline := entry.get("deadline"):
        lines.append(f"  Reviewer deadline · {datetime.fromtimestamp(deadline, timezone.utc).isoformat(timespec='seconds')}")
    if entry.get("parent_result_sealed"):
        lines.append("  Parent report sealed in this batch")
    return "\n".join(lines)


def format_swarm_worker_entry(entry):
    text = format_timeline_entry(entry)
    heading, sep, details = text.partition("\n")
    prefix = f"Member {entry['member']} · origin {entry['origin']} · iteration {entry['iteration']}"
    if inherited := entry.get("inherited_operator_instruction_count"):
        details += ("\n" if details else "") + f"  Inherited operator instructions · {inherited}"
    if entry.get("finding_correction_answer_only") is True:
        details += ("\n" if details else "") + "  Findings correction from saved excerpts · no tools"
    if generation := entry.get("retry_generation"):
        details += ("\n" if details else "") + f"  Resend authorized in generation {generation}"
    if phase := entry.get("darwin_phase"):
        heading += f" · Darwin {phase.removeprefix('cognitive.')}"
    if rejection := entry.get("darwin_proposal_rejection"):
        details += ("\n" if details else "") + f"  Tool proposal rejected · {rejection['detail']}"
        if scoped := rejection.get("allowed_tools"):
            details += "\n  Correction tools · " + ", ".join(scoped)
    if repair := entry.get("darwin_repair_of"):
        details += ("\n" if details else "") + f"  Corrects model request {repair}"
    if entry.get("darwin_tool_limit"):
        details += ("\n" if details else "") + "  Native tool allowance exhausted · report from settled evidence"
    if reason := entry.get("darwin_limit_reason"):
        details += ("\n" if details else "") + f"  Hosted finalization · {reason.replace('_', ' ')}"
    if rejected := entry.get("darwin_argument_stop_at"):
        details += ("\n" if details else "") + f"  Hosted turn closed at rejected proposal #{rejected}"
    if editor := entry.get("darwin_argument_editor"):
        details += ("\n" if details else "") + f"  Correct {editor['tool']} from prior turn proposal #{editor['rejection']}"
    if proof := entry.get("verified_draft_completion"):
        details += ("\n" if details else "") + f"  Completed from passing draft check · {proof['check']} · edit #{proof['edit_receipt']}"
        if entry.get("darwin_verified_draft_stop") or entry.get("lite_verified_draft_cutoff"):
            if entry.get("darwin_verified_draft_cutoff") or entry.get("lite_verified_draft_cutoff"):
                details += " · after output cutoff"
            details += " · no further model request"
    if budget := entry.get("darwin_budget"):
        details += ("\n" if details else "") + (
            f"  Allowance at dispatch · {budget['tool_positions']} tool positions · "
            f"{budget['later_model_requests']} later model requests"
        )
    if "darwin_spend_available" in entry:
        available = format_usd(entry["darwin_spend_available"])
        details += ("\n" if details else "") + f"  Shared spending available at preparation · {available}"
    if redirected := entry.get("darwin_read_redirect"):
        details += ("\n" if details else "") + f"  Redirected unchanged read group · {len(redirected)} retained pages"
    if source := entry.get("darwin_edit_correction_source"):
        if windows := source.get("windows"):
            note = f"{len(windows)} saved windows · {sum(window['rows'] for window in windows)} numbered rows"
        else:
            note = f"read #{source['receipt']} · {source['rows']} numbered rows"
        details += ("\n" if details else "") + f"  Edit source · {note}"
    if tools := entry.get("darwin_reserved_edit_tools"):
        details += ("\n" if details else "") + "  Reserved edit tools · " + ", ".join(tools)
    if context := entry.get("darwin_context"):
        details += ("\n" if details else "") + (
            f"  Input · system {context['system_bytes']:,} B · user {context['user_bytes']:,} B · "
            f"earlier messages {context['prior_message_bytes']:,} B · "
            f"schemas {context['tool_schema_bytes']:,} B ({context['tool_count']})"
        )
    if retry := entry.get("darwin_context_retry"):
        details += ("\n" if details else "") + f"  Shorter history after context rejection #{retry}"
        if omitted := entry.get("darwin_omitted_read_pairs"):
            details += f" · omitted confirmed read pairs {omitted}"
    if revisions := entry.get("darwin_revision_context"):
        details += ("\n" if details else "") + (
            f"  Revision evidence · {revisions['files']} files · {revisions['ranges']} ranges"
        )
        if check := revisions.get("draft_check"):
            details += f" · {check['check']} {check['state']}"
        if repeat := revisions.get("repeated_read"):
            details += f" · unchanged reread #{repeat['receipt']} repeats #{repeat['previous_receipt']}"
    if sources := entry.get("darwin_live_sources"):
        state = "Pinned source check reused" if sources["reused"] else "Live source check"
        details += ("\n" if details else "") + f"  {state} · {sources['files']} files · {sources['missing']} missing"
    if usage := entry.get("darwin_usage"):
        labels = {
            "prompt_tokens": "input", "completion_tokens": "output", "cached_tokens": "cached",
            "cache_write_tokens": "cache write", "reasoning_tokens": "reasoning",
        }
        counts = " · ".join(f"{usage[key]:,} {label}" for key, label in labels.items() if key in usage)
        if counts:
            details += ("\n" if details else "") + f"  Tokens ({usage['source']}) · {counts}"
    if entry["kind"] == "tool.result":
        details += ("\n" if details else "") + f"  Worker turn {entry['turn_id']}"
        if reused := entry.get("darwin_reused_read"):
            sources = ", ".join(f"#{page['receipt']} range {page['range'] + 1}" for page in reused)
            details += f"\n  Saved numbered source · {sources}"
    if check := entry.get("base_check"):
        duration = entry.get("base_check_timing", {}).get("duration_ms")
        details += ("\n" if details else "") + f"  Base check {check['check']} · {check['state']}"
        if duration is not None:
            details += f" · {duration / 1000:.2f} s"
        details += f"\n  Checked base {check['draft_commit']}"
    if check := entry.get("recovered_base_check"):
        details += ("\n" if details else "") + (
            f"  Reused base check {check['check']} · {check['state']} · {check['draft_commit']}\n"
            f"  Original worker {check['batch_id']}/{check['member']} generation {check['generation']}"
            f" · {check['turn_id']} receipt {check['edit_receipt']}"
        )
    if check := entry.get("draft_check"):
        duration = entry.get("draft_check_timing", {}).get("duration_ms")
        details += ("\n" if details else "") + f"  Draft check {check['check']} · {check['state']}"
        if duration is not None:
            details += f" · {duration / 1000:.2f} s"
        if count := entry.get("draft_check_source_excerpts"):
            details += f" · source excerpts {count}"
        details += f"\n  Checked draft {check['draft_commit']} · run {check['run']}"
    if repair := entry.get("draft_repair"):
        action = "Repair handoff" if entry.get("darwin_host_handoff") else "Repair planned"
        if entry.get("output_truncated"):
            action = "Output cutoff · " + action
        state = repair["state"].replace("_", " ")
        details += ("\n" if details else "") + f"  {action} · {state} {repair['check']} · edit #{repair['edit_receipt']}"
    if entry.get("required_edit_reverted"):
        details += ("\n" if details else "") + "  Required edit missing · worktree matches its admitted checkout"
    if report := entry.get("required_findings"):
        details += ("\n" if details else "") + (
            f"  Required findings {report['verified']}/{report['required']} verified · {report['cited']} cited"
        )
        if report.get("finding_report_from_stop"):
            details += "\n  Structured report recovered from the provider stop"
    if "generation" in entry:
        details += ("\n" if details else "") + f"  Generation {entry['generation']} · batch start #{entry['batch_start_sequence']}"
    if "nested_batch" in entry:
        details += ("\n" if details else "") + f"  Nested review batch {entry['nested_batch']}"
    if delivery := entry.get("inbox_delivery"):
        details += ("\n" if details else "") + "\n".join(format_worker_inbox_delivery(delivery))
    for evidence_key, label in (("archived_inputs", "Archived"), ("copied_inputs", "Copied")):
        if not (evidence := entry.get(evidence_key)):
            continue
        lines = []
        for item in evidence["entries"]:
            source = item.get("source")
            if source:
                sender_batch = source.get("batch_id", item["batch_id"])
                sender = f"{sender_batch}/{source['member']}"
                actor = f"peer {sender} g{source['generation']}"
            else:
                actor = "operator"
            lines.append(f"  {label} {actor} receipt #{item['sequence']}")
            if "prefix_position" in item:
                lines.append(f"    Prefix position {item['prefix_position']}")
            if source and "worker_id" in source:
                lines.append(f"    Stable sender {source['worker_id']}")
            lines.extend((
                f"    Recipient batch {item['batch_id']} · member {item['member']}",
                f"    Turn {item['turn_id']} · request #{item['attempt_sequence']} · g{item['attempt_generation']}",
            ))
        if evidence["unavailable"]:
            lines.append(f"  Some {label.lower()} inbox receipts could not be verified")
        if evidence.get("truncated"):
            lines.append(f"  More {label.lower()} inbox receipts are outside this view")
        details += ("\n" if details else "") + "\n".join(lines)
    return f"{prefix} · {heading}" + ((sep or "\n") + details if details else "")


def swarm_event_count(report):
    return (len(report["batch_events"]) + len(report.get("tower_events", ()))
            + max(1, len(report["worker_events"])) + len(report.get("stop_requests", ())))


def _format_stop_request(entry):
    status = {
        "requested": "Awaiting a recorded outcome",
        "acknowledged": "Member cancellation recorded",
        "unconfirmed": "Stop outcome unconfirmed",
        "no_start_recorded": "Generation ended without a recorded member start",
        "result_recorded": "Member result recorded",
    }[entry["state"]]
    timestamp = datetime.fromtimestamp(entry["requested_at"], timezone.utc).isoformat(timespec="milliseconds")
    lines = [f"Stop requested · generation {entry['generation']} · member {entry['member']}",
             f"  {timestamp} · {status}", f"  Admission · batch #{entry['admission_sequence']}"]
    if "start_sequence" in entry:
        lines.append(f"  Member start · batch #{entry['start_sequence']}")
    if "result_sequence" in entry:
        result = entry["result_outcome"].replace("_", " ")
        lines.append(f"  Result · batch #{entry['result_sequence']} · {result}")
    if "close_sequence" in entry:
        lines.append(f"  Generation closed · batch #{entry['close_sequence']}")
    if "successor_sequence" in entry:
        lines.append(f"  Next admission · batch #{entry['successor_sequence']}")
    return "\n".join(lines)


def format_swarm_event(report, index):
    batch, workers = report["batch_events"], report["worker_events"]
    if index < len(batch):
        return format_swarm_batch_entry(batch[index], report["parent"])
    index -= len(batch)
    tower = report.get("tower_events", ())
    if index < len(tower):
        from wairu.sessions.tower_timeline import format_tower_event

        return format_tower_event(tower[index])
    index -= len(tower)
    if index < len(workers):
        return format_swarm_worker_entry(workers[index])
    if not workers and index == 0:
        return "No recorded worker turn receipts for this selection."
    return _format_stop_request(report["stop_requests"][index - max(1, len(workers))])


def format_swarm_timeline(report):
    return "\n".join((
        swarm_timeline_title(report),
        *(format_timeline_capture(capture) for capture in report["captures"]),
        *(format_swarm_event(report, index) for index in range(swarm_event_count(report))),
    ))
