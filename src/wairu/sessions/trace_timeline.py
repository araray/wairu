"""Join capture observations to one recorded stream."""

from __future__ import annotations

import argparse
import re
import sqlite3
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from wairu.sessions.coding_receipts import WORKSPACE_EDIT_PERMISSION, pending_interactive_in
from wairu.sessions.darwin_recording import (
    DARWIN_HOOK_SKIPPED,
    DARWIN_OPERATOR_INTERRUPTED,
    DARWIN_RECORDING,
    INTERACTIVE_DARWIN_RECORDING,
    find_darwin_recording,
)
from wairu.sessions.context_retry_evidence import (
    counted_context_input, format_context_retry_stop, native_context_api, native_context_api_label, project_context_retry_stop,
    serving_context_counts,
)
from wairu.sessions.darwin_retry import RETRY_AUTHORIZED_EVENT
from wairu.sessions.deferred_tools import REQUEST_TOOL_COMPACTION, TOOL_COMPACTION_EVENTS
from wairu.sessions.shell_grants import SHELL_GRANT_SOURCE
from wairu.sessions.conversation_index import INTERACTIVE_TURN, conversation_parent
from wairu.sessions.council_memo import (
    COMPLETION_ISSUES, TOKENIZER_PREFLIGHT_ISSUES, context_refit_line, context_rejection_lines,
)
from wairu.sessions.headless_compaction import (
    HEADLESS_COMPACTION_EVENT,
    HEADLESS_COMPACTION_SKIPPED,
    HEADLESS_TOKENIZER_FALLBACK_EVENT,
    INTERACTIVE_COMPACTION_EVENT,
    INTERACTIVE_COMPACTION_SKIPPED,
    INTERACTIVE_TOKENIZER_FALLBACK_EVENT,
    ROLLING_COMPACTION_EVENTS,
    ROLLING_SKIP_EVENTS,
    ROLLING_TOKENIZER_FALLBACK_EVENTS,
    ROLLING_TOKENIZER_FALLBACK_REASONS,
    WORKER_COMPACTION_EVENT,
    WORKER_COMPACTION_SKIPPED,
    WORKER_TOKENIZER_FALLBACK_EVENT,
)
from wairu.sessions.headless_prompt import HEADLESS_PROMPT_EVENT, headless_recall_summary
from wairu.sessions.hooks import valid_hook_outcome
from wairu.sessions.journal import (
    SessionJournal,
    UninitializedJournal,
    default_journal,
    format_elapsed_us,
    journal_elapsed_us,
)
from wairu.sessions.process_usage import format_resource_usage, recorded_shell_usage
from wairu.sessions.provider_failure import (
    buffered_retry_failure, format_provider_failure, format_provider_status, unconfirmed_buffered_failure,
)
from wairu.sessions.recorded_provider import (
    provider_diagnostic_lines,
    provider_outcomes_for_turn_in,
    provider_summary,
)
from wairu.sessions.saved_commands import MAX_SAVED_COMMANDS
from wairu.sessions.saved_text_reads import MAX_SAVED_TEXT_READS, SAVED_TEXT_READ_TOOL, format_saved_text_range
from wairu.sessions.tool_outcomes import (
    HOST_TOOL_REJECTION,
    TOOL_CYCLE_STALL_REASONS,
    TOOL_FAILURE_CYCLE_STALLED,
    TOOL_MIXED_STALLED,
    TOOL_READ_CYCLE_STALLED,
    TOOL_READ_STALLED,
    TOOL_SYNTHESIS_EMPTY,
    feedback_offload_metadata,
    format_feedback_offload,
    format_source_range_summary,
    format_tool_proposal_issue,
    shell_detached,
    source_range_summary,
    shell_exit_details,
    tool_error_summary,
    tool_outcome_ok,
    valid_tool_proposal_issue,
)
from wairu.sessions.trace_accounting import ACCOUNTING_LOOKUP, format_accounting_lookup, lookup_fields
from wairu.sessions.trace_catalog import recorded_council_captures, recorded_turn_captures
from wairu.sessions.trace_context import PUBLIC_TOOLS, context_pressure_fields
from wairu.sessions.trace_council_timeline import (
    COUNCIL_LABELS,
    CouncilTimeline,
    council_mark,
    council_route_scope,
    verify_council_mark,
)
from wairu.sessions.trace_darwin_turn import DARWIN_SHELL_EXIT, format_darwin_shell_exit, inspect_darwin_turn_timeline
from wairu.sessions.trace_export import read_trace_report
from wairu.sessions.trace_ancestry import LOCAL_ANCESTRY
from wairu.sessions.trace_feedback import feedback_route, format_feedback_route, verify_feedback_basis
from wairu.sessions.trace_follow import open_capture
from wairu.sessions.trace_links import effect_link, model_start_link, verify_effect_link
from wairu.sessions.trace_worker_inputs import (
    format_worker_input_basis,
    format_prepared_source_range,
    format_worker_route_inputs,
    verify_worker_input_basis,
    worker_route_inputs,
    worker_source_ranges,
)
from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

_RECEIPT_TARGETS = {
    "attempt.reconciled": "attempt.reconciled",
    "worker.edit_reminder": "worker.edit_reminder",
    "feedback.compacted": "feedback.compacted",
    "feedback.offloaded": "feedback.offloaded",
    **{kind: kind for kind in TOOL_COMPACTION_EVENTS},
    "tools.stalled": "tools.stalled",
    "turn.suspended": "recovery.blocked",
    "turn.cancelled": "turn.cancelled",
    "turn.paused": "turn.paused",
    "turn.resumed": "turn.resumed",
    "turn.replayed": "turn.closed",
}
_CODING_LABELS = {
    "turn.opened": "Turn admitted",
    "worker.edit_reminder": "Requested a native edit after a reply without one",
    HEADLESS_PROMPT_EVENT: "Headless prompt saved",
    "attempt.started": "Model request started",
    "attempt.not_sent": "Model request refused before send",
    "attempt.context_rejected": "Provider rejected context",
    "attempt.pool_input_refused": "Pool member input limit",
    "attempt.owner_retry": "Owner authorized provider retry",
    "attempt.throttled_retry": "Confirmed HTTP 429 · provider retry scheduled",
    "attempt.capacity_retry": "Recovered request that never left the quota queue",
    "attempt.undispatched_retry": "Retry cleared by absence of spending admission",
    "attempt.idle_retry": "Confirmed stream idle · provider retry authorized",
    "attempt.buffered_retry": "Unconfirmed buffered reply · provider retry authorized",
    "attempt.buffered_unsent_retry": "Buffered request never sent · provider retry authorized",
    "attempt.settled": "Model response settled",
    "attempt.reconciled": "Saved model response adopted",
    "check.reminder": "Required shell check requested",
    "check.local_fallback": "Local verifier offered after the model reply",
    "check.checkpoint": "Early verification checkpoint requested",
    "check.finish": "Final answer requested after a passing check",
    "check.repair_needed": "Approved edits changed after verification",
    "feedback.compacted": "Feedback compacted",
    "feedback.offloaded": "Feedback offloaded",
    **dict.fromkeys(TOOL_COMPACTION_EVENTS, "Tool descriptions shortened"),
    "context.pressure": "History compaction decision",
    HEADLESS_COMPACTION_EVENT: "Headless history compacted",
    HEADLESS_COMPACTION_SKIPPED: "Headless history compaction skipped",
    INTERACTIVE_COMPACTION_EVENT: "Active turn history compacted",
    INTERACTIVE_COMPACTION_SKIPPED: "Active turn history compaction skipped",
    WORKER_COMPACTION_EVENT: "Worker history compacted",
    WORKER_COMPACTION_SKIPPED: "Worker history compaction skipped",
    WORKER_TOKENIZER_FALLBACK_EVENT: "Worker tokenizer fell back to local estimates",
    HEADLESS_TOKENIZER_FALLBACK_EVENT: "Headless turn used local token estimates",
    INTERACTIVE_TOKENIZER_FALLBACK_EVENT: "Interactive turn used local token estimates",
    "context.retry.prepared": "Context retry prepared",
    "context.retry.stopped": "Context retry stopped",
    "approval.requested": "Approval requested",
    "approval.decided": "Approval decided",
    "question.requested": "Question requested",
    "question.resolved": "Question resolved",
    "question.form.requested": "Question form requested",
    "question.form.resolved": "Question form resolved",
    "question.background.requested": "Background question requested",
    "question.background.resolved": "Background question resolved",
    "effect.started": "Invocation start recorded",
    "tool.result": "Tool result recorded",
    "review.source_invalidated": "Approved source changed before model dispatch",
    "tool_hook.started": "Tool hook started",
    "tool_hook.settled": "Tool hook settled",
    "tools.stalled": "Repeated tool failure stopped the loop",
    "recovery.blocked": "Turn suspended",
    "turn.closed": "Turn settled",
    "turn.cancelled": "Turn cancelled",
    "turn.paused": "Turn paused",
    "turn.resumed": "Turn resumed",
    "turn.archived": "Turn archived",
}
_LABELS = {
    **_CODING_LABELS, **COUNCIL_LABELS,
    DARWIN_HOOK_SKIPPED: "Post-tool hook skipped",
    DARWIN_OPERATOR_INTERRUPTED: "Operator interrupted the turn",
    RETRY_AUTHORIZED_EVENT: "Darwin resend authorized",
}
_OBSERVATIONS = {
    **_LABELS,
    ACCOUNTING_LOOKUP: "OpenRouter accounting lookup",
    "effect.started": "Invocation start observed",
    "effect.succeeded": "Tool completed",
    "effect.failed": "Tool failed",
    "effect.reconciled": "Effect reconciled",
    "approval.denied": "Approval denied",
    "turn.suspended": "Suspension observed",
    "turn.cancelled": "Cancellation observed",
    "turn.paused": "Pause observed",
    "turn.resumed": "Continuation observed",
    "turn.replayed": "Saved answer replayed",
}


def read_timeline_capture(path, *, binding=None):
    def observe(row):
        if row["kind"] == "provider.observation" and row["phase"] == "adapter_entered":
            if handoff := row.get("context_manifest", {}).get("history_handoff"):
                prepared_handoffs[row["provider_attempt"]] = handoff
        if "journal_seq" not in row:
            return
        link = council_mark(row) or model_start_link(row, turn_bound=True) or effect_link(row, turn_bound=True)
        if row["kind"] == ACCOUNTING_LOOKUP:
            link = {"kind": ACCOUNTING_LOOKUP, "journal_seq": row["journal_seq"], "step": row["step"],
                    **lookup_fields(row)}
        if link is None and row["kind"] in _RECEIPT_TARGETS:
            link = {"kind": row["kind"], "journal_seq": row["journal_seq"]}
        if link is not None:
            if ancestry := row.get(LOCAL_ANCESTRY) or row.get("history_ancestry"):
                link["handoff_ancestry"] = ancestry
            if "headless_prompt_sequence" in row:
                link["headless_prompt_sequence"] = row["headless_prompt_sequence"]
            if "feedback_basis" in row:
                link["feedback_basis"] = row["feedback_basis"]
            if "worker_input_basis" in row:
                basis = dict(row["worker_input_basis"])
                if "worker_history_positions" in row:
                    basis["history_positions"] = row["worker_history_positions"]
                if "worker_memory_count" in row:
                    basis["private_memory_count"] = row["worker_memory_count"]
                link["worker_input_basis"] = basis
            marks.append({**link, "trace_sequence": row["seq"]})

    marks, prepared_handoffs = [], {}
    try:
        path = path.expanduser()
    except RuntimeError as exc:
        raise ValueError("Could not expand the trace path") from exc
    with open_capture(path, binding=binding) as (stream, info):
        report = read_trace_report(stream, on_record=observe, extent=info.st_size)
    if "turn_id" not in report and "council_id" not in report:
        raise ValueError("Timeline requires private traces of a recorded coding turn, swarm worker or council")
    if report.get("worker") and prepared_handoffs:
        report["prepared_handoffs"] = prepared_handoffs
    reconciled = {
        link["journal_seq"]: link for link in report.get("effect_links", ())
        if "legacy_completion_kind" in link
    }
    if reconciled:
        # Keep the recovery observation and its completion proof once.
        merged = []
        seen = set()
        for mark in marks:
            at = mark["journal_seq"]
            if pair := reconciled.get(at):
                if mark["kind"] == pair["legacy_completion_kind"]:
                    continue
                if mark["kind"] == "effect.reconciled":
                    if at in seen:
                        continue
                    seen.add(at)
                    mark.update(pair)
            merged.append(mark)
        marks = merged
    return report, marks


def timeline_sequences(marks):
    needed = {mark[field] for mark in marks
              for field in ("journal_seq", "proposal_sequence", "approval_sequence", "effect_sequence",
                            "headless_prompt_sequence") if field in mark}
    needed.update(row[field] for mark in marks for row in mark.get("feedback_basis", {}).get("selection", ())
                  for field in ("result_sequence", "projection_sequence") if row[field] is not None)
    needed.update(sequence for mark in marks
                  for sequence in mark.get("worker_input_basis", {}).get("source_read_sequences", ()))
    needed.update(cuts[0]["sequence"] for mark in marks
                  if (cuts := mark.get("handoff_ancestry", {}).get("cuts")) and cuts[0]["scope"] != "handoff")
    return needed


def _tool_label(name):
    return name if isinstance(name, str) and name in PUBLIC_TOOLS else "other"


def _journal_timeline(journal, workspace, stream, category, needed):
    try:
        if category != "council":
            with journal.transaction() as db:
                db.execute("BEGIN")
                entries, receipts, tail = project_coding_timeline(
                    journal.replay_in(db, workspace, category, stream), needed,
                )
                saved_sources = (_project_saved_text_ranges(db, journal, workspace, stream, entries, tail)
                                 if category == "coding" else {})
                for sequence, result in provider_outcomes_for_turn_in(db, stream).items():
                    if sequence in entries:
                        entries[sequence]["provider_diagnostics"] = provider_summary(result)
            return entries, receipts, tail, None, saved_sources
        from wairu.sessions.council_review import (
            WORKFLOW_COUNCIL_VERSION,
            WORKFLOW_POOL_COUNCIL_VERSION,
            CouncilReview,
        )
        from wairu.sessions.journal import JournalWriter
        from wairu.sessions.workflow_council_binding import council_workflow_receipts

        council = CouncilTimeline()
        tail = 0
        workflow = None
        workflow_versions = (WORKFLOW_COUNCIL_VERSION, WORKFLOW_POOL_COUNCIL_VERSION)
        review_rows = None
        with journal.transaction() as db:
            db.execute("BEGIN")
            for row in journal.replay_in(db, workspace, category, stream):
                tail, kind, body = row["seq"], row["kind"], row["body"]
                if tail == 1 and (body.get("consultation") or {}).get("record_prior_findings"):
                    review_rows = []
                if review_rows is not None:
                    review_rows.append(row)
                if kind not in COUNCIL_LABELS or not isinstance(body, dict):
                    continue
                if tail == 1 and kind == "council.opened" and (
                    "workflow" in body or body.get("version") in workflow_versions
                ):
                    parent = db.execute("SELECT parent FROM streams WHERE id=?", (stream,)).fetchone()["parent"]
                    writer = JournalWriter(journal, workspace, parent, category, stream)
                    workflow = council_workflow_receipts(db, writer, body)
                council.accept(tail, kind, body)
            for sequence, summary in provider_outcomes_for_turn_in(db, stream, council=True).items():
                entry = council.entries.get(sequence)
                if (entry and entry["kind"] in ("seat.started", "seat.phase_started", "facilitator.started")
                        and entry.get("round") == summary["step"] + 1 and "return_sequence" not in entry):
                    entry["provider_diagnostics"] = provider_summary(summary)
        if review_rows is not None:
            review = CouncilReview(stream, review_rows)
            for sequence, links in review.prior_finding_links.items():
                council.entries[sequence]["prior_findings"] = links
        return council.entries, {}, tail, workflow, {}
    except (FileNotFoundError, sqlite3.Error) as exc:
        raise ValueError(f"Recorded {category} journal unavailable in this workspace") from exc


def _project_saved_text_ranges(db, journal, workspace, stream, entries, tail):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.trace_worker_handoff import saved_numbered_quote_sources

    targets = {sequence: entry for sequence, entry in entries.items()
               if entry["kind"] == "tool.result" and entry.get("tool") == SAVED_TEXT_READ_TOOL
               and entry.get("outcome") == "succeeded"}
    if not targets:
        return {}
    turn = CodingReceipts(journal, workspace, stream)
    try:
        turn.load_in(db, through=tail)
    except ValueError:
        pages, quotes = {}, {}
    else:
        pages = {page["result_sequence"]: page for page in turn.saved_text_pages.values()}
        quotes = saved_numbered_quote_sources(turn, Path(workspace))
    for sequence, entry in targets.items():
        if page := pages.get(sequence):
            entry["saved_text_page"] = page
        else:
            entry["saved_text_page_unavailable"] = True
    return {span["saved_text"]["receipt"]: span for _, span in quotes.values()}


def project_coding_timeline(rows, needed=(), *, extra_tool_labels=()):
    """Project safe receipt metadata, retaining full bodies only for selected links."""
    entries, receipts, proposals, effect_starts, requests, decisions = {}, {}, {}, {}, {}, {}
    started_at, model_starts = {}, {}
    tail = 0
    for row in rows:
        tail, kind, body = row["seq"], row["kind"], row["body"]
        if kind not in _CODING_LABELS or not isinstance(body, dict):
            continue
        if tail in needed:
            receipts[tail] = (kind, body)
        entry = entries[tail] = {"sequence": tail, "kind": kind}
        step = body.get("step")
        if type(step) is int and step >= 0:
            entry["step"] = step
        if kind == "attempt.started" and type(step) is int and isinstance(reuse := body.get("handoff_feedback_reuse"), dict):
            from wairu.sessions.swarm_feedback_reuse import valid_feedback_reuse

            feedback = reuse.get("feedback")
            if isinstance(feedback, list):
                allowed = {sequence for sequence in feedback if type(sequence) is int and sequence < tail
                           and entries.get(sequence, {}).get("kind") == "tool.result"
                           and entries[sequence].get("step") == step - 1}
                if valid_feedback_reuse(reuse, allowed):
                    entry["handoff_feedback_reuse"] = {key: reuse[key] for key in ("pages", "lines", "saved_bytes")}
        if kind == "attempt.started" and type(step) is int and isinstance(retired := body.get("handoff_source_retirement"), dict):
            from wairu.sessions.swarm_source_retirement import valid_source_retirement

            edit_results = retired.get("edit_results")
            if isinstance(edit_results, list):
                allowed = {sequence for sequence in edit_results if type(sequence) is int and sequence < tail
                           and entries.get(sequence, {}).get("kind") == "tool.result"
                           and 0 <= entries[sequence].get("step", -1) < step}
                if valid_source_retirement(retired, allowed):
                    entry["handoff_source_retirement"] = {key: retired[key] for key in ("pages", "edit_results")}
        if kind == "attempt.started" and type(step) is int:
            from wairu.sessions.swarm_source_retirement import valid_recent_source_retirement

            for field in ("recent_source_retirement", "staged_source_retirement"):
                if not isinstance(retired := body.get(field), dict):
                    continue
                first = step - 1 if field == "staged_source_retirement" else 0
                allowed = {seq for seq, previous in entries.items()
                           if seq < tail and previous["kind"] == "tool.result" and first <= previous.get("step", -1) < step}
                if valid_recent_source_retirement(retired, allowed, allowed):
                    entry[field] = retired
            checked_reads = set()
            for field, tools, items, label in (
                ("live_source_retirement",
                 {"read_file", "read_file_lines", "read_file_ranges", "search_code", "grep"}, dict, "sources"),
                ("live_search_edge_retirement", {"search_code"}, list, "edges"),
            ):
                if not isinstance(live := body.get(field), dict) or not live:
                    continue
                reads = {str(seq) for seq, row in entries.items() if seq < tail and row["kind"] == "tool.result"
                         and 0 <= row.get("step", -1) < step and row.get("outcome") == "succeeded" and row.get("tool") in tools}
                if live.keys() <= reads and all(isinstance(values, items) and values for values in live.values()):
                    checked_reads.update(map(int, live))
                    entry[field] = {"read_results": sorted(map(int, live)), label: sum(len(values) for values in live.values())}
            if checked_reads:
                from wairu.sessions.live_native_sources import valid_live_handoff_retirement

                if valid_live_handoff_retirement(handoff := body.get("live_handoff_source_retirement"), checked_reads):
                    entry["live_handoff_source_retirement"] = {"read_results": handoff["read_results"]}
            from wairu.sessions.live_native_sources import WORKTREE_RETRY_SOURCES

            if (isinstance(sources := body.get(WORKTREE_RETRY_SOURCES), dict) and sources
                    and all(isinstance(source, dict) for source in sources.values())):
                entry[WORKTREE_RETRY_SOURCES] = {
                    "files": len(sources),
                    "missing": sum(source.get("revision") == "missing" for source in sources.values()),
                    "rechecked": "owner_retry_sequence" in body,
                }
        if kind == "attempt.started" and (prior := body.get("prior_live_source_retirement")):
            from wairu.sessions.prior_live_sources import valid_prior_source_retirement

            if valid_prior_source_retirement(prior):
                entry["prior_live_source_retirement"] = prior
        if kind == "attempt.started" and (summary := body.get("summary_source_retirement")):
            from wairu.sessions.summary_source_retirement import valid_summary_retirement

            if valid_summary_retirement(summary):
                entry["summary_source_retirement"] = {
                    key: summary[key] for key in ("entries", "read_positions", "edit_positions", "live_read_positions")
                    if key in summary
                }
        if kind == "attempt.started" and (snapshot := body.get("summary_source_snapshot")):
            from wairu.sessions.summary_source_retirement import valid_summary_snapshot

            if valid_summary_snapshot(snapshot):
                entry["summary_source_snapshot"] = dict(Counter(row["state"] for row in snapshot["checks"].values()))
        if kind in {"check.finish", "check.repair_needed"} and type(source := body.get("result_sequence")) is int and (
            source < tail and entries.get(source, {}).get("kind") == "tool.result"
        ):
            entry["result_sequence"] = source
            if kind == "check.repair_needed" and isinstance(inputs := body.get("inputs"), list):
                entry["unconfirmed_edit_count"] = sum(
                    isinstance(item, dict) and item.get("state") in ("before", "diverged")
                    for item in inputs
                )
        if kind == "review.source_invalidated" and type(source := body.get("result_sequence")) is int:
            read = entries.get(source, {})
            if (source < tail and read.get("kind") == "tool.result" and read.get("step") == step
                    and read.get("tool") == "read_file_lines" and read.get("outcome") == "succeeded"):
                entry["invalidated_read_sequence"] = source
        if kind == "check.checkpoint":
            if isinstance(files := body.get("ready_files"), list):
                entry["ready_files_observed"] = len(files)
            if isinstance(edits := body.get("ready_edits"), list):
                entry["ready_edits_observed"] = len(edits)
            if body.get("independent") is True:
                entry["independent"] = True
            if body.get("before_completion") is True:
                entry["before_completion"] = True
        if kind in ("attempt.settled", "attempt.reconciled") and "step" in entry:
            model_starts.pop(step, None)
            if (body.get("stream_finish_reason") or body.get("buffered_finish_reason")) == "length":
                entry["outcome"] = "output limit reached"
            if draft := body.get("checked_draft_summary"):
                from wairu.sessions.swarm_draft_checks import valid_draft_check_summary

                if valid_draft_check_summary(draft):
                    entry["checked_draft_summary"] = draft
            calls = body.get("calls")
            if isinstance(calls, list):
                identifiers = defaultdict(list)
                for ordinal, call in enumerate(calls, 1):
                    if isinstance(call, dict) and isinstance(wire := call.get("id"), str):
                        name = call.get("name")
                        identifiers[wire].append((ordinal, name if name in extra_tool_labels else _tool_label(name)))
                proposals[step] = (tail, identifiers)
                entry["proposed_tools"] = len(calls)
            rejected = body.get("tool_rejection")
            if (isinstance(rejected, dict) and rejected.get("reason") in ("malformed", "rejected", HOST_TOOL_REJECTION)
                    and type(rejected.get("repair")) is bool):
                entry["tool_rejection"] = {"reason": rejected["reason"], "repair": rejected["repair"]}
                if valid_tool_proposal_issue(issue := rejected.get("issue")) and rejected["reason"] != "malformed":
                    entry["tool_rejection"]["issue"] = issue
        elif kind == "check.local_fallback" and "step" in entry:
            call = body.get("call")
            source = body.get("model_result_sequence")
            if (isinstance(call, dict) and isinstance(call.get("id"), str) and call.get("name") == "run_command"
                    and type(source) is int and source < tail
                    and entries.get(source, {}).get("kind") in ("attempt.settled", "attempt.reconciled")
                    and entries[source].get("step") == step):
                proposals[step] = (tail, {call["id"]: [(1, "run_command")]})
                entry["model_result_sequence"] = source
        elif kind in ("approval.requested", "approval.decided", "effect.started", "tool.result"):
            _project_tool(entry, body, proposals, effect_starts, requests, decisions)
            if kind in ("approval.requested", "effect.started"):
                started_at[tail] = row.get("at")
            start = entry.get("approval_request_sequence") if kind == "approval.decided" else entry.get("effect_start_sequence")
            if (elapsed := journal_elapsed_us(started_at.get(start), row.get("at"))) is not None:
                entry["receipt_elapsed_us"] = elapsed
        elif kind in ("tool_hook.started", "tool_hook.settled"):
            _project_tool(entry, body, proposals, effect_starts, requests, decisions)
            if not _project_tool_hook(entry, body, entries):
                del entries[tail]
                receipts.pop(tail, None)
        elif kind in ("question.resolved", "question.form.resolved", "question.background.resolved"):
            if body.get("state") in ("answered", "expired", "pending"):
                entry["outcome"] = body["state"]
        elif kind == HEADLESS_PROMPT_EVENT and (recall := headless_recall_summary(body)) is not None:
            entry["memory_recall"] = recall
        elif kind == "attempt.not_sent":
            required, available = body.get("required_input_tokens"), body.get("available_input_tokens")
            if type(required) is int and type(available) is int and 0 <= available < required < 2**63:
                entry["context_preflight"] = {"required_input_tokens": required, "available_input_tokens": available}
                if (source := body.get("context_source")) in ("chat_request", "history_handoff", "request_guidance", "inline_images"):
                    entry["context_preflight"]["source"] = source
        elif kind in {"attempt.context_rejected", "attempt.pool_input_refused"}:
            member_refusal = kind == "attempt.pool_input_refused"
            source = model_starts.get(step) if member_refusal else model_starts.pop(step, None)
            if "step" in entry and _same_model_start(entries, source, step):
                entry["original_attempt_sequence"] = source
            if member_refusal or body.get("request_not_sent") is True:
                entry["request_not_sent"] = True
            if isinstance(rejection := body.get("rejection"), dict):
                if member_refusal:
                    entry["context_refused_route"] = {
                        key: value for key, field in (("provider", "provider"), ("configured_instance", "instance"), ("model", "model"))
                        if isinstance(value := rejection.get(field), str) and 0 < len(value) <= 240 and value.isprintable()
                    }
                if api := native_context_api(rejection):
                    entry["context_api"] = api
                if (preparation := rejection.get("preparation_source")) in (
                    "chat_request", "history_handoff", "request_guidance", "tool_feedback",
                ):
                    entry["context_preparation_source"] = preparation
                measured = {key: rejection[key] for key in (
                                "input_tokens", "input_bytes", "context_window", "reserved_tokens", "input_limit",
                            )
                            if type(rejection.get(key)) is int and 0 <= rejection[key] < 2**63}
                if entry.get("request_not_sent") and (counted := counted_context_input(rejection)):
                    measured["counted_input_tokens"] = counted
                elif not entry.get("request_not_sent") and (counts := serving_context_counts(rejection)):
                    measured.update(serving_input_tokens=counts[0], serving_context_window=counts[1])
                if measured:
                    entry["context_rejection"] = measured
                for field in ("image_count", "image_encoded_bytes", "offload_count"):
                    if type(rejection.get(field)) is int and 0 <= rejection[field] <= 2**63 - 1:
                        entry[field] = rejection[field]
        elif kind == "context.retry.prepared" and "step" in entry:
            rejection = body.get("rejection_sequence")
            if type(rejection) is int:
                previous = entries.get(rejection, {})
                if previous.get("kind") == "attempt.context_rejected" and previous.get("step") == step:
                    entry["rejection_sequence"] = rejection
                    active = body.get("active_handoff")
                    handoff = active if isinstance(active, dict) else body.get("handoff")
                    if isinstance(handoff, dict) and isinstance(ids := handoff.get("source_ids"), list):
                        archive = active if isinstance(active, dict) else body
                        projection = "active_history" if archive is active else "history"
                        entry["context_retry"] = {"projection": projection, "source_messages": len(ids)}
                        if isinstance(reads := archive.get("saved_text_reads"), list) and len(reads) <= MAX_SAVED_TEXT_READS:
                            entry["context_retry"]["saved_text_read_count"] = len(reads)
                        if isinstance(commands := archive.get("saved_commands"), list) and len(commands) <= MAX_SAVED_COMMANDS:
                            entry["context_retry"]["saved_command_count"] = len(commands)
                        if isinstance(body.get("feedback"), dict):
                            entry["context_retry"]["tool_results"] = len(body["feedback"])
                    elif isinstance(body.get("feedback"), dict):
                        entry["context_retry"] = {"projection": "feedback", "tool_results": len(body["feedback"])}
                    elif isinstance(body.get("target"), str):
                        entry["context_retry"] = {"projection": "route"}
        elif kind == "context.retry.stopped":
            entry["context_retry_stop"] = project_context_retry_stop(
                body.get("code"), body.get("reason"), not_sent=body.get("not_sent"),
            )
            if _same_model_start(entries, source := body.get("attempt_sequence"), step):
                entry["original_attempt_sequence"] = source
        elif kind in TOOL_COMPACTION_EVENTS and "step" in entry:
            preflight = body.get("preflight_sequence")
            if type(preflight) is int and preflight < tail:
                refusal = entries.get(preflight, {})
                if (refusal.get("kind") == "attempt.not_sent" and refusal.get("step") == step
                        and (kind != REQUEST_TOOL_COMPACTION
                             or refusal.get("context_preflight", {}).get("source") == "chat_request")):
                    entry["preflight_sequence"] = preflight
        elif kind == "recovery.blocked":
            state = body.get("state")
            if isinstance(state, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,47}", state):
                entry["recovery_state"] = state
            source = body.get("attempt_sequence")
            failure = body.get("provider_failure")
            if (
                state == "provider_outcome_unknown" and _same_model_start(entries, source, step)
                and model_starts.get(step) == source and unconfirmed_buffered_failure(failure)
            ):
                entry["original_attempt_sequence"] = source
                entry["provider_failure"] = failure
        elif kind == "worker.edit_reminder" and "step" in entry:
            source = body.get("reply_sequence")
            if type(source) is int and (reply := entries.get(source)) and (
                reply.get("kind") in ("attempt.settled", "attempt.reconciled") and reply.get("step") == step - 1
            ):
                entry["reply_sequence"] = source
        elif kind == "turn.opened":
            if type(opening_reads := body.get("required_edit_opening_read_rounds")) is int and opening_reads >= 0:
                entry["required_edit_opening_read_rounds"] = opening_reads
            if type(read_rounds := body.get("edit_focus_read_rounds")) is int and read_rounds >= 0:
                entry["edit_focus_read_rounds"] = read_rounds
            if type(reasoning := body.get("reasoning_tokens")) is int and 0 < reasoning:
                total = body.get("max_output_tokens")
                if type(total) is int and reasoning < total:
                    entry["worker_generation_budget"] = {"max_output_tokens": total, "reasoning_tokens": reasoning}
        elif kind == "turn.closed":
            if evidence := body.get("read_evidence"):
                from wairu.sessions.swarm_evidence import read_evidence_summary

                entry["read_evidence"] = read_evidence_summary(evidence)
            if type(limit := body.get("tool_round_limit_reached")) is int and limit > 0:
                entry["tool_round_limit_reached"] = limit
            if body.get("output_truncated") is True:
                entry["outcome"] = "answer incomplete"
            if body.get("tool_stop") == TOOL_SYNTHESIS_EMPTY:
                entry["outcome"] = "final reply remained empty"
        elif kind == "feedback.offloaded" and (offload := feedback_offload_metadata(body)):
            entry["feedback_offload"] = offload
            if offload.get("reader") == "owner":
                entry["outcome"] = "retained output available to the operator"
        elif kind == "tools.stalled":
            if body.get("reason") == TOOL_READ_STALLED:
                entry["stall_reason"] = TOOL_READ_STALLED
            elif body.get("reason") == TOOL_MIXED_STALLED:
                entry["stall_reason"] = TOOL_MIXED_STALLED
            elif body.get("reason") in TOOL_CYCLE_STALL_REASONS:
                length = body.get("cycle_length")
                if type(length) is int and length in (2, 3):
                    entry.update(stall_reason=body["reason"], cycle_length=length)
        if kind in ("attempt.reconciled", "attempt.owner_retry", "attempt.undispatched_retry", "attempt.capacity_retry",
                    "attempt.throttled_retry", "attempt.idle_retry", "attempt.buffered_retry", "attempt.buffered_unsent_retry"):
            source = body.get("attempt_sequence")
            if _same_model_start(entries, source, step):
                entry["original_attempt_sequence"] = source
                if kind == "attempt.throttled_retry" and type(body.get("retry_at_ms")) is int:
                    entry["retry_at_ms"] = body["retry_at_ms"]
                if kind == "attempt.buffered_retry" and buffered_retry_failure(body.get("failure")):
                    entry["provider_failure"] = body["failure"]
                if kind == "attempt.buffered_unsent_retry" and body.get("transport_scope") in ("connect", "pool"):
                    entry["transport_scope"] = body["transport_scope"]
                if kind == "attempt.owner_retry" and type(generation := body.get("retry_generation")) is int and generation > 1:
                    entry["retry_generation"] = generation
        if kind in ("attempt.started", "attempt.owner_retry", "attempt.retry_transport", "attempt.capacity_retry"):
            if type(timeout := body.get("http_read_timeout")) is int and 0 < timeout <= 2**31 - 1:
                entry["http_read_timeout"] = timeout
        if (kind == "attempt.started" and type(size := body.get("feedback_guidance_bytes")) is int
                and 0 < size <= MAX_GUIDANCE_BYTES):
            entry["feedback_guidance_bytes"] = size
        if (kind == "attempt.started" and type(size := body.get("findings_guidance_bytes")) is int
                and 0 < size <= MAX_GUIDANCE_BYTES):
            entry["findings_guidance_bytes"] = size
        if kind == "turn.opened":
            if body.get("finding_correction_answer_only") is True:
                entry["finding_correction_answer_only"] = True
            if body.get("required_read_tool_opening") is True:
                entry["required_read_tool_choice"] = "opening"
            elif body.get("required_read_tool_repair") is True:
                entry["required_read_tool_choice"] = "repair"
            if "required_read_tool_choice" in entry:
                entry["required_read_tool"] = ("read_file_ranges" if body.get("required_read_tool_opening_batch") is True
                                               else "read_file_lines")
        if kind in ("context.pressure", *ROLLING_COMPACTION_EVENTS, *ROLLING_SKIP_EVENTS):
            entry.update(context_pressure_fields(body))
        if kind in ROLLING_TOKENIZER_FALLBACK_EVENTS:
            reason = body.get("reason")
            if isinstance(reason, str) and reason in ROLLING_TOKENIZER_FALLBACK_REASONS:
                entry["reason"] = reason
        if kind == "attempt.started":
            if "step" in entry:
                model_starts[step] = tail
            context_retry = body.get("context_retry_sequence")
            if "step" in entry and type(context_retry) is int:
                recovery = entries.get(context_retry, {})
                if recovery.get("kind") == "context.retry.prepared" and recovery.get("step") == step and "rejection_sequence" in recovery:
                    entry["context_retry_sequence"] = context_retry
            inherited_cut = body.get("context_handoff_sequence")
            if "step" in entry and type(inherited_cut) is int and type(context_retry) is int and inherited_cut < context_retry:
                history_retry = entries.get(inherited_cut, {})
                if (history_retry.get("kind") == "context.retry.prepared" and history_retry.get("step", step) < step
                        and history_retry.get("context_retry", {}).get("projection") == "history"):
                    entry["context_handoff_sequence"] = inherited_cut
            schema_recovery = body.get("tool_schema_sequence")
            if "step" in entry and type(schema_recovery) is int and schema_recovery < tail:
                recovery = entries.get(schema_recovery, {})
                if (recovery.get("kind") in TOOL_COMPACTION_EVENTS
                        and "preflight_sequence" in recovery and recovery["step"] <= step):
                    entry["tool_schema_sequence"] = schema_recovery
            if body.get("worker_synthesis") in ("tool_limit", "empty_reply_redraft", "checked_draft_summary"):
                entry["worker_synthesis"] = body["worker_synthesis"]
            pressure = body.get("pressure_sequence")
            if type(pressure) is int and entries.get(pressure, {}).get("kind") in (
                "context.pressure", *ROLLING_COMPACTION_EVENTS, INTERACTIVE_COMPACTION_SKIPPED, WORKER_COMPACTION_SKIPPED,
            ):
                entry["pressure_sequence"] = pressure
            active_cut = body.get("rolling_cut_sequence")
            if type(active_cut) is int and "step" in entry:
                projection = entries.get(active_cut, {})
                recovered = (projection.get("context_retry", {}).get("projection") == "active_history"
                             and type(context_retry) is int and active_cut <= context_retry and projection["step"] <= step)
                if recovered or projection.get("kind") == INTERACTIVE_COMPACTION_EVENT:
                    entry["rolling_cut_sequence"] = active_cut
                if recovered:
                    if context_retry == active_cut:
                        entry["context_retry_sequence"] = context_retry
                    if pressure == active_cut:
                        entry["pressure_sequence"] = pressure
            retry_sequence = body.get("owner_retry_sequence")
            if type(retry_sequence) is int:
                retry = entries.get(retry_sequence, {})
                if (retry.get("kind") in ("attempt.owner_retry", "attempt.undispatched_retry", "attempt.capacity_retry",
                                           "attempt.throttled_retry", "attempt.idle_retry", "attempt.buffered_retry",
                                           "attempt.buffered_unsent_retry")
                    and retry.get("step") == step and "original_attempt_sequence" in retry):
                    entry["retry_sequence"] = retry_sequence
                    entry["prior_start_sequence"] = retry["original_attempt_sequence"]
    return entries, receipts, tail


def _same_model_start(entries, sequence, step):
    if type(sequence) is not int:
        return False
    original = entries.get(sequence, {})
    return original.get("kind") == "attempt.started" and type(step) is int and original.get("step") == step


def _project_tool(entry, body, proposals, effect_starts, requests, decisions):
    kind = entry["kind"]
    result = body.get("result") if kind == "tool.result" else None
    wire = result.get("call_id") if isinstance(result, dict) else body.get("call_id")
    if isinstance(wire, str) and entry.get("step") in proposals:
        source, calls = proposals[entry["step"]]
        candidates = calls.get(wire, ())
        if len(candidates) == 1:
            entry["proposal_sequence"] = source
            entry["invocation"], entry["tool"] = candidates[0]
            identity = (source, entry["invocation"])
            if kind == "approval.requested":
                requests[identity] = entry["sequence"]
            elif kind == "approval.decided":
                decisions[identity] = entry["sequence"]
                if identity in requests:
                    entry["approval_request_sequence"] = requests[identity]
            elif kind == "effect.started":
                effect_starts[identity] = entry["sequence"]
            if kind in ("effect.started", "tool.result") and identity in decisions:
                entry["approval_sequence"] = decisions[identity]
            if kind == "tool.result" and identity in effect_starts:
                entry["effect_start_sequence"] = effect_starts[identity]
    if kind == "approval.decided" and type(body.get("approved")) is bool:
        entry["outcome"] = "granted" if body["approved"] else "denied"
        if body["approved"] and body.get("source") in (WORKSPACE_EDIT_PERMISSION, SHELL_GRANT_SOURCE):
            entry["approval_source"] = body["source"]
    if kind != "tool.result" or not isinstance(result, dict):
        return
    tool = result.get("tool_name")
    entry.setdefault("tool", _tool_label(tool))
    entry.update(tool_error_summary(result))
    if body.get("executed") is False:
        entry["outcome"] = "skipped"
    elif body.get("executed") is True and isinstance(tool, str):
        entry["outcome"] = "succeeded" if tool_outcome_ok(tool, result) else "failed"
        entry.update(source_range_summary(tool, result))
        payload = result.get("result")
        if shell_detached(tool, result):
            entry.update(outcome="detached", job_id=payload["job_id"])
        entry.update(shell_exit_details(tool, result))
        if body.get("shell_completion") == entry.get("effect_start_sequence"):
            entry.update(recorded_shell_usage(body))


def _project_tool_hook(entry, body, entries):
    phase = body.get("phase")
    if phase not in ("pre_tool", "post_tool") or "proposal_sequence" not in entry:
        return False
    starting = entry["kind"] == "tool_hook.started"
    link = body.get("source_sequence" if starting else "started_sequence")
    if type(link) is not int or not 0 < link < entry["sequence"]:
        return False
    source = entries.get(link, {})
    if (
        source.get("proposal_sequence") != entry["proposal_sequence"]
        or source.get("invocation") != entry["invocation"]
    ):
        return False
    if starting:
        before_tool = phase == "pre_tool"
        if (
            source.get("kind") != ("effect.started" if before_tool else "tool.result")
            or "hook_start_sequence" in source
            or (not before_tool and source.get("outcome") not in ("succeeded", "failed", "detached"))
        ):
            return False
        source["hook_start_sequence"] = entry["sequence"]
        entry["hook"] = {"phase": phase, "state": "unconfirmed", "source_sequence": link}
    else:
        start = source.get("hook", {})
        outcome = body.get("outcome")
        if (
            source.get("kind") != "tool_hook.started" or start.get("phase") != phase
            or start.get("state") != "unconfirmed" or not valid_hook_outcome(phase, outcome)
        ):
            return False
        start.update(state="settled", settled_sequence=entry["sequence"])
        entry["hook"] = {"phase": phase, "source_sequence": start["source_sequence"], "started_sequence": link,
                         **outcome}
    return True


def project_timeline_capture(number, report, marks, entries, receipts, *, input_origin=None, source_root=None,
                             handoff_sources=None, saved_sources=None):
    def event(sequence):
        if sequence not in receipts:
            raise ValueError("Receipt outside the captured journal snapshot")
        return receipts[sequence]

    council = "council_id" in report
    worker = report.get("worker")
    routes = defaultdict(list)
    attempts = report.get("provider_attempts", ())
    for index, attempt in enumerate(attempts, 1):
        key = council_route_scope(attempt) if council else attempt["attempt"]
        routes[key].append({
            "number": index, "route": attempt["route_ordinal"],
            "instance": attempt["configured_instance"] or attempt["provider"],
            "model": attempt["model"], "outcome": attempt["outcome"],
            **({key: attempt[key] for key in ("round", "brief_revision", "participant", "seat", "attempt")
                if key in attempt} if council else {}),
            **({"status_code": attempt["status_code"]} if "status_code" in attempt else {}),
            **({"native_input": attempt["native_input"]} if "native_input" in attempt else {}),
            **({"http": _timeline_http(attempt["http"])} if (worker or council) and "http" in attempt else {}),
        })
    unavailable, model_attempts, model_cursors = [], set(), set()
    for mark in marks:
        kind, sequence = mark["kind"], mark["journal_seq"]
        observation = {"capture": number, "kind": kind, "trace_sequence": mark["trace_sequence"]}
        try:
            accounting_recovery = kind == ACCOUNTING_LOOKUP and mark["source"] == "recovery"
            if worker and sequence <= worker["after"] and not accounting_recovery:
                raise ValueError("Receipt predates this worker capture")
            if council:
                entry = entries.get(sequence)
                if entry is None:
                    raise ValueError("Council receipt outside the captured journal snapshot")
                if kind == ACCOUNTING_LOOKUP:
                    if not entry.get("managed_accounting") or entry.get("round") != mark["step"] + 1:
                        raise ValueError("Accounting lookup link differs from the admitted council request")
                    observation["accounting"] = lookup_fields(mark)
                    scope = None
                else:
                    scope = verify_council_mark(entry, mark)
                if scope is not None:
                    if scope in model_attempts:
                        raise ValueError("Duplicate council participant start in this capture")
                    model_attempts.add(scope)
                    observation["routes"] = routes.pop(scope, [])
            elif kind == "attempt.started":
                if (mark["attempt"] in model_attempts or sequence in model_cursors
                    or not _same_model_start(entries, sequence, mark["step"])
                    or (worker and entries[sequence]["generation"] != worker["generation"])):
                    raise ValueError("Model start link differs from the recorded step")
                model_attempts.add(mark["attempt"])
                model_cursors.add(sequence)
                observation["routes"] = routes.pop(mark["attempt"], [])
                if handoff_sources is not None and (ancestry := mark.get("handoff_ancestry")):
                    handoffs = report.get("prepared_handoffs", {})
                    for route in observation["routes"]:
                        provider = attempts[route["number"] - 1]["provider_attempt"]
                        if handoff := handoff_sources(ancestry, handoffs.get(provider), start=event(sequence)[1]):
                            route["prepared_handoff"] = handoff
                if cursor := mark.get("headless_prompt_sequence"):
                    if event(sequence)[1].get("headless_prompt_sequence") == cursor and event(cursor)[0] == HEADLESS_PROMPT_EVENT:
                        observation["headless_prompt_sequence"] = cursor
                        for route in observation["routes"]:
                            provider = attempts[route["number"] - 1]
                            route["prepared_system"] = provider.get("headless_system") or {"status": (
                                "refused_before_adapter" if "required_input_tokens" in provider
                                else "unavailable" if "adapter_entered" in provider["phases"] else "adapter_entry_unobserved"
                            )}
                    else:
                        observation["headless_prompt_unavailable"] = True
                if "feedback_basis" in mark:
                    try:
                        basis = verify_feedback_basis(
                            mark["feedback_basis"], entries[sequence], entries, receipts, source_root=source_root,
                        )
                    except ValueError:
                        observation["feedback_basis"] = {"status": "unavailable"}
                    else:
                        observation["feedback_basis"] = basis
                        for route in observation["routes"]:
                            route["prepared_feedback"] = feedback_route(
                                attempts[route["number"] - 1], basis, saved_sources=saved_sources,
                            )
                if worker and input_origin is not None and "worker_input_basis" in mark:
                    try:
                        start = event(sequence)[1]
                        basis = verify_worker_input_basis(
                            mark["worker_input_basis"], entries[sequence], entries, start, input_origin, worker["iteration"],
                        )
                    except ValueError:
                        observation["input_basis"] = {"status": "unavailable"}
                    else:
                        if basis["inbox_sequences"]:
                            basis["inbox_delivery"] = entries[sequence].get("inbox_delivery", {"status": "unavailable"})
                        observation["input_basis"] = basis
                        sources = (worker_source_ranges(basis, receipts, source_root, saved_sources=saved_sources)
                                   if source_root is not None else None)
                        for route in observation["routes"]:
                            route["prepared_inputs"] = worker_route_inputs(
                                attempts[route["number"] - 1], basis, source_ranges=sources,
                            )
            elif kind == ACCOUNTING_LOOKUP:
                if (not _same_model_start(entries, sequence, mark["step"])
                        or (event(sequence)[1].get("completion") or {}).get("spend") is not True):
                    raise ValueError("Accounting lookup link differs from the admitted request")
                if worker:
                    started_generation = entries[sequence]["generation"]
                    if started_generation > worker["generation"] or (
                        not accounting_recovery and started_generation != worker["generation"]
                    ):
                        raise ValueError("Accounting lookup link differs from the worker generation")
                observation["accounting"] = lookup_fields(mark)
            elif kind in _RECEIPT_TARGETS:
                actual, _ = event(sequence)
                if actual != _RECEIPT_TARGETS[kind] or (
                    kind == "attempt.reconciled" and "original_attempt_sequence" not in entries[sequence]
                ):
                    raise ValueError("Receipt does not identify the observed boundary")
            else:
                detail = verify_effect_link(event, mark)
                observation["disposition"] = detail["disposition"]
        except ValueError:
            unavailable.append({**observation, "journal_sequence": sequence})
        else:
            entries[sequence].setdefault("observed_in", []).append(observation)
    counts = report.get("provider_capture")
    return {
        "number": number, "run": report["run"], "closed": report["closed"],
        **({"path": report["registered_path"]} if "registered_path" in report else {}),
        **({"exit_code": report["exit_code"]} if "exit_code" in report else {}),
        "missing_file_events": report["missing_events"],
        "missing_provider_observations": counts["missing_observations"] if counts is not None else None,
        "unavailable_provider_calls": len(counts["unavailable_calls"]) if counts is not None else None,
        "unlinked_routes": [route for group in routes.values() for route in group],
        "unavailable_links": unavailable,
        **({"unlinked_http_attempts": len(report.get("unlinked_http_attempts", ()))} if worker else {}),
        **({"http_bodies": report["http_bodies"]} if (worker or council) and "http_bodies" in report else {}),
    }


def _timeline_http(http):
    return {
        "status": http["status"], "missing_observations": http["missing_observations"],
        "exchange_limit": http["exchange_limit"],
        "exchanges": [
            {"exchange": row["exchange"], "status_code": row["response"].get("status_code"),
             "state": row["response"]["state"]} for row in http["exchanges"]
        ],
    }


def inspect_timeline(paths: list[Path], *, journal: SessionJournal, workspace: str, council_id: str | None = None) -> dict:
    if not paths and council_id is None:
        raise ValueError("Choose at least one private trace file")
    captures = [read_timeline_capture(path) for path in paths]
    return _inspect_timeline(captures, journal=journal, workspace=workspace, stream=council_id,
                             category="council" if council_id is not None else None)


def inspect_registered_council_timeline(journal, workspace, council):
    limit = 16
    saved = recorded_council_captures(journal, workspace, council, limit=limit + 1)
    captures, unavailable = [], []
    for item in reversed(saved[:limit]):
        try:
            report, marks = read_timeline_capture(item.path, binding=item.binding)
        except (OSError, ValueError) as exc:
            unavailable.append({"run": item.binding.run_id,
                                "state": "missing" if isinstance(exc, FileNotFoundError) else "unavailable"})
        else:
            captures.append(({**report, "registered_path": str(item.path)}, marks))
    report = _inspect_timeline(captures, journal=journal, workspace=workspace, stream=council, category="council")
    report["catalog"] = {"unavailable": unavailable, "truncated": len(saved) > limit}
    return report


def _inspect_timeline(captures, *, journal, workspace, stream=None, category=None):
    if any("worker" in report for report, _ in captures):
        raise ValueError("Use swarm timeline BATCH --capture FILE for recorded worker captures")
    if category is None:
        first = captures[0][0]
        category = ("council" if "council_id" in first else
                    DARWIN_RECORDING if "darwin_timeline" in first else "coding")
    field = "council_id" if category == "council" else "turn_id"
    if stream is None:
        stream = captures[0][0][field]
    if any(report.get(field) != stream for report, _ in captures):
        kind = "council" if category == "council" else "coding turn"
        raise ValueError(f"Every trace must identify the same recorded {kind}")
    if len({report["run"] for report, _ in captures}) != len(captures):
        raise ValueError("Choose each trace capture once")
    if category == DARWIN_RECORDING:
        return inspect_darwin_turn_timeline(journal, workspace, stream, captures, describe_http=_timeline_http)
    needed = set().union(*(timeline_sequences(marks) for _, marks in captures))
    entries, receipts, tail, workflow, saved_sources = _journal_timeline(journal, workspace, stream, category, needed)
    sources = [project_timeline_capture(index, report, marks, entries, receipts, saved_sources=saved_sources,
                                        source_root=Path(workspace) if category == "coding" else None)
               for index, (report, marks) in enumerate(captures, 1)]
    return {"schema": "wairu.trace.timeline.v1", field: stream, "journal_tail": tail,
            "captures": sources, "events": list(entries.values()),
            **({"workflow": workflow} if workflow is not None else {})}


def inspect_local_timeline(paths: list[Path], *, turn_id: str | None = None, parent: str | None = None) -> dict:
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    if turn_id is None:
        return inspect_timeline(paths, journal=journal, workspace=workspace)
    try:
        turn = uuid.UUID(turn_id).hex
    except ValueError:
        raise ValueError("Give a recorded coding turn ID with --turn") from None

    limit = 16
    saved = recorded_turn_captures(journal, workspace, turn, parent=parent, limit=limit + 1)
    category = DARWIN_RECORDING if find_darwin_recording(turn, include_interactive=True) is not None else "coding"
    captures, unavailable = [], []
    for item in reversed(saved[:limit]):
        try:
            report, marks = read_timeline_capture(item.path, binding=item.binding)
            if category == DARWIN_RECORDING:
                report["registered_path"] = str(item.path)
            captures.append((report, marks))
        except (OSError, ValueError) as exc:
            unavailable.append({"run": item.binding.run_id,
                                "state": "missing" if isinstance(exc, FileNotFoundError) else "unavailable"})
    explicit = [read_timeline_capture(path) for path in paths]
    if len({report["run"] for report, _ in explicit}) != len(explicit):
        raise ValueError("Choose each trace capture once")
    auto_runs = {report["run"] for report, _ in captures}
    captures.extend((report, marks) for report, marks in explicit
                    if report["run"] not in auto_runs or report.get("turn_id") != turn or "worker" in report)
    report = _inspect_timeline(captures, journal=journal, workspace=workspace, stream=turn, category=category)
    report["catalog"] = {"unavailable": unavailable, "truncated": len(saved) > limit}
    return report


def conversation_timeline_turn(journal, workspace, conversation: str | None) -> str:
    """Open the pending recorded turn, or the newest turn owned by the current conversation."""
    if not conversation:
        raise ValueError("No open Wairu conversation")
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            turn = pending_interactive_in(db, workspace, conversation)
            if turn is None or conversation_parent(db, workspace, turn) != conversation:
                row = db.execute(
                    f"""SELECT s.id FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                        WHERE s.workspace=? AND s.parent=?
                          AND (({INTERACTIVE_TURN}) OR (s.category=? AND opening.kind='darwin.opened'))
                        ORDER BY opening.rowid DESC LIMIT 1""",
                    (workspace, conversation, INTERACTIVE_DARWIN_RECORDING),
                ).fetchone()
                turn = row["id"] if row else None
    except (FileNotFoundError, UninitializedJournal):
        turn = None
    if turn is None:
        raise ValueError("No recorded coding turns in this conversation.")
    return turn


def inspect_conversation_timeline(conversation: str | None) -> dict:
    turn = conversation_timeline_turn(default_journal(), str(Path.cwd().resolve()), conversation)
    return inspect_local_timeline([], turn_id=turn, parent=conversation)


def focus_coding_timeline(report: dict) -> int:
    """Choose a receipt with actionable evidence, or the latest boundary when there is no failure."""
    events = report["events"]
    for index in range(len(events) - 1, -1, -1):
        entry = events[index]
        routes = entry.get("provider_diagnostics", {}).get("routes", ())
        if (entry["kind"] in {"attempt.not_sent", "attempt.context_rejected", "context.retry.stopped", "tools.stalled"}
                or entry.get("outcome") in {"failed", "denied", "output limit reached", "answer incomplete"}
                or entry.get("hook", {}).get("state") in {"nonzero", "timeout", "unavailable", "unconfirmed"}
                or entry.get("error_code")
                or any(route["outcome"] in {"failed", "schedule_denied", "schedule_release_failed", "budget_denied"}
                       for route in routes)):
            return len(report["captures"]) + index
    return max(0, len(report["captures"]) + len(events) - 1)


def inspect_trace_timeline_command(parts: list[str], *, conversation: str | None) -> dict:
    if not parts:
        return inspect_conversation_timeline(conversation)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--turn")
    parser.add_argument("--capture", action="append", type=Path, default=[])
    try:
        args, unknown = parser.parse_known_intermixed_args(parts)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from None
    if unknown or not (args.paths or args.capture or args.turn):
        raise ValueError("Use /trace timeline FILE [FILE ...] or /trace timeline --turn TURN_ID [--capture FILE]")
    if args.turn is not None and not conversation:
        raise ValueError("No open Wairu conversation")
    return inspect_local_timeline(args.paths + args.capture, turn_id=args.turn, parent=conversation)


def inspect_local_council_timeline(
    council_id: str, captures: list[Path] | None = None, *, recorded_captures=False,
) -> dict:
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    if recorded_captures:
        if captures:
            raise ValueError("Choose either registered captures or explicit capture files")
        return inspect_registered_council_timeline(journal, workspace, uuid.UUID(council_id).hex)
    return inspect_timeline(captures or [], journal=journal, workspace=workspace, council_id=council_id)


def _format_route(route):
    target = "/".join(part for part in (route["instance"], route["model"]) if part) or "unknown provider"
    text = f"Route {route['route']} · {target} · {route['outcome']}"
    if status := format_provider_status(route):
        text += f" · {status}"
    if type(route.get("messages")) is int and type(route.get("tools")) is int:
        text += f" · {route['messages']} messages · {route['tools']} tools"
    if type(route.get("duration_ns")) is int:
        text += f" · {route['duration_ns'] / 1_000_000:,.1f} ms"
    if native := route.get("native_input"):
        from wairu.sessions.recorded_provider import format_native_input

        text += f"\n      Prepared wire input · {format_native_input(native)}"
    if http := route.get("http"):
        if http["exchanges"]:
            for exchange in http["exchanges"]:
                code = f" · {exchange['status_code']}" if exchange["status_code"] is not None else ""
                text += f"\n      HTTP exchange {exchange['exchange']}{code} · {exchange['state']}"
        else:
            text += f"\n      HTTP · {http['status'].replace('_', ' ')}"
        if http["missing_observations"]:
            text += f"\n      HTTP observations missing · {http['missing_observations']}"
        if http["exchange_limit"]:
            text += "\n      HTTP exchange limit reached"
    if prepared := route.get("prepared_inputs"):
        text += "\n" + "\n".join(format_worker_route_inputs(prepared))
    if handoff := route.get("prepared_handoff"):
        text += (f"\n      Handoff #{handoff['sequence']} ({handoff['scope']}) · "
                 f"{handoff['status'].replace('_', ' ')}")
        if "position" in handoff:
            text += f" · message {handoff['position']}"
        for span in handoff.get("source_ranges", ()):
            text += "\n" + "\n".join(format_prepared_source_range(span))
        if omitted := handoff.get("omitted_ranges"):
            text += f"\n        Additional source ranges · {omitted}"
    if feedback := route.get("prepared_feedback"):
        text += "\n" + "\n".join(format_feedback_route(feedback))
    if system := route.get("prepared_system"):
        text += f"\n      Saved system prompt · {system['status'].replace('_', ' ')}"
        if system.get("position") is not None:
            text += f" · input {system['position']}"
    return text


def timeline_title(report):
    subject = "Council" if "council_id" in report else "Darwin turn" if report.get("engine") == "darwin" else "Coding turn"
    title = f"{subject} timeline · {len(report['captures'])} captures · journal through #{report['journal_tail']}"
    catalog = report.get("catalog", {})
    if catalog.get("unavailable"):
        title += f" · {len(catalog['unavailable'])} registered captures unavailable"
    if catalog.get("truncated"):
        title += " · latest 16 registered captures considered"
    return title


def format_timeline_capture(capture):
    if source := capture.get("source_state"):
        worker = capture["worker"]
        label = f"Batch {capture['batch_number']} · " if "batch_number" in capture else ""
        return (f"{label}Capture {capture['number']} · {source}\n"
                f"  Member {worker['member']} · generation {worker['generation']} · iteration {worker['iteration']}\n"
                f"  Source {capture['path']!r}")
    state = "closed" if capture["closed"] else "open or interrupted"
    lines = [f"Capture {capture['number']} · {state} · {capture['missing_file_events']} missing file events"]
    if "exit_code" in capture:
        lines[0] += f" · exit {capture['exit_code']}"
    if "batch_number" in capture:
        lines[0] = f"Batch {capture['batch_number']} · {lines[0]}"
    if path := capture.get("path"):
        lines.append(f"  Source {path!r}")
    if worker := capture.get("worker"):
        lines.append(f"  Member {worker['member']} · origin {worker['origin']} · iteration {worker['iteration']}")
        lines.append(f"  Generation {worker['generation']} · batch start #{capture['batch_start_sequence']} · "
                     f"worker journal after #{worker['after']}")
    if retention := capture.get("http_bodies"):
        expires = datetime.fromtimestamp(retention["expires_at"], UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        lines.append(f"  Private HTTP body retention requested · expires {expires}")
    missing = capture["missing_provider_observations"]
    if missing is None:
        lines.append("  Provider observations unavailable in source schema")
    elif missing or capture["unavailable_provider_calls"]:
        lines.append(f"  {missing} missing provider observations · "
                     f"{capture['unavailable_provider_calls']} calls without provider observation")
    if capture["unlinked_routes"]:
        lines.append(f"  {len(capture['unlinked_routes'])} provider routes without a verified journal start")
        for route in capture["unlinked_routes"]:
            if "participant" in route:
                participant = f"seat {route['seat']}" if "seat" in route else "facilitator"
                lines.append(f"    Round {route['round']} · brief {route['brief_revision']} · "
                             f"{participant} · attempt {route['attempt']}")
            lines.append(f"    {_format_route(route)}")
    if capture.get("unlinked_http_attempts"):
        lines.append(f"  {capture['unlinked_http_attempts']} HTTP observations without a provider route")
    if capture["unavailable_links"]:
        lines.append(f"  {len(capture['unavailable_links'])} unavailable journal links")
        for link in capture["unavailable_links"]:
            lines.append(f"    Trace #{link['trace_sequence']} · journal #{link['journal_sequence']} · "
                         f"{_OBSERVATIONS[link['kind']]}")
    if darwin := capture.get("darwin_timeline"):
        from wairu.sessions.trace_darwin import format_darwin_timeline
        from wairu.sessions.trace_tool_calls import describe_tool_call, tool_call_timings

        lines.extend(f"  {line}" for line in format_darwin_timeline(darwin).splitlines())
        calls = capture["tool_calls"]
        if len(calls) > 12:
            lines.append("  Showing the latest 12 observed tool calls")
        for call in calls[-12:]:
            lines.append(f"  {describe_tool_call(call)}")
            if link := call.get("journal"):
                details = [f"Review #{link['review_at']}"]
                if "model_call" in link:
                    details.insert(0, f"Darwin model call {link['model_call']} · request #{link['attempt_at']}")
                if "effect_at" in link:
                    details.append(f"Effect #{link['effect_at']}")
                lines.append("    " + " · ".join(details))
            lines.extend(f"    {detail}" for detail in tool_call_timings(call))
    return "\n".join(lines)


def format_timeline_entry(entry):
    if entry["kind"] == DARWIN_SHELL_EXIT:
        lines = format_darwin_shell_exit(entry["shell_exit"])
        if entry["recovered"]:
            lines[0] += " · recovered"
        return "\n".join(lines)
    label = ("Required check requested before completion" if entry.get("before_completion")
             else _LABELS[entry["kind"]])
    if offload := entry.get("feedback_offload"):
        label = ("File and shell feedback offloaded" if offload["file_results"] and offload["shell_results"]
                 else "File feedback offloaded" if offload["file_results"] else "Shell feedback offloaded")
    if entry.get("stall_reason") == TOOL_READ_STALLED:
        label = "Unchanged local reads stopped the loop"
    elif entry.get("stall_reason") == TOOL_MIXED_STALLED:
        label = "Repeated failures with unchanged reads stopped the loop"
    elif entry.get("stall_reason") == TOOL_READ_CYCLE_STALLED:
        label = f"Repeated {entry['cycle_length']}-round read cycle stopped the loop"
    elif entry.get("stall_reason") == TOOL_FAILURE_CYCLE_STALLED:
        label = f"Repeated {entry['cycle_length']}-round failure cycle stopped the loop"
    if rejected := entry.get("tool_rejection"):
        label = "Host rejected tool proposal" if rejected["reason"] == HOST_TOOL_REJECTION else "Tool proposal rejected"
        label += " · correction scheduled" if rejected["repair"] else " · turn stopped"
    if entry["kind"] == "attempt.context_rejected" and entry.get("request_not_sent") is True:
        label = (
            "Estimated native input limit before send" if "input_limit" in entry.get("context_rejection", {})
            else "Native image limit before send"
        )
    if entry.get("context_preparation_source"):
        label = "Required input overflow during preparation"
    if route := entry.get("context_refused_route"):
        instance = route.get("configured_instance") or route.get("provider")
        label += " · " + ":".join(part for part in (instance, route.get("model")) if part)
    if api_label := native_context_api_label(entry.get("context_api")):
        label += f" · {api_label}"
    if phase := entry.get("worker_synthesis"):
        label = {
            "tool_limit": "Tools-disabled final answer",
            "empty_reply_redraft": "Redraft empty final reply",
            "checked_draft_summary": "Retry checked draft summary",
        }[phase]
    title = f"Journal #{entry['sequence']} · {label}"
    for key, label in (("step", "step "), ("invocation", "call "), ("tool", ""), ("outcome", ""), ("error_code", "")):
        if key in entry:
            title += f" · {label}{entry[key]}"
    for key, label in (("round", "round "), ("brief_revision", "brief "), ("ordinal", "seat "),
                       ("attempt", "attempt "), ("action", "")):
        if key in entry:
            title += f" · {label}{entry[key]}"
    if "exit_code" in entry:
        title += f" · shell exit {entry['exit_code']}" + (" · timed out" if entry["timed_out"] else "")
    lines = [title]
    if "feedback_guidance_bytes" in entry:
        lines.append(f"  Request-local tool feedback guidance · {entry['feedback_guidance_bytes']:,} B")
    if "findings_guidance_bytes" in entry:
        lines.append(f"  Joined source evidence · {entry['findings_guidance_bytes']:,} B")
    if choice := entry.get("required_read_tool_choice"):
        reader = entry.get("required_read_tool", "read_file_lines")
        lines.append(f"  Required numbered reader · {choice} · {reader}")
    if offload:
        lines.append(f"  {format_feedback_offload(offload)}")
    if page := entry.get("saved_text_page"):
        lines.append(f"  {format_saved_text_range(page)}")
    elif entry.get("saved_text_page_unavailable"):
        lines.append("  Historical text range evidence unavailable")
    if evidence := entry.get("read_evidence"):
        lines.append(f"  Required reads · {evidence['covered']}/{evidence['total']} ranges verified")
    if "edit_focus_read_rounds" in entry:
        lines.append(f"  Focused edit · {entry['edit_focus_read_rounds']} opening read rounds")
    if "required_edit_opening_read_rounds" in entry:
        lines.append(f"  Focused writer opening · {entry['required_edit_opening_read_rounds']} numbered read rounds")
    if limit := entry.get("tool_round_limit_reached"):
        lines.append(f"  Reached the {limit}-round tool limit.")
    if rejected and (issue := rejected.get("issue")):
        lines.append("  " + format_tool_proposal_issue(issue))
    if hook := entry.get("hook"):
        label = "Pre-tool guard" if hook["phase"] == "pre_tool" else "Post-tool observer"
        details = [label, hook["state"]]
        if "elapsed_ns" in hook:
            details.append(format_elapsed_us(hook["elapsed_ns"] // 1_000))
            if hook["phase"] == "pre_tool":
                details.append("allowed" if hook["allowed"] else "denied")
            if hook["exit_code"] is not None:
                details.append(f"exit {hook['exit_code']}")
        lines.append("  " + " · ".join(details))
        source_label = "Invocation start" if hook["phase"] == "pre_tool" else "Saved tool result"
        lines.append(f"  {source_label} · journal #{hook['source_sequence']}")
        if "started_sequence" in hook:
            lines.append(f"  Hook start · journal #{hook['started_sequence']}")
        if "settled_sequence" in hook:
            lines.append(f"  Hook outcome · journal #{hook['settled_sequence']}")
    if usage := entry.get("resource_usage"):
        lines.append(f"  {format_resource_usage(usage)}")
    if timeout := entry.get("http_read_timeout"):
        lines.append(f"  HTTP read timeout · {timeout} s")
    if "image_count" in entry and "offload_count" in entry:
        lines.append(f"  Image occurrences · {entry['image_count']} present · {entry['offload_count']} to offload")
    if measured := entry.get("context_rejection"):
        units = (("input_bytes", "input bytes"), ("input_tokens", "estimated input tokens"),
                 ("counted_input_tokens", "provider-counted input tokens"), ("input_limit", "input token allowance"),
                 ("context_window", "window tokens"), ("reserved_tokens", "reserved tokens"),
                 ("serving_input_tokens", "server-reported input tokens"),
                 ("serving_context_window", "server-reported window tokens"))
        context = "Required messages" if entry.get("context_preparation_source") else "Rejected input"
        lines.append(f"  {context} · " + " · ".join(f"{measured[key]:,} {label}" for key, label in units if key in measured))
    if retry := entry.get("context_retry"):
        parts = [retry["projection"].replace("_", " ")]
        if "source_messages" in retry:
            parts.append(f"{retry['source_messages']:,} source messages")
        if "tool_results" in retry:
            parts.append(f"{retry['tool_results']:,} tool results")
        if "saved_text_read_count" in retry:
            parts.append(f"{retry['saved_text_read_count']:,} saved text reads")
        if "saved_command_count" in retry:
            parts.append(f"{retry['saved_command_count']:,} saved commands")
        lines.append("  Retry projection · " + " · ".join(parts))
    if recall := entry.get("memory_recall"):
        detail = f" · {recall['retrieval_time_ms']:,} ms retrieval" if "retrieval_time_ms" in recall else ""
        lines.append(f"  Memory recall · {recall['status'].replace('_', ' ')} · {recall['selected_items']} items{detail}")
    if entry["kind"] in ROLLING_TOKENIZER_FALLBACK_EVENTS and "reason" in entry:
        lines.append(f"  Tokenizer · {entry['reason'].replace('_', ' ')}")
    if entry["kind"] in ("context.pressure", *ROLLING_COMPACTION_EVENTS, *ROLLING_SKIP_EVENTS):
        if entry["kind"] in ROLLING_SKIP_EVENTS and "outcome" in entry:
            lines.append(f"  Outcome · {entry['outcome'].replace('_', ' ')}")
        if "summary_outcome" in entry:
            lines.append(f"  Summary · {entry['summary_outcome'].replace('_', ' ')}")
        if count := entry.get("prior_provider_prompt_tokens"):
            lines.append(f"  Prior request · {count:,} provider prompt tokens")
        for unit in ("tokens", "bytes"):
            for label in ("watermark", "before", "after"):
                if (field := f"{label}_{unit}") in entry:
                    basis = "provider-rendered" if unit == "tokens" and "tokenizer_window" in entry else "estimated"
                    lines.append(f"  {label.capitalize()} · {entry[field]} {basis} {unit}")
        if "exact_read_pages" in entry:
            lines.append(f"  Exact numbered pages · {entry['exact_read_pages']}")
        if "handoff_bytes" in entry:
            parts = [f"{entry['handoff_bytes']:,} B"]
            if "handoff_source_messages" in entry:
                parts.append(f"{entry['handoff_source_messages']:,} saved messages")
            if "continuation_handoff_limit_bytes" in entry:
                parts.append(f"{entry['continuation_handoff_limit_bytes']:,} B target")
            lines.append("  History handoff · " + " · ".join(parts))
        if "numbered_read_excerpts" in entry:
            lines.append(f"  Numbered excerpts · {entry['numbered_read_excerpts']} · "
                         f"{entry.get('read_evidence_bytes', 0):,} B total source evidence")
        if "batch_cursor_aliases" in entry:
            lines.append(f"  Reused batch reread pointers · {entry['batch_cursor_aliases']}")
        if "saved_text_read_count" in entry:
            lines.append(f"  Saved text reads · {entry['saved_text_read_count']}")
        if restored := entry.get("restored_saved_text_reads"):
            lines.append(f"  Saved text reads restored from the prior cut · {restored}")
        if "research_references" in entry:
            lines.append(f"  Saved research references · {entry['research_references']}")
    if ranges := entry.get("source_ranges"):
        lines.append(f"  Source ranges · {format_source_range_summary(ranges)}")
    if "job_id" in entry:
        lines.append(f"  Job ID · {entry['job_id']}")
    if "recovery_state" in entry:
        lines.append(f"  Recovery · {entry['recovery_state'].replace('_', ' ')}")
        if unconfirmed_buffered_failure(failure := entry.get("provider_failure")):
            lines.append(f"  {format_provider_failure(failure)}")
    if stop := entry.get("context_retry_stop"):
        lines.append(f"  {format_context_retry_stop(stop)}")
    lines.extend(f"  {line}" for line in context_rejection_lines(entry.get("preflight_context_rejection")))
    if preflight := entry.get("context_preflight"):
        lines.append(f"  Input tokens · {preflight['required_input_tokens']:,} required · "
                     f"{preflight['available_input_tokens']:,} available")
    if refit := entry.get("context_refit"):
        lines.append(f"  {context_refit_line(refit)}")
    if tokenizer := TOKENIZER_PREFLIGHT_ISSUES.get(entry.get("tokenizer_preflight")):
        lines.append(f"  {tokenizer}")
    if "approval_source" in entry:
        lines.append(f"  Permission · {entry['approval_source']}")
    if entry.get("independent") is True:
        lines.append("  Independent checkpoint")
    if "receipt_elapsed_us" in entry:
        label = "Approval wait" if entry["kind"] == "approval.decided" else "Invocation to result"
        lines.append(f"  {label} · {format_elapsed_us(entry['receipt_elapsed_us'])}")
    if source_council := entry.get("source_council"):
        lines.append(f"  Source Council · {source_council}")
    for key, label in (("proposal_sequence", "Model proposal"), ("approval_request_sequence", "Approval request"),
                       ("approval_sequence", "Approval decision"),
                       ("effect_start_sequence", "Invocation start"), ("hook_start_sequence", "Hook start"),
                       ("invalidated_read_sequence", "Invalidated numbered read"),
                       ("original_attempt_sequence", "Original model start"),
                       ("source_seal_sequence", "Source seal"), ("pause_sequence", "Pause resolved"),
                       ("previous_resolution_sequence", "Previous pause resolution"),
                       ("late_at", "Late after pause"), ("owner_boundary_sequence", "Owner boundary"),
                       ("retry_sequence", "Retry authorization"), ("prior_start_sequence", "Prior request start"),
                       ("queued_recovered_at", "Undispatched request recovered at"),
                       ("retry_authorized_sequence", "Retry authorized at"), ("queue_recovery_sequence", "Queue recovery"),
                       ("rejection_sequence", "Context rejection"), ("context_retry_sequence", "Context retry preparation"),
                       ("context_handoff_sequence", "Retained history handoff"),
                       ("preflight_sequence", "Local context refusal"), ("tool_schema_sequence", "Tool description recovery"),
                       ("pressure_sequence", "History compaction decision"),
                       ("rolling_cut_sequence", "Active history handoff"),
                       ("start_sequence", "Request start"), ("return_sequence", "Request result"),
                       ("facilitator_result_sequence", "Sealed facilitator receipt"),
                       ("voting_order_sequence", "Voting order receipt")):
        if key in entry:
            lines.append(f"  {label} · journal #{entry[key]}")
    if "sealed_seats" in entry:
        lines.append(f"  Verified seat receipts · {len(entry['sealed_seat_sequences'])} of {entry['sealed_seats']}")
    if "seats" in entry:
        lines.append(f"  Roster · {entry['seats']} seats")
    if "voting_order" in entry:
        positions = ", ".join(str(ordinal) for ordinal in entry["voting_order"])
        lines.append(f"  Voting order · {positions} · {entry['voting_order_source']}")
    for ballot in entry.get("peer_ballots", ()):
        state = ballot["state"].replace("_", " ")
        lines.append(f"  Earlier seat {ballot['ordinal']} · {state} · journal #{ballot['return_sequence']}")
    for finding in entry.get("prior_findings", ()):
        status = "verified citation" if finding["cited"] else "uncited"
        lines.append(
            f"  Prior finding {finding['deliverable']} · seat {finding['ordinal']} · round {finding['round']}"
            f" · {status} · result #{finding['return_sequence']} · seal #{finding['seal_sequence']}"
        )
    if "phase" in entry:
        lines.append(f"  Model call {entry['model_call']} · {entry['phase']}")
    if entry["kind"] == "seat.phase_started" and (fit := entry.get("advice_context")):
        lines.append(f"  Darwin advice retained · {fit['retained_bytes']:,} of {fit['original_bytes']:,} bytes")
    if recovered := entry.get("recovered_engine_phases"):
        details = ", ".join(f"{row['phase']} (#{row['sequence']})" for row in recovered)
        lines.append(f"  Reused Darwin replies · {details}")
    if entry["kind"] in ("seat.started", "seat.phase_started", "facilitator.started") and "return_sequence" not in entry:
        lines.append("  Council result unconfirmed")
    for key, label in (("authorized_starts", "Authorized starts"), ("recovered_starts", "Recovered starts"),
                       ("sealed_seat_sequences", "Sealed seat receipts")):
        if entry.get(key):
            lines.append(f"  {label} · " + ", ".join(f"#{sequence}" for sequence in entry[key]))
    if reuse := entry.get("handoff_feedback_reuse"):
        lines.append(f"  Reused source feedback · {reuse['pages']} pages · {reuse['lines']} lines · "
                     f"{reuse['saved_bytes']:,} fewer handoff bytes")
    if retired := entry.get("handoff_source_retirement"):
        lines.append(f"  Superseded handoff source · {retired['pages']} pages")
    if retired := entry.get("recent_source_retirement"):
        lines.append(f"  Superseded recent source · {retired['pages']} pages")
    if retired := entry.get("staged_source_retirement"):
        lines.append(f"  Superseded source in current tool feedback · {retired['pages']} pages")
    if retired := entry.get("live_source_retirement"):
        lines.append(f"  Superseded native workspace source · {retired['sources']} observations")
    if sources := entry.get("worktree_retry_sources"):
        state = "Resend source recheck" if sources["rechecked"] else "Resend source sample"
        lines.append(f"  {state} · {sources['files']} files · {sources['missing']} missing")
    if retired := entry.get("prior_live_source_retirement"):
        reads = sum(len(row["read_results"]) for row in retired)
        lines.append(f"  Superseded workspace source from prior turns · {reads} reads in {len(retired)} turns")
    if retired := entry.get("live_search_edge_retirement"):
        lines.append(f"  Superseded workspace search relationships · {retired['edges']} edges")
    if retired := entry.get("live_handoff_source_retirement"):
        lines.append(f"  Superseded workspace source in rolling handoff · {len(retired['read_results'])} reads")
    if retired := entry.get("summary_source_retirement"):
        lines.append(f"  Superseded summary evidence · {retired['entries']} advisory entries")
    if checks := entry.get("summary_source_snapshot"):
        lines.append("  Live summary evidence · " + " · ".join(f"{count} {state}" for state, count in sorted(checks.items())))
    lines.extend(f"  {line}" for line in provider_diagnostic_lines(entry.get("provider_diagnostics")))
    if message := COMPLETION_ISSUES.get(entry.get("completion_issue")):
        lines.append(f"  {message}")
    if corrections := entry.get("citation_offsets_corrected"):
        lines.append(f"  Citation offsets corrected · {corrections}")
    for observation in entry.get("observed_in", ()):
        label = _OBSERVATIONS[observation["kind"]]
        line = f"  Capture {observation['capture']} · {label}"
        if accounting := observation.get("accounting"):
            line += f" · {format_accounting_lookup(accounting)}"
        disposition = observation.get("disposition")
        if disposition and disposition not in (label, "Succeeded", "Failed"):
            line += f" · {disposition}"
        lines.append(line)
        if cursor := observation.get("headless_prompt_sequence"):
            lines.append(f"  Saved headless prompt · journal #{cursor}")
        elif observation.get("headless_prompt_unavailable"):
            lines.append("  Saved headless prompt link unavailable")
        if basis := observation.get("input_basis"):
            lines.extend(format_worker_input_basis(basis))
        if basis := observation.get("feedback_basis"):
            detail = (f"{len(basis['selection'])} of {basis['count']} receipt links"
                      if basis["status"] == "verified" else "receipt links unavailable")
            lines.append(f"  Native feedback · {detail}")
        lines.extend(f"    {_format_route(route)}" for route in observation.get("routes", ()))
    return "\n".join(lines)


def format_timeline(report: dict) -> str:
    workflow = report.get("workflow")
    parent = (
        f"Workflow step {workflow['step']} · approval #{workflow['approval_sequence']} · start #{workflow['started_sequence']}",
        f"Workflow run {workflow['run']}",
    ) if workflow else ()
    unavailable = report.get("catalog", {}).get("unavailable", ())
    state = []
    if darwin := report.get("darwin"):
        state.append(f"Durable status · {darwin['state']} · {darwin['usage']['model_attempts']} model attempts")
        if (attempt := darwin["pending_provider_at"]) is not None:
            state.append(f"  Model attempt {attempt} · outcome unconfirmed")
        if decision := darwin.get("pending_native_decision"):
            state.append(f"  Native decision {decision['tool']} · model attempt {decision['attempt']} · before review")
        if effect := darwin.get("pending_shell_observation"):
            state.append(f"  Saved shell exit {effect} · ready to observe")
        if edit := darwin.get("pending_file_observation"):
            state.append(f"  Saved {edit['tool']} call {edit['effect']} · check edit result for iteration {edit['iteration']}")
        if read := darwin.get("pending_read_observation"):
            state.append(f"  Saved {read['tool']} result · iteration {read['iteration']} · {read['bytes']} bytes")
        if darwin["pending_verifier"]:
            state.append("  Verifier · outcome unconfirmed")
        elif verifier := darwin["verifier_status"]:
            state.append(f"  Verifier · {verifier.replace('_', ' ')}")
        for effect in darwin["native_effects"]:
            recovery = " · recovered" if effect["recovered"] else ""
            state.append(f"  Native effect {effect['id']} · {effect['tool']} · {effect['state']}{recovery}")
    return "\n".join((timeline_title(report), *parent, *state,
                      *(f"Capture {item['run']} · {item['state']}" for item in unavailable),
                      *(format_timeline_capture(capture) for capture in report["captures"]),
                      *(format_timeline_entry(entry) for entry in report["events"])))
