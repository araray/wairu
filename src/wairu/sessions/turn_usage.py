"""Persist and read usage at a recorded foreground turn's settled boundaries."""

from __future__ import annotations

import asyncio
import sqlite3
from collections import Counter
from collections.abc import Mapping
from math import ceil

from wairu.sessions.conversation_index import (
    INTERACTIVE_DARWIN_RECORDING,
    INTERACTIVE_TURN,
    MIXED_INTERACTIVE_TURN,
    coding_turn,
)
from wairu.sessions.journal import UninitializedJournal, journal_elapsed_us, summarize_intervals
from wairu.sessions.provider_tool_usage import (
    normalize_provider_usage,
    provider_tool_usage_fields,
    saved_provider_usage,
    tool_usage_observations,
    valid_recorded_usage_fields,
)
from wairu.sessions.tool_outcomes import unchanged_file_feedback_count
from wairu.sessions.turn_timing import covered_turn_timing, request_transition_timing

_SOURCES = {"provider-reported", "locally estimated"}
_REQUEST_BOUNDARIES = {
    "attempt.settled": "settled",
    "attempt.reconciled": "settled",
    "attempt.not_sent": "not sent",
    "attempt.input_changed": "not sent",
    "attempt.feedback_input_changed": "not sent",
    "attempt.capacity_retry": "not sent",
    "attempt.undispatched_retry": "not sent",
    "attempt.buffered_unsent_retry": "not sent",
    "attempt.throttled_retry": "rate limited",
    "attempt.context_rejected": "context rejected",
    "context.retry.stopped": "not sent",
}
MODEL_REQUEST_STATES = frozenset({"unconfirmed", "in progress", "waiting to send", *_REQUEST_BOUNDARIES.values()})
WORKSPACE_USAGE_LIMIT = 50
WORKSPACE_USAGE_MAX = 200


def capture_model_usage(reply):
    metadata = getattr(reply.assistant, "metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    return capture_live_model_usage(reply.usage, observed=saved_provider_usage(metadata))


def capture_live_model_usage(usage, *, observed=None):
    """Make the same receipt from live per-call usage or a saved completion."""
    fields = provider_tool_usage_fields(usage)
    if observed is None:
        observed = normalize_provider_usage(getattr(usage, "provider_usage", None))
    if charge := getattr(usage, "openrouter_spend", None):
        fields["reported_cost_usd"] = float(charge["reported_fee_usd"])
        if upstream := (observed or {}).get("upstream_provider"):
            fields["upstream_provider"] = upstream
        return {"version": 1, "source": "provider-reported", "fields": fields}
    if observed:
        # Avoid mixing local counts or cache estimates into a provider sample.
        route = {key: fields[key] for key in ("provider", "configured_instance", "model", "reported_model") if key in fields}
        return {"version": 1, "source": "provider-reported", "fields": {**route, **observed}}
    return {"version": 1, "source": "locally estimated", "fields": fields}


def valid_model_usage(receipt):
    return (isinstance(receipt, dict) and receipt.keys() == {"version", "source", "fields"}
            and type(receipt["version"]) is int and receipt["version"] == 1
            and isinstance(receipt["source"], str) and receipt["source"] in _SOURCES
            and valid_recorded_usage_fields(receipt["fields"])
            and (receipt["source"] != "provider-reported" or
                 {"prompt_tokens", "completion_tokens"} <= receipt["fields"].keys()))


def model_step_receipts_in(db, turn, step_numbers):
    """Read settled usage and verify guarded charges in the caller's snapshot."""
    from wairu.sessions.spending import BudgetLedger, coding_charge_options

    ledger = BudgetLedger(turn.journal, turn.workspace) if turn.budget_id else None
    charges = {}
    for number in step_numbers:
        step = turn.steps[number]
        settled = None
        if spend := step.get("spend"):
            tokens = {key: spend[key] for key in ("prompt_tokens", "completion_tokens")}
            attempt = spend["attempt"]
            if turn.stream_category == "swarm-turn":
                owner = turn.spend_owner(attempt)
                turn.check_spend(ledger, spend, db=db)
            else:
                owner = turn.budget_owner
                ledger.check_settled(
                    db, turn.budget_id, owner, attempt, spend["model"], tokens, **coding_charge_options(turn, spend),
                )
            if owner not in charges:
                attempts = ledger.status_in(db, turn.budget_id, attempts=True, owner_prefix=owner)["attempts"]
                charges[owner] = {row["id"]: row for row in attempts if row["owner"] == owner}
            settled = charges[owner][attempt]
        usage = step.get("model_usage")
        if usage and (not spend or usage["source"] == "provider-reported"):
            yield number, usage, settled
        elif spend:
            quote = settled["quote"]
            route = {key: quote[key] for key in ("provider", "configured_instance") if key in quote}
            fee = float(spend["reported_fee_usd"]) if "reported_fee_usd" in spend else (
                usage["fields"].get("reported_cost_usd") if usage else None
            )
            yield number, {"source": "spending receipt", "fields": {**route, "model": spend["model"], **tokens,
                           **({"reported_cost_usd": fee} if fee is not None else {})}}, settled
        else:
            # Older admissions identify the assistant for native calls and
            # saved final boundaries. Some older steps have only a reply count.
            assistant = step.get("assistant_id") or step.get("fork_boundary", {}).get("assistant_id") or step.get("request_id")
            yield number, {"assistant_id": assistant if isinstance(assistant, str) and assistant else None}, settled


def _model_steps(db, turn, recorded_route):
    effort = (recorded_route or {}).get("effort")
    for _, usage, _ in model_step_receipts_in(db, turn, turn.steps):
        yield {**usage, "requested_effort": effort} if effort else usage


def settled_model_tokens(db, turn):
    """Count a headless turn from settled usage with complete coverage."""
    if not turn.steps:
        return None
    total = 0
    for _, usage, _ in model_step_receipts_in(db, turn, turn.steps):
        fields = usage.get("fields", {})
        prompt, completion = fields.get("prompt_tokens"), fields.get("completion_tokens")
        if prompt is None or completion is None:
            return None
        total += prompt + completion
    return total


def add_request_usage(db, turn, page):
    """Attach usage to the exact settlement, even when a step was resent."""
    settled_requests = {}
    for request in page:
        request["usage"] = None
        step = request["step"]
        if (request["state"] == "settled" and step in turn.step_sequences
                and request["boundary_sequence"] == turn.step_sequences[step]):
            settled_requests[step] = request
    if not settled_requests:
        return
    for step, usage, settlement in model_step_receipts_in(db, turn, settled_requests):
        if "fields" in usage:
            settled_requests[step]["usage"] = usage
        if settlement is not None:
            settled_requests[step]["budget_settled_nano_usd"] = settlement["settled"]


def model_request_records(db, turn, snapshot, *, include_timing=False):
    """Read recorded request boundaries, including attempts superseded by a resend."""
    kinds = ("attempt.started", *_REQUEST_BOUNDARIES)
    placeholders = ",".join("?" for _ in kinds)
    rows = db.execute(f"""
        SELECT seq, kind, at, json_extract(body,'$.step') AS step,
               json_extract(body,'$.attempt_sequence') AS attempt,
               json_extract(body,'$.request_not_sent') AS context_not_sent,
               json_extract(body,'$.not_sent') AS retry_not_sent
        FROM events WHERE stream=? AND seq<=? AND kind IN ({placeholders})
        ORDER BY seq
    """, (turn.id, turn.tail, *kinds))
    requests, latest = {}, {}
    for row in rows:
        kind, step = row["kind"], row["step"]
        if kind == "attempt.started":
            latest[step] = row["seq"]
            requests[row["seq"]] = {"request_sequence": row["seq"], "step": step,
                                    "started_at": row["at"], "state": "unconfirmed"}
            continue
        sequence = row["attempt"] or latest.get(step)
        request = requests.get(sequence)
        if request is None or request["state"] != "unconfirmed":
            continue
        if kind == "context.retry.stopped" and not row["retry_not_sent"]:
            continue
        request.update(state="not sent" if row["context_not_sent"] else _REQUEST_BOUNDARIES[kind],
                       boundary=kind, boundary_sequence=row["seq"])
        if row["seq"] == turn.step_sequences.get(step) and turn.steps[step].get("truncated_tool_stream"):
            request["truncated_tool_stream"] = True
        if include_timing and (elapsed := journal_elapsed_us(request["started_at"], row["at"])) is not None:
            request["receipt_elapsed_us"] = elapsed

    if proof := snapshot.get("provider_not_sent"):
        request = requests.get(proof["attempt_sequence"])
        if request and request["state"] == "unconfirmed":
            request.update(state="not sent", boundary="archive proof")
    if turn.inflight is not None and (recovery := snapshot.get("recovery")):
        sequence = recovery["attempt_sequence"]
        request = requests.get(sequence)
        if request and request["state"] == "unconfirmed":
            live = snapshot["coordinator_active"]
            if recovery["state"] == "not_sent":
                request["state"] = "not sent"
            elif recovery["state"] in {"capacity_queued", "unadmitted"}:
                request["state"] = "waiting to send" if live else "not sent"
            elif live:
                request["state"] = "in progress"
    return list(requests.values())


def idle_retry_links(db, turn, records):
    """Attach receipt-only idle-resend links to exact request rows.

    Derived only from journal-validated ``provider_retries`` plus the exact
    ``attempt.started.owner_retry_sequence`` binding on the same step. Never
    inferred from the latest request or from matching step, label, timestamps
    or cost. Runs over every recorded request before a page is sliced, so a
    pending or off-screen counterpart still links. Sequences and a boolean
    only: no request payload, binding or replay pin.
    """
    authorizations = [retry for retry in turn.provider_retries.values()
                      if retry.get("source") == "stream_idle"]
    if not authorizations:
        return
    started = {}
    for row in db.execute("""
        SELECT seq, json_extract(body,'$.step') AS step,
               json_extract(body,'$.owner_retry_sequence') AS owner
        FROM events WHERE stream=? AND seq<=? AND kind='attempt.started'
          AND json_extract(body,'$.owner_retry_sequence') IS NOT NULL
        ORDER BY seq
    """, (turn.id, turn.tail)):
        started.setdefault(row["owner"], []).append(row)
    rows = {row["request_sequence"]: row for row in records}
    for retry in authorizations:
        # One authorization may start more than once: a refused-before-send
        # start, then a later start when saved input becomes available.
        successors = [row for row in started.get(retry["sequence"], [])
                      if row["step"] == retry["step"]]
        bound = {"authorization_sequence": retry["sequence"],
                 "original_attempt_sequence": retry["attempt_sequence"],
                 "possible_additional_charge": True}
        for successor in successors:
            if retry_row := rows.get(successor["seq"]):
                retry_row["idle_retry"] = dict(bound,
                    retry_attempt_sequence=successor["seq"])
        if successors:
            bound["retry_attempt_sequence"] = successors[-1]["seq"]
        if original := rows.get(retry["attempt_sequence"]):
            original["idle_retry"] = dict(bound)


def model_request_counts(db, turn, snapshot):
    return Counter(row["state"] for row in model_request_records(db, turn, snapshot))


def pending_saved_reply(turn, snapshot):
    """Keep the private completion pin out of the rendered recovery snapshot."""
    recovery = snapshot.get("recovery") or {}
    if (snapshot["coordinator_active"] or snapshot["phase"] != "provider" or recovery.get("source")
            or recovery.get("state") not in {"unsettled", "authorized"}):
        return None
    attempt = turn.recoverable_provider_attempt
    if not attempt or attempt["sequence"] != recovery["attempt_sequence"]:
        return None
    return {"turn_id": turn.id, "through_seq": turn.tail, "session_id": turn.opened.get("llmcore_session_id"),
            "binding": attempt["completion"]}


def read_last_turn_usage(journal, workspace, parent, *, turn_id=None, include_headless=False):
    """Read a conversation turn or an explicitly selected headless turn."""
    return _read_turn_usage(journal, workspace, parent, turn_id, include_headless=include_headless)


def read_last_journaled_chat_route(journal, workspace, parent, session_id):
    """Read the served route from the latest settled visible turn of one history.

    Matches only recorded interactive turns of this exact workspace, parent and
    llmcore history, finalized with a settled terminal reply, and returns the
    validated model_usage receipt of the final settled step. Never opens a
    provider request; reads one local journal snapshot.
    """
    if not parent or not session_id:
        return None
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.provider_tool_usage import valid_recorded_usage_fields
    from wairu.sessions.turn_recovery import recorded_turn_route

    with journal.transaction() as db:
        db.execute("BEGIN")
        cursor = db.execute(f"""
            SELECT s.id FROM streams s
            JOIN events opening ON opening.stream=s.id AND opening.seq=1
            JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
            WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
              AND json_extract(opening.body,'$.llmcore_session_id')=?
            ORDER BY closing.rowid DESC
        """, (workspace, parent, session_id))
        for row in cursor:
            turn = CodingReceipts(journal, workspace, row["id"], parent=parent)
            try:
                turn.load_in(db)
                if turn.archived or turn.cancelled or turn.claimed():
                    continue
                if turn.inflight is not None or turn.closed is None or not turn.steps:
                    continue
                if turn.closed.get("session_id") != session_id:
                    continue
                final_step = max(turn.steps)
                if turn.steps[final_step].get("calls"):
                    # A locally closed tool-only turn has no completed
                    # assistant reply, so its model usage is not this row's.
                    continue
                receipt = None
                for _, usage, _ in model_step_receipts_in(db, turn, (final_step,)):
                    receipt = usage
                if not isinstance(receipt, dict) or not valid_model_usage(receipt):
                    continue
                fields = receipt.get("fields")
                if not isinstance(fields, dict) or not valid_recorded_usage_fields(fields):
                    continue
                provider, model = fields.get("provider"), fields.get("model")
                if not provider or not model:
                    continue
            except (ValueError, KeyError, TypeError, OSError):
                continue
            route = {"provider": provider, "model": model}
            if fields.get("configured_instance") and fields["configured_instance"] != provider:
                route["configured_instance"] = fields["configured_instance"]
            if fields.get("reported_model") and fields["reported_model"] != model:
                route["reported_model"] = fields["reported_model"]
            effort = recorded_turn_route(turn).get("effort")
            if isinstance(effort, str) and effort.isprintable() and len(effort) <= 32:
                route["requested_effort"] = effort
            return route
    return None


def read_turn_usage(journal, workspace, turn_id):
    """Read one exact turn in the local workspace, including headless turns."""
    return _read_turn_usage(journal, workspace, None, turn_id)


def read_recorded_conversation_usage(journal, workspace, parent, *, include_swarm=True, require_darwin=False):
    """Collect direct model, provider-tool and admitted worker usage in one snapshot."""
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.swarm_job_notices import attach_review_job_store
    from wairu.sessions.swarm_usage import conversation_swarm_usage_in

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if require_darwin and db.execute("""
                SELECT 1 FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                WHERE s.workspace=? AND s.parent=? AND s.category=? AND opening.kind='darwin.opened' LIMIT 1
            """, (workspace, parent, INTERACTIVE_DARWIN_RECORDING)).fetchone() is None:
                return None
            ids = db.execute(f"""
                SELECT s.id, s.parent, s.category FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                WHERE s.workspace=? AND s.parent=? AND {MIXED_INTERACTIVE_TURN}
                ORDER BY opening.rowid
            """, (workspace, parent))
            report, _ = _recorded_turn_set(db, journal, workspace, ids)
            if include_swarm:
                try:
                    jobs = ProcessJobs(journal, workspace, parent)
                    has_reviews = attach_review_job_store(db, jobs)
                    workers = conversation_swarm_usage_in(db, journal, jobs, has_reviews)
                except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
                    report["swarm_unavailable"] = True
                else:
                    if workers is not None:
                        report["swarm"] = workers
            return report
    except (FileNotFoundError, UninitializedJournal):
        if require_darwin:
            return None
        report, _ = _recorded_turn_set(None, journal, workspace, ())
        return report


def read_recorded_workspace_usage(journal, workspace, *, since=None, before=None, limit=WORKSPACE_USAGE_LIMIT):
    """Collect coding and coordination usage by UTC admission date."""
    from wairu.sessions.session_history import _day
    from wairu.sessions.workspace_usage import coordination_usage_in

    if not 1 <= limit <= WORKSPACE_USAGE_MAX:
        raise ValueError(f"Workspace usage limit must be between 1 and {WORKSPACE_USAGE_MAX}.")
    start, end = _day(since, ""), _day(before, "~")
    if start >= end:
        raise ValueError("The --since date must precede --before.")
    selection = """
        FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
        WHERE s.workspace=? AND s.category='coding' AND opening.kind='turn.opened'
          AND opening.at>=? AND opening.at<?
    """
    parameters = (workspace, start, end)
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            matching = db.execute(f"SELECT COUNT(*) {selection}", parameters).fetchone()[0]
            ids = db.execute(
                f"SELECT s.id, s.parent, s.category {selection} ORDER BY opening.at DESC, opening.rowid DESC LIMIT ?",
                (*parameters, limit),
            )
            report, kinds = _recorded_turn_set(db, journal, workspace, ids)
            workloads = coordination_usage_in(db, journal, workspace, start, end, limit)
    except (FileNotFoundError, UninitializedJournal):
        matching = 0
        report, kinds = _recorded_turn_set(None, journal, workspace, ())
        workloads = {}
    return {
        **report, "matching_turns": matching, "verified_turn_kinds": kinds,
        "since": since, "before": before, "limit": limit,
        "workloads": workloads,
    }


def _recorded_turn_set(db, journal, workspace, ids):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.turn_recovery import turn_recovery_in

    steps, tools, requests = [], [], Counter()
    engines = Counter()
    kinds = {"interactive": 0, "headless": 0}
    turns = unavailable = 0
    for row in ids:
        turns += 1
        if row["category"] == INTERACTIVE_DARWIN_RECORDING:
            engines["darwin"] += 1
            try:
                attempts, measured_requests = _read_darwin_model_usage(db, journal, workspace, row)
            except (ValueError, KeyError, TypeError, OSError):
                unavailable += 1
                continue
            steps.extend(attempts)
            requests.update(measured_requests)
            kinds["interactive"] += 1
            continue
        engines["lite"] += 1
        turn = CodingReceipts(journal, workspace, row["id"], parent=row["parent"])
        try:
            turn.load_in(db)
            active = not (turn.closed or turn.archived or turn.cancelled) and turn.claimed()
            snapshot = turn_recovery_in(db, turn, live=active, include_spending=False)
            settled = list(_model_steps(db, turn, snapshot.get("recorded_route")))
            measured_requests = model_request_counts(db, turn, snapshot)
            tool_usage = tool_usage_observations(turn.results.values())
        except (ValueError, KeyError, TypeError, OSError):
            unavailable += 1
            continue
        steps.extend(settled)
        tools.extend(tool_usage)
        requests.update(measured_requests)
        kinds["interactive" if turn.interactive else "headless"] += 1
    return {"turns": turns, "unavailable_turns": unavailable, "steps": steps, "tools": tools,
            "model_requests": requests, **({"turns_by_engine": dict(engines)} if engines["darwin"] else {})}, kinds


def _read_darwin_model_usage(db, journal, workspace, row):
    from wairu.sessions.darwin_attempts import _attempt_fields, attempt_has_token_counts
    from wairu.sessions.darwin_recording import load_darwin_turn_in
    from wairu.sessions.darwin_turn_usage import (
        darwin_request_counts,
        dispatched_darwin_attempts,
    )

    turn = load_darwin_turn_in(db, journal, workspace, row["id"], parent=row["parent"])
    if turn is None:
        raise ValueError("The recorded Darwin turn is unavailable")
    attempts = dispatched_darwin_attempts(turn)
    steps = []
    for attempt in attempts.values():
        fields = _attempt_fields(attempt)
        fields.pop("trace", None)
        fields.pop("failure", None)
        cost = fields.pop("cost", None)
        source = "provider-reported" if attempt_has_token_counts(fields) else "unavailable"
        steps.append({"source": source, "fields": fields, **({"estimated_cost_usd": cost} if cost is not None else {})})
    return steps, darwin_request_counts(turn, attempts)


def _first_text_stats(requests, observations):
    samples = sorted(observations.values())
    count = len(samples)
    return {
        "requests": len(requests), "measured": count,
        "p50_ns": samples[ceil(count * .50) - 1] if count else None,
        "p95_ns": samples[ceil(count * .95) - 1] if count else None,
    }


def _read_turn_usage(journal, workspace, parent, turn_id, *, include_headless=False):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            return turn_usage_in(db, journal, workspace, parent, turn_id, include_provider_latency=True,
                                 include_headless=include_headless)
    except (FileNotFoundError, UninitializedJournal):
        return None


def _first_tool_proposal_timing(turn, request_records, stamps):
    """Time the first accepted tool proposal group from verified turn steps.

    A group is accepted once at the verified turn step whose recorded
    settlement carries nonempty calls with no tool rejection or truncation.
    Each group binds to the exact request whose boundary_sequence is that
    step's recorded sequence, so the elapsed value is the existing journal UTC
    receipt interval. Reconciled groups keep their coordinates with unknown
    timing: downtime cannot supply the original observation. No tool name,
    argument or reply text enters these metrics.
    """
    settled = {row["boundary_sequence"]: row for row in request_records
               if row.get("state") == "settled"}
    groups = []
    for step, sequence in sorted(turn.step_sequences.items(), key=lambda pair: pair[1]):
        verified = turn.steps.get(step)
        if (not verified or not verified.get("calls") or "tool_rejection" in verified
                or verified.get("truncated_tool_stream")):
            continue
        request = settled.get(sequence)
        if request is None or request["step"] != step:
            continue
        recovered = request["boundary"] == "attempt.reconciled"
        groups.append(dict(request_sequence=request["request_sequence"], proposal_sequence=sequence,
                           step=step, recovered=recovered, call_count=len(verified["calls"]),
                           request_elapsed_us=None if recovered else request.get("receipt_elapsed_us")))
    samples = sorted(row["request_elapsed_us"] for row in groups if row["request_elapsed_us"] is not None)
    first = None
    if groups:
        lead = groups[0]
        first = {**lead, "opening_elapsed_us": None if lead["recovered"]
                 else journal_elapsed_us(stamps.get(1), stamps.get(lead["proposal_sequence"]))}
    summary = {
        "clock": "journal_utc", "requests": len(request_records), "proposal_groups": len(groups),
        "reconciled_groups": sum(row["recovered"] for row in groups), "measured": len(samples),
        "p50_us": samples[ceil(len(samples) * .5) - 1] if samples else None,
        "p95_us": samples[ceil(len(samples) * .95) - 1] if samples else None,
        "first": first,
    }
    return summary, {row["request_sequence"]: row for row in groups}


def turn_usage_in(db, journal, workspace, parent, turn_id, *, include_requests=False, include_provider_latency=False,
                  include_headless=False):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.recorded_provider import read_first_stream_text_in
    from wairu.sessions.tool_inventory_receipts import recorded_tool_activity_in
    from wairu.sessions.turn_recovery import describe_recovery_phase, turn_recovery_in

    row = coding_turn(db, workspace, parent, turn_id, include_headless=include_headless)
    if row is None:
        return None
    turn = CodingReceipts(journal, workspace, row["id"], parent=row["parent"])
    turn.load_in(db)
    snapshot = turn_recovery_in(db, turn, live=turn.claimed())
    request_records = model_request_records(db, turn, snapshot, include_timing=True)
    first_text = read_first_stream_text_in(db, turn.id, [item["request_sequence"] for item in request_records])
    detail = {}
    if turn.headless_task_profile and turn.task_policy is not None:
        from wairu.sessions.session_tasks import headless_task_summary_in

        detail["task_list"] = headless_task_summary_in(db, workspace, turn.id)
    if turn.opened.get("interactive_compaction") and (turn.rolling_cut or turn.rolling_skip):
        from wairu.sessions.trace_context import context_pressure_fields

        detail["interactive_compaction"] = [
            {**context_pressure_fields(decision), "step": decision["step"], "sequence": decision["sequence"]}
            for decision in (turn.rolling_cut, turn.rolling_skip) if decision
        ]
    if turn.opened.get("interactive_compaction") and turn.rolling_tokenizer_fallback:
        detail["interactive_tokenizer_fallback"] = turn.rolling_tokenizer_fallback
    if include_provider_latency or include_requests:
        from wairu.sessions.provider_latency import provider_latency_profile
        from wairu.sessions.recorded_provider import provider_outcomes_for_turn_in

        checkpoints = provider_outcomes_for_turn_in(db, turn.id)
        detail["provider_latency"] = provider_latency_profile(request_records, checkpoints)
        measured = []
        for request in request_records:
            sequence = request["request_sequence"]
            for route in checkpoints.get(sequence, {}).get("routes", ()):
                if estimate := route.get("native_input"):
                    measured.append({"request_sequence": sequence, **estimate})
        if measured:
            detail["native_input"] = {
                "measured_requests": len({row["request_sequence"] for row in measured}),
                "total_requests": len(request_records),
                "latest": measured[-1], "peak_bytes": max(measured, key=lambda row: row["input_bytes"]),
            }
    if include_requests:
        add_request_usage(db, turn, request_records)
        for request in request_records:
            request["first_stream_text_ns"] = first_text.get(request["request_sequence"])
        detail.update(model_request_details=request_records, provider_checkpoints=checkpoints)
    requests = Counter(record["state"] for record in request_records)
    model_timing = summarize_intervals(
        record.get("receipt_elapsed_us") for record in request_records if "boundary_sequence" in record
    )
    stamps, pauses, close = {}, {}, None
    for sequence, stamp, kind, paused_at in db.execute("""
        SELECT seq,at,kind,CASE WHEN kind='turn.resumed' THEN json_extract(body,'$.pause_seq') END
        FROM events WHERE stream=? AND seq<=?
    """, (turn.id, turn.tail)):
        stamps[sequence] = stamp
        if kind == "turn.closed":
            close = sequence
        if turn.opened.get("headless_pause"):
            if kind == "turn.paused":
                pauses[sequence] = None
            elif kind == "turn.resumed" and paused_at in pauses:
                pauses[paused_at] = sequence
    journal_span = journal_elapsed_us(stamps.get(1), stamps.get(turn.tail)) if turn.tail > 1 else None
    tool_activity, tool_windows, tool_handoffs = recorded_tool_activity_in(
        db, turn, live=snapshot["coordinator_active"], stamps=stamps,
    )
    wall_timing = covered_turn_timing(stamps, turn.tail, {
        "model_request": [(row["request_sequence"], row.get("boundary_sequence")) for row in request_records],
        "approval_wait": tool_windows["approval_wait_us"],
        "effect_to_result": tool_windows["effect_to_result_us"],
    })
    transitions = request_transition_timing(
        stamps, request_records, close=close, pauses=pauses.items(), tools=tool_handoffs,
    )
    first_tool_summary, tool_proposals = _first_tool_proposal_timing(turn, request_records, stamps)
    if include_requests:
        for request in request_records:
            if proposal := tool_proposals.get(request["request_sequence"]):
                request["tool_proposal"] = proposal
    tools = tool_usage_observations(turn.results.values())
    check = snapshot.get("required_check")
    closing = turn.closed or {}
    offloads = {}
    for projection in turn.offloaded_feedback.values():
        files = projection.get("saved_text_calls", ())
        file_original = projection.get("file_original_bytes", 0)
        file_projected = sum(len(projection["feedback"][call_id].encode()) for call_id in files)
        for name, count, original, projected in (
            ("file_feedback_offload", len(files), file_original, file_projected),
            ("shell_feedback_offload", len(projection["feedback"]) - len(files),
             projection["original_bytes"] - file_original, projection["projected_bytes"] - file_projected),
        ):
            if count:
                total = offloads.setdefault(name, dict(steps=0, results=0, original_bytes=0, projected_bytes=0, saved_bytes=0))
                total["steps"] += 1
                total["results"] += count
                total["original_bytes"] += original
                total["projected_bytes"] += projected
                total["saved_bytes"] += original - projected
        if unchanged := unchanged_file_feedback_count(projection["feedback"], files):
            file_totals = offloads["file_feedback_offload"]
            file_totals["unchanged_results"] = file_totals.get("unchanged_results", 0) + unchanged
    idle_retries = sum(1 for retry in turn.provider_retries.values()
                       if retry.get("source") == "stream_idle")
    return {
        "turn_id": turn.id, "through_seq": turn.tail, "phase": describe_recovery_phase(snapshot),
        "closed": turn.closed is not None, "tool_stop": closing.get("tool_stop"),
        **({"local_tool_stop_at": closing["local_tool_stop_at"]} if "local_tool_stop_at" in closing else {}),
        "output_truncated": closing.get("output_truncated", False),
        "recorded_route": snapshot.get("recorded_route"),
        "session_id": turn.opened.get("llmcore_session_id"), "parent_session": row["parent"],
        "steps": list(_model_steps(db, turn, snapshot.get("recorded_route"))),
        "model_requests": requests,
        "model_request_timing": model_timing, "journal_span_us": journal_span,
        "wall_timing": wall_timing, "request_transitions": transitions,
        "first_stream_text_timing": _first_text_stats(request_records, first_text),
        "first_tool_proposal_timing": first_tool_summary,
        **detail,
        "tool_activity": tool_activity,
        **offloads,
        **({"required_check": check} if check else {}),
        **{key: snapshot[key] for key in ("check_checkpoint", "checkpoints", "required_edits_checkpoint", "check_finish")
           if key in snapshot},
        **({"automatic_idle_retries": idle_retries} if idle_retries else {}),
        **({"tool_round_limit_reached": limit} if (limit := turn.tool_round_limit_reached) is not None else {}),
        **({"max_output_tokens": turn.opened["max_output_tokens"]} if "max_output_tokens" in turn.opened else {}),
        **({"reasoning_tokens": turn.opened["reasoning_tokens"]} if "reasoning_tokens" in turn.opened else {}),
        "pending_reply": pending_saved_reply(turn, snapshot) if requests.get("unconfirmed") else None,
        "tools": tools, "budget_id": turn.budget_id, "spending": snapshot.get("spending"),
    }


def _verify_reply_boundary(journal, workspace, parent, candidate, reply):
    from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive_in
    from wairu.sessions.turn_cancellation import cancellation_requested_in

    turn = CodingReceipts(journal, workspace, candidate["turn_id"], parent=parent)
    with journal.transaction() as db:
        db.execute("BEGIN")
        row = db.execute(
            "SELECT tail FROM streams WHERE workspace=? AND parent=? AND category='coding' AND id=?",
            (workspace, parent, turn.id),
        ).fetchone()
        if (row is None or row["tail"] != candidate["through_seq"] or turn.claimed()
                or pending_interactive_in(db, workspace, parent) != turn.id
                or cancellation_requested_in(db, workspace, turn.id)):
            return False
        if candidate["binding"].get("spend"):
            from wairu.sessions.coding_archive import saved_completion_spend
            from wairu.sessions.spending import BudgetLedger, coding_charge_options
            from wairu.sessions.swarm_routes import MemberRoute

            turn.load_in(db)
            route = turn.managed_budget_route
            if route is None and "budget_route" in turn.opened:
                route = MemberRoute(**turn.opened["budget_route"])
            spend = saved_completion_spend(reply, candidate["binding"]["key"], turn, pool=turn.pool, route=route)
            tokens = {key: spend[key] for key in ("prompt_tokens", "completion_tokens")}
            BudgetLedger(journal, workspace).check_settled(
                db, turn.budget_id, turn.budget_owner, spend["attempt"], spend["model"], tokens,
                **coding_charge_options(turn, spend),
            )
        return True


async def read_pending_model_usage(client, journal, workspace, parent, candidate):
    """Read usage evidence for one saved reply still awaiting Wairu settlement."""
    from wairu.sessions.coding_archive import read_bound_saved_completion

    if client is None or candidate is None:
        return None
    binding = candidate["binding"]
    try:
        reply = await read_bound_saved_completion(client, binding, candidate["session_id"])
        if (reply is not None and bool(getattr(reply, "spend_attempt_id", None)) == bool(binding.get("spend"))
                and await asyncio.to_thread(_verify_reply_boundary, journal, workspace, parent, candidate, reply)):
            return capture_model_usage(reply)
    except (OSError, ValueError, sqlite3.Error):
        pass
    return None
