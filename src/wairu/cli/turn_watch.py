"""Read committed coding activity from a separate terminal."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone

from wairu.cli.headless_jsonl import (
    QUESTION_REQUEST_EVENTS,
    QUESTION_RESOLUTION_EVENTS,
    CodingFrames,
)
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.headless_compaction import (
    FOREGROUND_TOKENIZER_FALLBACK_EVENTS, ROLLING_COMPACTION_EVENTS, ROLLING_SKIP_EVENTS,
)
from wairu.sessions.journal import UninitializedJournal, format_elapsed_us, journal_elapsed_us
from wairu.sessions.live_process_usage import format_live_process_activity
from wairu.sessions.managed_accounting import format_openrouter_reply_state
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, JobError, ProcessJobs, recorded_job_id
from wairu.sessions.process_usage import format_resource_usage
from wairu.sessions.required_check import REQUIRED_CHECK_ANNOTATION_STATUSES, required_check_summary
from wairu.sessions.test_output import RUNNER_LABELS, format_test_output_rows
from wairu.sessions.recorded_http import format_wire_transfer
from wairu.sessions.recorded_provider import (
    format_client_timing,
    format_dispatch_timing,
    format_native_input,
    format_prepared_change,
    format_prepared_context,
    format_provider_phase,
    format_stream_activity,
    provider_activity_in,
    read_first_stream_text_in,
)
from wairu.sessions.saved_text_reads import SAVED_TEXT_READ_TOOL, format_saved_text_range, saved_text_pages_in
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tool_outcomes import format_feedback_offload, format_source_range_summary
from wairu.sessions.turn_cancellation import cancellation_receipt
from wairu.sessions.turn_pausing import pause_receipt_in
from wairu.sessions.turn_steering import steering_receipts
from wairu.sessions.turn_usage import _REQUEST_BOUNDARIES

_SCHEMA = "wairu.turn.watch.v1"
_TERMINALS = {"turn.closed": "closed", "turn.archived": "archived", "turn.cancelled": "cancelled"}
_TOOL_BOUNDARIES = {
    "tool.proposed": "proposed", "tool.approval_requested": "approval_requested",
    "tool.started": "started",
}
_TOOL_TIMINGS = {
    "proposal_to_result_us": "proposed", "effect_to_result_us": "started",
}
_TOOL_STAGES = {
    "tool.proposed": "proposed", "tool.approval_requested": "awaiting_approval", "tool.started": "awaiting_result",
    **dict.fromkeys(QUESTION_REQUEST_EVENTS, "awaiting_answer"),
    **dict.fromkeys(QUESTION_RESOLUTION_EVENTS, "answer_settled"),
}
_WATCH_TOOL_LIMIT = 24
_CHECK_STATES = (*REQUIRED_CHECK_ANNOTATION_STATUSES, "missing", "denied", "blocked", "unconfirmed")


def watch_completion_fields(closing):
    """Expose settled verdicts without including commands, paths, or private text."""
    from wairu.spec_verification import spec_completion_summary

    completion = {}
    check = closing.get("required_check")
    if isinstance(check, dict) and check.get("status") in _CHECK_STATES:
        summary = {"status": check["status"]}
        for field in ("exit_code", "result_sequence"):
            if type(value := check.get(field)) is int:
                summary[field] = value
        if check["status"] == "inconsistent" and isinstance(runners := check.get("test_summary_conflicts"), list):
            supported = [runner for runner in RUNNER_LABELS if runner in runners]
            if supported:
                summary["test_summary_conflicts"] = supported
        if check["status"] == "unconfirmed" and isinstance(runner := check.get("test_pipeline_runner"), str):
            if runner in RUNNER_LABELS:
                summary["test_pipeline_runner"] = runner
        completion["required_check"] = summary
    edits = closing.get("required_edits")
    if isinstance(edits, dict) and edits.get("status") in ("passed", "missing"):
        completion["required_edits"] = {"status": edits["status"], **{
            f"{name}_count": len(rows) for name in ("edits", "missing", "unconfirmed")
            if isinstance(rows := edits.get(name), list)
        }}
    if spec := spec_completion_summary(closing.get("spec_verification")):
        if (paths := spec.pop("task_paths", None)) is not None:
            spec["tracking_file_count"] = len(paths)
        completion["spec_verification"] = spec
    return {"completion": completion} if completion else {}


def _owned_shell_job(jobs, turn_id, frame, job_id):
    step = frame.get("step")
    if not job_id or frame.get("name") != "run_command" or type(step) is not int:
        return {}
    if job_id != recorded_job_id(turn_id, step, frame["call_id"]):
        return {}
    try:
        return {"job_id": job_id, **jobs.observe_foreground(job_id, turn_id)}
    except (OSError, JobError, UninitializedJournal, sqlite3.Error):
        return {"job_id": job_id}


class _WatchFrames:
    def __init__(self):
        self.projector = CodingFrames(self._frame)
        self.tools = {}
        self.requests = {}
        self.proposals = {}
        self.pending_request = None
        self.budget_id = None
        self.pending_charge = False
        self.terminal = None
        self.completion_fields = {}
        self.headless_steering = False
        self.headless_cancellation = False
        self.headless_pause = False
        self.frames = []
        self.recorded_at = None

    def _frame(self, kind, **fields):
        sequence = fields.pop("at")
        fields.pop("replayed")
        if kind == "model.started":
            self.requests[sequence] = fields["step"], self.recorded_at
        elif kind.startswith("model.") and (request := fields.get("attempt_at")) in self.requests:
            if kind == "model.settled":
                self.proposals[sequence] = (request, fields["step"])
            if (elapsed := journal_elapsed_us(self.requests[request][1], self.recorded_at)) is not None:
                fields["request_elapsed_us"] = elapsed
        elif "call_id" in fields and kind.startswith(("tool.", "question.")) and not kind.startswith("tool.hook."):
            self._tool_frame(kind, fields, sequence)
        self.frames.append({"type": kind, **fields})

    def _tool_frame(self, kind, fields, sequence):
        key = fields.get("step"), fields["call_id"]
        marks = self.tools.setdefault(key, {})
        if "name" in fields:
            marks["name"] = fields["name"]
        elif "name" in marks:
            fields["name"] = marks["name"]
        if boundary := _TOOL_BOUNDARIES.get(kind):
            marks[boundary] = self.recorded_at
        if request_id := fields.get("request_id"):
            marks["request_id"] = request_id
        if kind in QUESTION_REQUEST_EVENTS:
            marks.update(question_id=fields["question_id"], deadline_ms=fields["deadline_ms"])
        stage = _TOOL_STAGES.get(kind)
        if kind == "tool.approval":
            if (elapsed := journal_elapsed_us(marks.get("approval_requested"), self.recorded_at)) is not None:
                fields["approval_wait_us"] = elapsed
            if fields["approved"]:
                marks["granted"] = self.recorded_at
            stage = "awaiting_effect" if fields["approved"] else "denied"
        if kind == "tool.started":
            if (elapsed := journal_elapsed_us(marks.get("granted"), self.recorded_at)) is not None:
                fields["approval_to_effect_us"] = elapsed
            if "job_id" in fields:
                marks["job_id"] = fields["job_id"]
        if stage is not None:
            marks["checkpoint"] = stage, sequence, self.recorded_at
        if kind == "tool.settled":
            for field, boundary in _TOOL_TIMINGS.items():
                if (elapsed := journal_elapsed_us(marks.get(boundary), self.recorded_at)) is not None:
                    fields[field] = elapsed
            del self.tools[key]

    def tool_checkpoints(self, turn_id, jobs):
        pending = sorted(self.tools.items(), key=lambda item: (
            item[1]["checkpoint"][0] != "awaiting_result", item[1]["checkpoint"][1],
        ))
        rows = []
        for (step, call_id), marks in pending[:_WATCH_TOOL_LIMIT]:
            stage, sequence, recorded_at = marks["checkpoint"]
            row = {"step": step, "call_id": call_id, "stage": stage, "stage_at": sequence,
                   "stage_recorded_at": recorded_at}
            if "name" in marks:
                row["name"] = marks["name"]
            if stage == "awaiting_approval" and "request_id" in marks:
                row["request_id"] = marks["request_id"]
            if stage == "awaiting_answer":
                row.update(question_id=marks["question_id"], deadline_ms=marks["deadline_ms"])
            row.update(_owned_shell_job(jobs, turn_id, row, marks.get("job_id")))
            rows.append(row)
        return {"pending": rows, "pending_total": len(pending)}

    def consume(self, event):
        self.frames = []
        self.recorded_at = event["at"]
        kind, body = event["kind"], event["body"]
        if kind == "turn.opened":
            self.budget_id = body.get("budget_id")
            self.headless_steering = body.get("headless_steering") is True
            self.headless_cancellation = body.get("headless_cancellation") is True
            self.headless_pause = body.get("headless_pause") is True
        self.projector.receipt(kind, body, event["seq"])
        self._track_request(kind, body, event["seq"])
        if kind in _TERMINALS:
            self.terminal = _TERMINALS[kind]
            if kind == "turn.closed":
                self.completion_fields = watch_completion_fields(body)
            if kind != "turn.cancelled":
                self.frames.append({"type": kind})
        elif kind == "recovery.blocked":
            self.frames.append({"type": kind, "state": body["state"]})
        elif not self.frames and kind in (*QUESTION_REQUEST_EVENTS, *QUESTION_RESOLUTION_EVENTS):
            self.frames.append({"type": kind})
        return self.frames

    def _track_request(self, kind, body, sequence):
        if kind == "attempt.started":
            self.pending_request = sequence, body["step"], self.recorded_at
            completion = body.get("completion") or {}
            self.pending_charge = completion.get("spend") is True
        elif self.pending_request is not None and kind in _REQUEST_BOUNDARIES:
            if kind == "context.retry.stopped" and not body.get("not_sent"):
                return
            attempt, step, _ = self.pending_request
            closed = body.get("attempt_sequence")
            if (closed == attempt if closed is not None else body.get("step") == step):
                self.pending_request = None
                self.pending_charge = False


def _stream_in(db, turn):
    row = db.execute(
        "SELECT tail, parent FROM streams WHERE workspace=? AND category=? AND id=?",
        (turn.workspace, turn.category, turn.id),
    ).fetchone()
    if row is None:
        raise ValueError("Unknown recorded turn in this workspace")
    return row


def _stream(turn):
    with turn.journal.transaction() as db:
        return _stream_in(db, turn)


def _model_checkpoint(turn, pending, cursor, *, active, budget_id=None):
    attempt, step, _ = pending
    staged = {}
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        if _stream_in(db, turn)["tail"] != cursor:
            return None
        observed = provider_activity_in(db, turn.id, attempt_sequence=attempt, step=step)
        visible = read_first_stream_text_in(db, turn.id, [attempt]).get(attempt)
        if budget_id:
            ledger = BudgetLedger(turn.journal, turn.workspace)
            staged = ledger.native_request_reply_state_in(db, budget_id, turn.budget_owner, turn.id, attempt)
    return {"attempt_at": attempt, "step": step, "coordinator_active": active,
            **observed,
            **staged,
            **({"first_visible_ms": visible // 1_000_000} if visible is not None else {})}


def watch_turn(journal, workspace, turn_id, emit, *, after=0, once=False, captures=(), recorded_captures=False):
    """Follow a bounded journal cursor without claiming the turn's lease."""
    from wairu.sessions.darwin_recording import find_darwin_recording

    if recording := find_darwin_recording(turn_id, include_interactive=True, journal=journal, workspace=workspace):
        from wairu.cli.turn_darwin_watch import watch_darwin_turn

        return watch_darwin_turn(recording, emit, schema=_SCHEMA, after=after, once=once,
                                 captures=captures, recorded_captures=recorded_captures)
    turn = CodingReceipts(journal, workspace, turn_id)
    stream = _stream(turn)
    tail = stream["tail"]
    if not 0 <= after <= tail:
        raise ValueError("Cursor is ahead of the committed turn")
    projection = _WatchFrames()
    base = {"schema": _SCHEMA, "turn_id": turn.id}
    cursor, shown_state = 0, None
    previous_checkpoint, last_sample = None, 0.0
    previous_tools, last_tools_sample = None, 0.0
    previous_steering = []
    previous_cancellation = None
    previous_pause = None
    text_pages, text_checked_through = {}, 0
    jobs = ProcessJobs(journal, workspace, stream["parent"] or f"headless-{turn.id}")
    trace_watch = None
    if captures or recorded_captures:
        from wairu.cli.turn_trace_watch import TurnTraceWatch

        trace_watch = TurnTraceWatch(turn, lambda record: emit({**base, **record}), captures, discover=recorded_captures)
    while True:
        while cursor < tail:
            events = journal.events(workspace, turn.category, turn.id, after=cursor, limit=min(100, tail - cursor))
            if not events:
                raise ValueError("The recorded turn changed while following its journal")
            for event in events:
                if event["seq"] != cursor + 1:
                    raise ValueError("The recorded turn has a missing journal sequence")
                cursor = event["seq"]
                frames = projection.consume(event)
                if frames and cursor > after:
                    for frame in frames:
                        if frame["type"] == "tool.settled" and frame.get("state") != "detached":
                            job = _owned_shell_job(jobs, turn.id, frame, frame.get("job_id"))
                            if usage := job.get("resource_usage"):
                                frame["resource_usage"] = usage
                            if frame.get("name") == SAVED_TEXT_READ_TOOL and frame["ok"] and frame["executed"]:
                                if text_checked_through < cursor:
                                    with journal.transaction() as db:
                                        db.execute("BEGIN")
                                        text_pages = saved_text_pages_in(db, journal, workspace, turn.id, through=tail)
                                        text_checked_through = tail
                                if page := text_pages.get(cursor):
                                    frame["saved_text_page"] = page
                                else:
                                    frame["saved_text_page_unavailable"] = True
                    emit({**base, "type": "receipt", "sequence": cursor, "recorded_at": event["at"], "events": frames})
        active = (projection.terminal not in ("closed", "archived")
                  and not (projection.headless_cancellation and projection.terminal == "cancelled") and turn.claimed())
        state = "active" if active else projection.terminal or "idle"
        if projection.headless_cancellation:
            with journal.transaction() as db:
                db.execute("BEGIN")
                coherent = _stream_in(db, turn)["tail"] == cursor
                stop = cancellation_receipt(db, workspace, turn.id) if coherent else None
                pause = pause_receipt_in(db, workspace, turn.id) if coherent and projection.headless_pause else None
            if pause and previous_pause != pause:
                emit({**base, "type": "watch.pause", "through_seq": cursor, **pause})
                previous_pause = pause
            if pause and pause["state"] in ("queued", "paused"):
                state = "pausing" if pause["state"] == "queued" else "paused"
            if stop and stop != previous_cancellation:
                emit({**base, "type": "watch.cancel", "through_seq": cursor, **stop})
                previous_cancellation = stop
            if stop and stop["state"] == "queued":
                state = "stopping"
        observed = cursor, state
        if ((pending := projection.pending_request) is not None and state not in _TERMINALS.values()
                and (active or observed != shown_state or projection.pending_charge)):
            budget_id = projection.budget_id if projection.pending_charge else None
            checkpoint = _model_checkpoint(turn, pending, cursor, active=active, budget_id=budget_id)
            now = time.monotonic()
            if checkpoint is not None and (checkpoint != previous_checkpoint or (active and now - last_sample >= 1)):
                sampled_at = datetime.now(timezone.utc).isoformat()
                age = journal_elapsed_us(pending[2], sampled_at)
                emit({**base, "type": "watch.model", "through_seq": cursor, "sampled_at": sampled_at, **checkpoint,
                      **({"request_age_us": age} if age is not None else {})})
                previous_checkpoint, last_sample = checkpoint, now
        if projection.tools and state not in _TERMINALS.values():
            checkpoint = {**projection.tool_checkpoints(turn.id, jobs), "coordinator_active": active}
            running = active or any(row.get("job_state") in ACTIVE_JOB_STATES for row in checkpoint["pending"])
            now = time.monotonic()
            if (checkpoint != previous_tools or (running and now - last_tools_sample >= 1)) and _stream(turn)["tail"] == cursor:
                sampled_at = datetime.now(timezone.utc).isoformat()
                rows = []
                for row in checkpoint["pending"]:
                    age = journal_elapsed_us(row["stage_recorded_at"], sampled_at)
                    rows.append({**row, **({"stage_age_us": age} if age is not None else {})})
                emit({**base, "type": "watch.tools", "through_seq": cursor, "sampled_at": sampled_at,
                      **checkpoint, "pending": rows})
                previous_tools, last_tools_sample = checkpoint, now
        if projection.headless_steering:
            steering = steering_receipts(journal, workspace, turn.id, through=cursor)
            if steering is not None and steering != previous_steering:
                emit({**base, "type": "watch.steering", "through_seq": cursor, "commands": steering})
                previous_steering = steering
        if observed != shown_state:
            completion = projection.completion_fields if state == "closed" else {}
            emit({**base, "type": "watch.state", "through_seq": cursor, "state": state, **completion})
            shown_state = observed
        terminal = state in _TERMINALS.values()
        trace_active = trace_watch and trace_watch.poll(cursor, projection, snapshot=once, terminal=terminal)
        if once or (terminal and not trace_active):
            return
        time.sleep(0.25)
        tail = _stream(turn)["tail"]
        if tail < cursor:
            raise ValueError("The recorded turn changed while following its journal")


def format_watch_record(record):
    from wairu.host.job_access import plain_output

    if record["type"] in ("watch.trace", "watch.trace_state"):
        from wairu.cli.turn_trace_watch import format_trace_watch

        return plain_output(format_trace_watch(record))
    if record.get("engine") == "darwin" and record["type"] == "receipt":
        from wairu.sessions.darwin_activity import format_darwin_receipt

        return plain_output(format_darwin_receipt(record))
    if record["type"] == "watch.steering":
        lines = []
        for item in record["commands"]:
            if item["state"] == "rejected":
                lines.append(f"Steering {item['position']} · {item['state']} · invalid command ID")
            else:
                lines.append(f"Steering {item['position']} · {item['state']} · "
                             f"{item['command_id']}")
        return "\n".join(lines)
    if record["type"] == "watch.cancel":
        cursor = record["stop_seq"] or record["at"]
        return f"Cancellation {record['state']} · journal #{cursor}"
    if record["type"] == "watch.pause":
        cursor = record["resume_seq"] or record["pause_seq"] or record["at"]
        return f"Pause {record['state']} · journal #{cursor}"
    if record["type"] == "watch.state":
        from wairu.spec_verification import spec_completion_notices

        lines = [f"Turn {record['turn_id']} · {record['state']} · through #{record['through_seq']}"]
        if record.get("engine") == "darwin":
            from wairu.sessions.darwin_activity import format_darwin_watch_state

            lines.extend(format_darwin_watch_state(record))
        completion = record.get("completion", {})
        if check := completion.get("required_check"):
            lines.append(f"Required shell check {required_check_summary(check)}.")
        if edits := completion.get("required_edits"):
            if edits["status"] == "missing":
                lines.append(f"Required edits missing · {edits.get('missing_count', 0)} paths.")
            else:
                lines.append(f"Required edits recorded · {edits.get('edits_count', 0)} paths.")
        if spec := completion.get("spec_verification"):
            lines.extend(spec_completion_notices(spec, show_verdict=not check or check["status"] == "passed"))
        return plain_output("\n".join(lines))
    if record["type"] == "watch.model":
        parts = [f"#{record['attempt_at']} model checkpoint", "active turn" if record["coordinator_active"] else "idle turn"]
        if "instance" in record:
            parts.append(f"{record['instance']}:{record['model']}")
        if phase := record.get("provider_phase"):
            parts.append(f"last observed {format_provider_phase(phase)}")
        if accounting := record.get("openrouter_native_reply"):
            parts.append(format_openrouter_reply_state(accounting))
        elif record.get("card_native_reply"):
            parts.append("verified reply retained for settlement")
        parts.extend(format_dispatch_timing(record.get("dispatch_timing")))
        parts.extend(format_client_timing(record))
        parts.extend(format_stream_activity(record.get("stream_activity")))
        if "status_code" in record:
            parts.append(f"HTTP {record['status_code']}")
        elif "exchange" in record:
            parts.append(f"HTTP exchange {record['exchange']}")
        parts.extend(format_wire_transfer(record.get("http_transfer"), outcome=record.get("http_outcome")))
        parts.extend(format_prepared_context(record.get("prepared_context", {})))
        if native := format_native_input(record.get("native_input")):
            parts.append(f"Prepared wire input · {native}")
        if change := format_prepared_change(record.get("context_change")):
            parts.append(change)
        if "request_age_us" in record:
            parts.append(f"age {format_elapsed_us(record['request_age_us'])}")
        if "first_visible_ms" in record:
            parts.append(f"first text {record['first_visible_ms']:,} ms")
        return plain_output(" · ".join(parts))
    if record["type"] == "watch.tools":
        return _format_pending_tools(record, plain_output)
    lines = []
    for event in record["events"]:
        label = f"#{record['sequence']} {event['type']}"
        if name := event.get("name"):
            label += f" · {name}"
        if (step := event.get("step")) is not None:
            label += f" · step {step}"
        if event["type"].startswith("tool.hook."):
            label += f" · {event['call_id']} · {event['phase']}"
            if "elapsed_ns" in event:
                label += f" · {event['state']} · {format_elapsed_us(event['elapsed_ns'] // 1000)}"
                if event["phase"] == "pre_tool":
                    label += " · " + ("allowed" if event["allowed"] else "denied")
        if question_id := event.get("question_id"):
            label += f" · {question_id}"
            if state := event.get("state"):
                label += f" · {state}"
            if "question_wait_ms" in event:
                label += f" · question wait {event['question_wait_ms']:,} ms"
        if event.get("type") == "tool.settled":
            if counts := event.get("source_ranges"):
                label += " · " + format_source_range_summary(counts)
            else:
                label += " · " + ("ok" if event["ok"] else "failed" if event["executed"] else "skipped")
        elif "approved" in event:
            label += " · " + ("allowed" if event["approved"] else "denied")
        if error := event.get("error_code"):
            label += f" · {error}"
        if count := event.get("ready_files_observed"):
            label += f" · observed {count} readiness files"
        if count := event.get("ready_edits_observed"):
            label += f" · verified {count} required edit{'s' if count != 1 else ''}"
        if event.get("independent") is True:
            label += " · independent checkpoint"
        if event["type"] == "tools.stalled":
            label += " · " + event["reason"].replace("_", " ")
            if rounds := event["rounds"]:
                label += " · proposals " + ", ".join(f"#{round_['proposal_at']}" for round_ in rounds)
        if event["type"] == "edit.read_recovery":
            label += f" · {event['reason'].replace('_', ' ')}"
            if sources := event.get("source_result_sequences"):
                label += f" · {event['file_count']} files · source results " + ", ".join(f"#{seq}" for seq in sources)
            else:
                label += f" · source result #{event['result_sequence']}"
        if event["type"] == "edit.read_recovery.refreshed":
            count = event["file_count"]
            label += f" · refreshed {count} file{'s' if count != 1 else ''} · reservation #{event['reservation_sequence']}"
        if stall := event.get("tool_stall_at"):
            disposition = {
                "tools.stall_closed": "closed locally after tool stop",
                "check.reminder": "verification after tool stop",
            }.get(event["type"], "synthesis after tool stop")
            label += f" · {disposition} #{stall}"
        if event.get("exit_code") is not None:
            label += f" · exit {event['exit_code']}"
        if usage := event.get("resource_usage"):
            label += f" · {format_resource_usage(usage)}"
        if event["type"] in ("context.pressure", *ROLLING_COMPACTION_EVENTS, *ROLLING_SKIP_EVENTS):
            if "saved_text_read_count" in event:
                label += f" · {event['saved_text_read_count']} saved text reads"
            for field in ("outcome", "summary_outcome"):
                if value := event.get(field):
                    label += f" · {value.replace('_', ' ')}"
            for unit in ("tokens", "bytes"):
                for title in ("before", "after", "watermark"):
                    if (field := f"{title}_{unit}") in event:
                        basis = "provider-rendered" if unit == "tokens" and "tokenizer_window" in event else "estimated"
                        label += f" · {title} {event[field]:,} {basis} {unit}"
        if event["type"] in FOREGROUND_TOKENIZER_FALLBACK_EVENTS:
            label += " · local estimates · " + event["reason"].replace("_", " ")
        if event["type"] == "model.retry_scheduled" and event.get("reason") == "stream_idle":
            label += (f" · stream idle · original request #{event['previous_attempt']}"
                      " · additional charge possible")
        if event["type"] == "model.pool_cooldown":
            deadline = datetime.fromtimestamp(event["until_ms"] / 1000, timezone.utc)
            label += f" · {event['target']} · HTTP 429 · until {deadline.isoformat(timespec='milliseconds')}"
        if event["type"] == "context.feedback_offloaded":
            label += f" · {format_feedback_offload(event)}"
        if page := event.get("saved_text_page"):
            label += f" · {format_saved_text_range(page)}"
        elif event.get("saved_text_page_unavailable"):
            label += " · historical text range evidence unavailable"
        for field, title in (("request_elapsed_us", "request"), ("approval_wait_us", "approval"),
                             ("approval_to_effect_us", "approval to effect"),
                             ("effect_to_result_us", "effect to result")):
            if field in event:
                label += f" · {title} {format_elapsed_us(event[field])}"
        lines.append(plain_output(label))
        lines.extend(format_test_output_rows(event))
    return "\n".join(lines)


def _format_pending_tools(record, plain_output):
    lines = []
    for row in record["pending"]:
        parts = [f"#{row['stage_at']} {row.get('name') or 'Tool'}", row["stage"].replace("_", " ")]
        if "stage_age_us" in row:
            parts.append(format_elapsed_us(row["stage_age_us"]))
        if request_id := row.get("request_id"):
            parts.append(f"review {request_id}")
        if question_id := row.get("question_id"):
            parts.append(f"question {question_id}")
        if "job_state" in row:
            parts.append(f"job {row['job_state']}")
            if "supervisor_exit_code" in row:
                parts.append(f"supervisor exit {row['supervisor_exit_code']} before command start")
            if used := row.get("startup_retries_used"):
                parts.append(f"startup retries used {used}")
            parts.append(f"{row['stdout_bytes']:,} stdout bytes · {row['stderr_bytes']:,} stderr bytes retained")
        if usage := row.get("resource_usage"):
            parts.append(format_resource_usage(usage))
        elif sample := row.get("process_sample"):
            parts.append(format_live_process_activity(sample))
        lines.append(plain_output(" · ".join(parts)))
    if omitted := record["pending_total"] - len(record["pending"]):
        lines.append(f"{omitted:,} more pending tools")
    return "\n".join(lines)
