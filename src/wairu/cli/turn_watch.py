"""Read committed coding activity from a separate terminal."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from wairu.cli.headless_jsonl import CodingFrames
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import format_elapsed_us, journal_elapsed_us
from wairu.sessions.recorded_provider import provider_activity_fields, provider_outcomes_in, read_first_stream_text_in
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


class _WatchFrames:
    def __init__(self):
        self.projector = CodingFrames(self._frame)
        self.tools = {}
        self.requests = {}
        self.pending_request = None
        self.terminal = None
        self.frames = []
        self.recorded_at = None

    def _frame(self, kind, **fields):
        sequence = fields.pop("at")
        fields.pop("replayed")
        if kind == "model.started":
            self.requests[sequence] = self.recorded_at
        elif kind.startswith("model.") and (request := fields.get("attempt_at")) in self.requests:
            if (elapsed := journal_elapsed_us(self.requests[request], self.recorded_at)) is not None:
                fields["request_elapsed_us"] = elapsed
        elif "call_id" in fields and kind.startswith("tool."):
            self._tool_frame(kind, fields)
        self.frames.append({"type": kind, **fields})

    def _tool_frame(self, kind, fields):
        key = fields.get("step"), fields["call_id"]
        marks = self.tools.setdefault(key, {})
        if "name" in fields:
            marks["name"] = fields["name"]
        elif "name" in marks:
            fields["name"] = marks["name"]
        if boundary := _TOOL_BOUNDARIES.get(kind):
            marks[boundary] = self.recorded_at
        if kind == "tool.approval":
            if (elapsed := journal_elapsed_us(marks.get("approval_requested"), self.recorded_at)) is not None:
                fields["approval_wait_us"] = elapsed
            if fields["approved"]:
                marks["granted"] = self.recorded_at
        if kind == "tool.started":
            if (elapsed := journal_elapsed_us(marks.get("granted"), self.recorded_at)) is not None:
                fields["approval_to_effect_us"] = elapsed
        if kind == "tool.settled":
            for field, boundary in _TOOL_TIMINGS.items():
                if (elapsed := journal_elapsed_us(marks.get(boundary), self.recorded_at)) is not None:
                    fields[field] = elapsed
            del self.tools[key]

    def consume(self, event):
        self.frames = []
        self.recorded_at = event["at"]
        kind, body = event["kind"], event["body"]
        self.projector.receipt(kind, body, event["seq"])
        self._track_request(kind, body, event["seq"])
        if kind in _TERMINALS:
            self.terminal = _TERMINALS[kind]
            self.frames.append({"type": kind})
        elif kind == "recovery.blocked":
            self.frames.append({"type": kind, "state": body["state"]})
        elif kind in ("question.requested", "question.form.requested", "question.resolved", "question.form.resolved"):
            self.frames.append({"type": kind})
        return self.frames

    def _track_request(self, kind, body, sequence):
        if kind == "attempt.started":
            self.pending_request = sequence, body["step"], self.recorded_at
        elif self.pending_request is not None and kind in _REQUEST_BOUNDARIES:
            if kind == "context.retry.stopped" and not body.get("not_sent"):
                return
            attempt, step, _ = self.pending_request
            closed = body.get("attempt_sequence")
            if (closed == attempt if closed is not None else body.get("step") == step):
                self.pending_request = None


def _tail_in(db, turn):
    row = db.execute(
        "SELECT tail FROM streams WHERE workspace=? AND category=? AND id=?",
        (turn.workspace, turn.category, turn.id),
    ).fetchone()
    if row is None:
        raise ValueError("Unknown recorded turn in this workspace")
    return row["tail"]


def _tail(turn):
    with turn.journal.transaction() as db:
        return _tail_in(db, turn)


def _model_checkpoint(turn, pending, cursor, *, active):
    attempt, step, _ = pending
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        if _tail_in(db, turn) != cursor:
            return None
        observed = provider_outcomes_in(db, turn.id, attempt_sequence=attempt, step=step)
        visible = read_first_stream_text_in(db, turn.id, [attempt]).get(attempt)
    return {"attempt_at": attempt, "step": step, "coordinator_active": active,
            **(provider_activity_fields(observed) if observed else {}),
            **({"first_visible_ms": visible // 1_000_000} if visible is not None else {})}


def watch_turn(journal, workspace, turn_id, emit, *, after=0, once=False):
    """Follow a bounded journal cursor without claiming the turn's lease."""
    turn = CodingReceipts(journal, workspace, turn_id)
    tail = _tail(turn)
    if not 0 <= after <= tail:
        raise ValueError("Cursor is ahead of the committed turn")
    projection = _WatchFrames()
    base = {"schema": _SCHEMA, "turn_id": turn.id}
    cursor, shown_state = 0, None
    previous_checkpoint, last_sample = None, 0.0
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
                    emit({**base, "type": "receipt", "sequence": cursor, "recorded_at": event["at"], "events": frames})
        active = projection.terminal not in ("closed", "archived") and turn.claimed()
        state = "active" if active else projection.terminal or "idle"
        observed = cursor, state
        if ((pending := projection.pending_request) is not None and state not in _TERMINALS.values()
                and (active or observed != shown_state)):
            checkpoint = _model_checkpoint(turn, pending, cursor, active=active)
            now = time.monotonic()
            if checkpoint is not None and (checkpoint != previous_checkpoint or active and now - last_sample >= 1):
                sampled_at = datetime.now(timezone.utc).isoformat()
                age = journal_elapsed_us(pending[2], sampled_at)
                emit({**base, "type": "watch.model", "through_seq": cursor, "sampled_at": sampled_at, **checkpoint,
                      **({"request_age_us": age} if age is not None else {})})
                previous_checkpoint, last_sample = checkpoint, now
        if observed != shown_state:
            emit({**base, "type": "watch.state", "through_seq": cursor, "state": state})
            shown_state = observed
        if once or state in _TERMINALS.values():
            return
        time.sleep(0.25)
        tail = _tail(turn)
        if tail < cursor:
            raise ValueError("The recorded turn changed while following its journal")


def format_watch_record(record):
    from wairu.host.job_access import plain_output

    if record["type"] == "watch.state":
        return f"Turn {record['turn_id']} · {record['state']} · through #{record['through_seq']}"
    if record["type"] == "watch.model":
        parts = [f"#{record['attempt_at']} model checkpoint", "active turn" if record["coordinator_active"] else "idle turn"]
        if "instance" in record:
            parts.append(f"{record['instance']}:{record['model']}")
        if phase := record.get("provider_phase"):
            parts.append(f"last observed {phase.replace('_', ' ')}")
        if "status_code" in record:
            parts.append(f"HTTP {record['status_code']}")
        elif "exchange" in record:
            parts.append(f"HTTP exchange {record['exchange']}")
        if "request_age_us" in record:
            parts.append(f"age {format_elapsed_us(record['request_age_us'])}")
        if "first_visible_ms" in record:
            parts.append(f"first text {record['first_visible_ms']:,} ms")
        return plain_output(" · ".join(parts))
    lines = []
    for event in record["events"]:
        label = f"#{record['sequence']} {event['type']}"
        if name := event.get("name"):
            label += f" · {name}"
        if (step := event.get("step")) is not None:
            label += f" · step {step}"
        if event.get("type") == "tool.settled":
            label += " · " + ("ok" if event["ok"] else "failed" if event["executed"] else "skipped")
        elif "approved" in event:
            label += " · " + ("allowed" if event["approved"] else "denied")
        if "exit_code" in event:
            label += f" · exit {event['exit_code']}"
        for field, title in (("request_elapsed_us", "request"), ("approval_wait_us", "approval"),
                             ("approval_to_effect_us", "approval to effect"),
                             ("effect_to_result_us", "effect to result")):
            if field in event:
                label += f" · {title} {format_elapsed_us(event[field])}"
        lines.append(plain_output(label))
    return "\n".join(lines)
