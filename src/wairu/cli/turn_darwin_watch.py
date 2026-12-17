"""Follow committed Darwin activity without opening a provider or taking the turn lease."""

from __future__ import annotations

from time import sleep

from wairu.cli.turn_trace_watch import TurnTraceWatch
from wairu.cli.turn_watch import watch_completion_fields
from wairu.sessions.darwin_activity import DarwinWatch
from wairu.sessions.darwin_parent_spending import (
    parent_pool_operator_status,
    parent_recovery_status,
)
from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING
from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
from wairu.sessions.turn_pausing import SHARED_DARWIN_PAUSE, pending_pause


def watch_darwin_turn(recording, emit, *, schema, after, once, captures, recorded_captures):
    writer = recording.writer
    coordinator = (DarwinVerifierReceipts(writer.parent, journal=writer.journal, workspace=writer.workspace).writer
                   if writer.category == INTERACTIVE_DARWIN_RECORDING else writer)
    projection = DarwinWatch(recording)
    tail = projection.tail()
    if not 0 <= after <= tail:
        raise ValueError("Cursor is ahead of the committed turn")
    base = {"schema": schema, "turn_id": writer.id, "engine": "darwin"}
    trace_watch = (TurnTraceWatch(writer, lambda record: emit({**base, **record}), captures,
                                  discover=recorded_captures, darwin=True)
                   if captures or recorded_captures else None)
    published = None
    while True:
        while writer.tail < tail:
            page = writer.journal.events(writer.workspace, writer.category, writer.id, after=writer.tail,
                                         limit=min(100, tail - writer.tail))
            if not page:
                raise ValueError("The recorded Darwin turn changed while following its journal.")
            for event in page:
                frames = projection.consume(event)
                if frames and writer.tail > after:
                    emit({**base, "type": "receipt", "sequence": writer.tail, "recorded_at": event["at"], "events": frames})
        if recording.completed is not None:
            state = "closed"
        elif recording.abandoned:
            state = "abandoned"
        elif recording.paused:
            state = "paused"
        else:
            state = "active" if coordinator.claimed() else "idle"
        details = parent_pool_operator_status(recording)
        if recording.pending and recording.opening.get(SHARED_DARWIN_PAUSE):
            if pause := pending_pause(writer):
                details["pause"] = pause
                if pause["state"] == "queued":
                    state = "pausing"
        if recording.pending and (phase := parent_recovery_status(recording, pin_cursor=True)):
            details["parent_phase"] = phase
        position = writer.tail, state, details
        if published != position:
            completion = watch_completion_fields(recording.completed) if recording.completed is not None else {}
            emit({**base, "type": "watch.state", "through_seq": writer.tail, "state": state, **details, **completion})
            published = position
        terminal = not recording.pending
        trace_active = trace_watch and trace_watch.poll(writer.tail, projection, snapshot=once, terminal=terminal)
        if once or (terminal and not trace_active):
            return
        sleep(.25)
        tail = projection.tail()
