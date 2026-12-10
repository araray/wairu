"""Follow committed Darwin activity without opening a provider or taking the turn lease."""

from __future__ import annotations

from time import sleep

from wairu.cli.turn_trace_watch import TurnTraceWatch
from wairu.sessions.darwin_attempts import FLY_ATTEMPTS
from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING
from wairu.sessions.darwin_shared_review import DARWIN_REVIEW_DECIDED
from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
from wairu.sessions.journal import format_elapsed_us
from wairu.sessions.trace_context import PUBLIC_TOOLS
from wairu.sessions.trace_darwin_turn import DARWIN_SHELL_EXIT, format_darwin_shell_exit

_CHECK_STATES = {"missing", "passed", "failed", "timed_out", "denied", "blocked", "unconfirmed", "inconsistent"}
_EFFECT_STATES = {"started", "succeeded", "failed", "unknown", "skipped", "detached"}


def _tool_name(value):
    return value if isinstance(value, str) and value in PUBLIC_TOOLS else "other"


class DarwinWatch:
    def __init__(self, recording):
        self.recording = recording
        self.routes = {}
        self.attempts = {}
        self.effects = {}
        self.verifier = None

    def tail(self):
        writer = self.recording.writer
        with writer.journal.transaction() as db:
            result = db.execute(
                "SELECT tail FROM streams WHERE id=? AND workspace=? AND category=?",
                (writer.id, writer.workspace, writer.category),
            ).fetchone()
        if result is None or result["tail"] < writer.tail:
            raise ValueError("The recorded Darwin turn changed while following its journal.")
        return result["tail"]

    def trace_link(self, run, route):
        key = run, route["provider_request"], route["route_ordinal"]
        number = self.routes.get(key)
        if number is not None:
            receipt = self.recording.attempts[number]
            if all(receipt.get(field) == route[field] for field in ("configured_instance", "model")):
                return {"attempt_at": self.recording.attempt_sequences[number], "model_call": number}
        return {}

    def tool_trace_link(self, run, frame):
        return self.recording.tool_lineage.trace_link(
            run, frame["call"], frame.get("tool"), effect=frame["type"].startswith("effect."),
        )

    def consume(self, event):
        recording = self.recording
        previous = recording.extra.copy()
        body = event["body"]
        recording.apply_receipt(event)
        if event["kind"] == DARWIN_REVIEW_DECIDED:
            approval = recording.extra["pending_approval"]
            lineage = recording.tool_lineage
            return [{"type": "darwin.approval", "tool": _tool_name(approval["act"]["action"]["name"]),
                     "state": approval["decision"], **lineage.coordinates(lineage.pending_review)}]
        if event["kind"] != "darwin.checkpoint":
            return [{"type": event["kind"]}]
        return [*self._attempts(body), *self._boundaries(body, previous), *self._effects(body, event["seq"])]

    def _attempts(self, body):
        fields = ("phase", "provider", "configured_instance", "model", "outcome", "elapsed_ns",
                  "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens", "reported_cost_usd", "cost")
        for attempt in (body.get(FLY_ATTEMPTS) or {}).get("recent", ()):
            number = attempt["number"]
            if attempt == self.attempts.get(number):
                continue
            self.attempts[number] = attempt
            if link := attempt.get("trace"):
                key = link["run"], link["request"], link["ordinal"]
                if self.routes.setdefault(key, number) != number:
                    raise ValueError("Darwin journal reuses a provider attempt identity.")
            yield {
                "type": "darwin.model_started" if attempt["outcome"] == "started" else "darwin.model_settled",
                "model_call": number, "attempt_at": self.recording.attempt_sequences[number],
                **{field: attempt[field] for field in fields if field in attempt},
            }

    def _boundaries(self, body, previous):
        if (decision := body.get("pending_native_decision")) and decision != previous.get("pending_native_decision"):
            prior = previous.get("pending_native_decision") or {}
            if (number := decision["attempt"]) != prior.get("attempt"):
                yield {"type": "darwin.decision_saved", "tool": _tool_name(decision["proposal"]["action"]["name"]),
                       "model_call": number}
        if (approval := body.get("pending_approval")) and approval != previous.get("pending_approval"):
            decision = approval["decision"]
            if decision in ("waiting", "denied"):
                lineage = self.recording.tool_lineage
                yield {"type": "darwin.approval", "tool": _tool_name(approval["act"]["action"]["name"]), "state": decision,
                       **lineage.coordinates(lineage.pending_review)}
        elif body.get("darwin_review_trace") and (review := self.recording.tool_lineage.pending_review):
            state = self.recording.extra["pending_approval"]["decision"]
            yield {"type": "darwin.approval", "state": state, "reopened": True, **review}
        if (hook := body.get("pending_tool_hook")) and hook != previous.get("pending_tool_hook"):
            if hook["phase"] in ("pre_tool", "post_tool"):
                yield {"type": "darwin.hook_started", "tool": _tool_name(hook["tool"]), "phase": hook["phase"]}
        elif "pending_tool_hook" in body and hook is None and (prior_hook := previous.get("pending_tool_hook")):
            if prior_hook["phase"] in ("pre_tool", "post_tool"):
                yield {"type": "darwin.hook_settled", "tool": _tool_name(prior_hook["tool"]), "phase": prior_hook["phase"]}
        if body.get("pending_verifier") is True and previous.get("pending_verifier") is not True:
            self.verifier = {"type": "darwin.verifier", "state": "started"}
            yield self.verifier
        settled_now = body.get("pending_verifier") is False and previous.get("pending_verifier") is True
        if (not self.recording.extra.get("pending_verifier") and (report := self.recording.extra.get("check_report"))
                and (settled_now or report != previous.get("check_report"))):
            verdict = report.get("checkpoint", report) if report.get("status") == "missing" else report
            if verdict.get("status") in _CHECK_STATES:
                event = {"type": "darwin.verifier", "state": verdict["status"],
                         **({"exit_code": code} if type(code := verdict.get("exit_code")) is int else {})}
                if event != self.verifier:
                    self.verifier = event
                    yield event

    def _effects(self, body, sequence):
        recording = self.recording
        current = body.get("darwin_effect")
        observed = ([current] if current else []) + body.get("darwin_recovered_effects", [])
        for identity in dict.fromkeys(item["id"] for item in observed):
            effect = recording.native_effects[identity]
            previous = self.effects.get(identity)
            self.effects[identity] = effect
            lineage = recording.tool_lineage
            linked = lineage.coordinates(lineage.effects.get(identity))
            if (shell_exit := recording.shell_exits.get(identity)) is not None and shell_exit["sequence"] == sequence:
                yield {"type": DARWIN_SHELL_EXIT, "shell_exit": shell_exit, **linked}
            elif effect != previous and effect["state"] in _EFFECT_STATES:
                yield {"type": "darwin.effect", "effect": identity, "tool": _tool_name(effect["tool"]),
                       "state": effect["state"], "recovered": effect["recovered"], **linked}
        if (saved := body.get("pending_shell_observation")) and saved != previous.get("pending_shell_observation"):
            yield {"type": "darwin.observation_ready", "effect": saved["effect"]}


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
        else:
            state = "active" if coordinator.claimed() else "idle"
        if published != (writer.tail, state):
            emit({**base, "type": "watch.state", "through_seq": writer.tail, "state": state})
            published = writer.tail, state
        terminal = not recording.pending
        trace_active = trace_watch and trace_watch.poll(writer.tail, projection, snapshot=once, terminal=terminal)
        if once or (terminal and not trace_active):
            return
        sleep(.25)
        tail = projection.tail()


def format_darwin_receipt(record):
    lines = []
    for event in record["events"]:
        if event["type"] == DARWIN_SHELL_EXIT:
            lines.extend(format_darwin_shell_exit(event["shell_exit"]))
            continue
        parts = [f"#{record['sequence']} {event['type'].removeprefix('darwin.').replace('_', ' ')}"]
        if "model_call" in event:
            parts.append(f"call {event['model_call']}")
        parts.extend(str(event[key]) for key in ("phase", "tool", "state", "outcome") if key in event)
        if (instance := event.get("configured_instance") or event.get("provider")) and "model" in event:
            parts.append(f"{instance}:{event['model']}")
        if "elapsed_ns" in event:
            parts.append(format_elapsed_us(event["elapsed_ns"] // 1000))
        parts.extend(f"{event[key]:,} {label} tokens" for key, label in (
            ("prompt_tokens", "input"), ("completion_tokens", "output"),
        ) if key in event)
        if "exit_code" in event:
            parts.append(f"exit {event['exit_code']}")
        if event.get("recovered"):
            parts.append("recovered")
        lines.append(" · ".join(parts))
    return "\n".join(lines)
