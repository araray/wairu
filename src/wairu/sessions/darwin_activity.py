"""Project committed Darwin receipts without exposing prompts, arguments or output."""

from datetime import datetime, timezone

from wairu.sessions.darwin_attempts import FLY_ATTEMPTS
from wairu.sessions.darwin_effects import EDITOR_IDEMPOTENT_TOOL
from wairu.sessions.darwin_parent_spending import (
    PARENT_POOL_RETRY,
    PARENT_REJECTION,
    parent_pool_attempt_target,
)
from wairu.sessions.darwin_read_observation import READ_OBSERVATION, read_observation_metadata
from wairu.sessions.darwin_recording import (
    DARWIN_HOOK_SKIPPED,
    DARWIN_OPERATOR_INTERRUPTED,
    DARWIN_SHELL_OBSERVED,
)
from wairu.sessions.darwin_retry import RETRY_AUTHORIZATION, RETRY_AUTHORIZED_EVENT
from wairu.sessions.darwin_shared_review import DARWIN_REVIEW_DECIDED, approval_display_state
from wairu.sessions.darwin_steering import STEERING_BINDING
from wairu.sessions.darwin_verifier_job import pending_verifier_job, verifier_job_key
from wairu.sessions.journal import format_elapsed_us
from wairu.sessions.trace_context import PUBLIC_TOOLS
from wairu.sessions.trace_darwin_turn import DARWIN_SHELL_EXIT, format_darwin_shell_exit
from wairu.sessions.turn_pausing import (
    DARWIN_PAUSED,
    DARWIN_PAUSED_EVENT,
    DARWIN_RESUMED,
    DARWIN_RESUMED_EVENT,
)

_CHECK_STATES = {"missing", "passed", "failed", "timed_out", "denied", "blocked", "unconfirmed", "inconsistent", "superseded"}
_EFFECT_STATES = {"started", "succeeded", "failed", "unknown", "skipped", "detached"}


def _tool_name(value):
    return value if isinstance(value, str) and value in PUBLIC_TOOLS else "other"


def _verifier_job_fields(job):
    if not job:
        return {}
    return {"job_id": job["id"], **({"iteration": job["iteration"]} if "iteration" in job else {})}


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
        if event["kind"] == DARWIN_HOOK_SKIPPED:
            skipped = recording.skipped_post_tool_hooks[body["reviewed_at"]]
            return [{"type": "darwin.hook_skipped", **{key: skipped[key] for key in (
                "tool", "phase", "effect", "state", "outcome", "reviewed_at",
            )}}]
        if event["kind"] == DARWIN_SHELL_OBSERVED:
            receipt, _ = recording.shell_owner_observations[body["effect"]]
            return [{"type": DARWIN_SHELL_OBSERVED, "tool": "run_command", **receipt}]
        if event["kind"] == PARENT_POOL_RETRY:
            return [{"type": PARENT_POOL_RETRY, "attempts": body["attempts"], "reviewed_at": body["reviewed_at"]}]
        if event["kind"] in ("question.requested", "question.form.requested", "question.resolved", "question.form.resolved",
                             "question.background.requested", "question.background.resolved"):
            return [{"type": "darwin.question", "tool": body["call_id"], "model_call": body["step"],
                     "question_id": body["question_id"], "at": body.get("at", event["seq"]),
                     **({"deadline_ms": body["deadline_ms"]} if "deadline_ms" in body else {}),
                     "state": "background" if body.get("state") == "pending" else body.get("state", "pending")}]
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
                **({"resend_of": original} if (original := self.recording.provider_resends.get(number)) else {}),
                **({"steering_count": len(binding["commands"])} if (binding := body.get(STEERING_BINDING))
                   and binding["attempt"] == number and binding["commands"] else {}),
                **{field: attempt[field] for field in fields if field in attempt},
            }

    def _boundaries(self, body, previous):
        if rejection := body.get(PARENT_REJECTION):
            number = rejection["number"]
            deadline = rejection.get("until_ms")
            yield {
                "type": "model.pool_cooldown" if deadline is not None else "darwin.model_rate_limited",
                "model_call": number, "attempt_at": self.recording.attempt_sequences[number],
                "target": parent_pool_attempt_target(self.recording, number), "status_code": rejection["status"],
                **({"until_ms": deadline} if deadline is not None else {}),
            }
        if DARWIN_PAUSED in body:
            yield {"type": DARWIN_PAUSED_EVENT}
        elif DARWIN_RESUMED in body:
            yield {"type": DARWIN_RESUMED_EVENT}
        if retry := body.get(RETRY_AUTHORIZATION):
            yield {"type": RETRY_AUTHORIZED_EVENT, "model_call": retry["attempt"], "attempt_at": retry["attempt_at"]}
        if body.get("operator_interrupted") is True:
            yield {"type": DARWIN_OPERATOR_INTERRUPTED}
        if (tool := body.get(EDITOR_IDEMPOTENT_TOOL)) and self.recording.opening.get("editor_buffer_guard"):
            yield {"type": "darwin.idempotent_tool", "tool": _tool_name(tool["tool"]),
                   "call": tool["call"], "state": tool["state"]}
        if (decision := body.get("pending_native_decision")) and decision != previous.get("pending_native_decision"):
            prior = previous.get("pending_native_decision") or {}
            if (number := decision["attempt"]) != prior.get("attempt"):
                yield {"type": "darwin.decision_saved", "tool": _tool_name(decision["proposal"]["action"]["name"]),
                       "model_call": number}
        if (approval := body.get("pending_approval")) and approval != previous.get("pending_approval"):
            decision = approval_display_state(approval)
            if decision in ("waiting", "denied", "stale"):
                lineage = self.recording.tool_lineage
                yield {"type": "darwin.approval", "tool": _tool_name(approval["act"]["action"]["name"]), "state": decision,
                       **lineage.coordinates(lineage.pending_review)}
        elif body.get("darwin_review_trace") and (review := self.recording.tool_lineage.pending_review):
            state = self.recording.extra["pending_approval"]["decision"]
            yield {"type": "darwin.approval", "state": state, "reopened": True,
                   "tool": _tool_name(review["tool"]), **self.recording.tool_lineage.coordinates(review)}
        if (saved := body.get("pending_shell_observation")) and saved != previous.get("pending_shell_observation"):
            yield {"type": "darwin.observation_ready", "effect": saved["effect"]}
        for key in ("pending_coordination_observation", "pending_file_observation"):
            if key in body and body[key] is None and "iteration" in body and (saved := previous.get(key)):
                action = saved["act"]
                yield {"type": "darwin.observation_committed", "effect": saved["effect"],
                       "tool": _tool_name(action["action"]["name"]), "iteration": action["iteration"]}
        if saved := body.get(READ_OBSERVATION):
            yield {"type": "darwin.read_observation_ready", **read_observation_metadata(saved)}
        elif READ_OBSERVATION in body and (saved := previous.get(READ_OBSERVATION)):
            yield {"type": "darwin.read_observation_committed", **read_observation_metadata(saved)}
        if (hook := body.get("pending_tool_hook")) and hook != previous.get("pending_tool_hook"):
            if hook["phase"] in ("pre_tool", "post_tool"):
                yield {"type": "darwin.hook_started", "tool": _tool_name(hook["tool"]), "phase": hook["phase"]}
        elif "pending_tool_hook" in body and hook is None and (prior_hook := previous.get("pending_tool_hook")):
            if prior_hook["phase"] in ("pre_tool", "post_tool"):
                yield {"type": "darwin.hook_settled", "tool": _tool_name(prior_hook["tool"]), "phase": prior_hook["phase"]}
        if body.get("pending_verifier") is True and previous.get("pending_verifier") is not True:
            job = pending_verifier_job(self.recording)
            self.verifier = {"type": "darwin.verifier", "state": "started", **_verifier_job_fields(job)}
            yield self.verifier
        settled_now = body.get("pending_verifier") is False and previous.get("pending_verifier") is True
        if (not self.recording.extra.get("pending_verifier") and (report := self.recording.extra.get("check_report"))
                and (settled_now or report != previous.get("check_report"))):
            verdict = report.get("checkpoint", report) if report.get("status") == "missing" else report
            if verdict.get("status") in _CHECK_STATES:
                edit = bool(self.recording.opening.get("verify_after_edits"))
                job = previous.get(verifier_job_key(verdict.get("iteration"), edit=edit))
                event = {"type": "darwin.verifier", "state": verdict["status"],
                         **_verifier_job_fields(job),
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


def format_darwin_receipt(record):
    lines = []
    for event in record["events"]:
        if event["type"] == DARWIN_SHELL_EXIT:
            lines.extend(format_darwin_shell_exit(event["shell_exit"]))
            continue
        if event["type"] in ("model.pool_cooldown", "darwin.model_rate_limited"):
            deadline = event.get("until_ms")
            until = f" · until {format_cooldown_deadline(deadline)}" if deadline is not None else ""
            lines.append(f"#{record['sequence']} {event['target']} · call {event['model_call']} · HTTP 429{until}")
            continue
        if event["type"] == PARENT_POOL_RETRY:
            calls = ", ".join(map(str, event["attempts"]))
            lines.append(f"#{record['sequence']} Pool retry authorized · calls {calls} · reviewed #{event['reviewed_at']}")
            continue
        parts = [f"#{record['sequence']} {event['type'].removeprefix('darwin.').replace('_', ' ')}"]
        if "model_call" in event:
            parts.append(f"call {event['model_call']}")
        if "resend_of" in event:
            parts.append(f"resends call {event['resend_of']}")
        parts.extend(str(event[key]) for key in ("phase", "tool", "state", "outcome") if key in event)
        if event["type"] == "darwin.question" and (question_id := event.get("question_id")):
            parts.append(question_id)
            if "at" in event:
                parts.append(f"question revision #{event['at']}")
        if event["type"] in ("darwin.read_observation_ready", "darwin.read_observation_committed"):
            parts.extend((f"iteration {event['iteration']}", f"{event['bytes']} bytes"))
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


def format_cooldown_deadline(milliseconds):
    return datetime.fromtimestamp(milliseconds / 1000, timezone.utc).isoformat(timespec="milliseconds")


def format_darwin_watch_state(record):
    if (pause := record.get("pause")) and pause["state"] == "queued":
        yield f"Pause requested at journal #{pause['at']}."
    if phase := record.get("parent_phase"):
        charge = phase["charge_state"] or "unreserved"
        reply = " · reply saved" if phase["reply_saved"] else ""
        yield f"Call {phase['number']} · {phase['phase']} · {phase['instance']}:{phase['model']} · charge {charge}{reply}"
    if offer := record.get("pool_phase_retry_attempts"):
        yield f"Pool retry needs approval · calls {', '.join(map(str, offer))}"
    if retry := record.get("pool_retry_authorization"):
        yield f"Pool retry pending · authorized at #{retry['sequence']}"
    for cooldown in record.get("pool_cooldowns", ()):
        yield f"{cooldown['target']} · HTTP 429 · until {format_cooldown_deadline(cooldown['until_ms'])}"
    if deadline := record.get("pool_retry_at_ms"):
        yield f"Earliest member cooldown expires at {format_cooldown_deadline(deadline)}"
