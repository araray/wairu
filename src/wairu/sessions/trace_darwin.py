"""Project Darwin's streamed iteration boundaries without retaining prompt text."""

from collections import deque
from math import isfinite

DARWIN_UPDATE = "darwin.update"
DARWIN_STOP = "darwin.stopped"
UPDATE_FIELDS = ("after_sequence", "duration_ns", "iteration", "limit", "progress_percent", "status", "phase", "terminal", "reason")
OPTIONAL_UPDATE_FIELDS = ("breaker_reason",)
STOP_FIELDS = ("reason",)
BREAKER_LABELS = {
    "max_iterations": "Iteration limit reached",
    "repeated_error": "Repeated errors",
    "time_limit": "Time limit reached",
    "cost_limit": "Cost limit reached",
    "progress_stall": "Progress stalled",
    "manual_stop": "Stopped manually",
}
HOST_STOP_MESSAGES = {
    "awaiting_question": "Darwin is waiting for a recorded answer.",
    "question_changed": "The saved Darwin question could not be reopened.",
    "operator_pause": "Darwin paused at the operator's request.",
    "provider_resend_changed": "The rebuilt Darwin request differs from the reviewed attempt.",
    "provider_resend_source_changed": "Darwin stopped the resend because its saved source is no longer current.",
    "provider_resend_failed": "The authorized Darwin resend failed. Inspect the recorded attempt.",
    "provider_reply_unconfirmed": "Darwin's model request has no confirmed reply. Inspect turn recovery before resending.",
    "approval_changed": "The saved Darwin approval could not be reopened.",
    "budget_denied": "The workspace budget could not admit the Darwin model phase.",
    "context_input_limit": "Darwin stopped at its configured native input limit.",
    "history_retry_changed": "Darwin could not reproduce the saved shorter decision.",
    "history_retry_refused": "Darwin's shorter decision failed the native input checks.",
    "history_retry_failed": "Darwin's shorter decision did not settle. Inspect the recorded attempt.",
    "deadline": "Darwin reached its cycle deadline.",
    "guarded_parent_changed": "The guarded Darwin phase differs from the recorded route or input.",
    "guarded_reply_unconfirmed": "The guarded Darwin phase has no confirmed reply. Inspect turn recovery and the spending receipt.",
    "pool_cooling_down": "The recorded Darwin pool is cooling down. Resume after a member becomes eligible.",
    "pool_phase_retry_required": "Every Darwin pool member returned HTTP 429. Use turn recovery to review and authorize another walk.",
    "image_unavailable": "Darwin could not deliver the required image. Select a direct model with known vision support.",
    "model_attempt_limit": "Darwin reached its model attempt limit.",
    "native_stream_unconfirmed": "The Darwin stream did not finish with a verified decision.",
    "limits_unavailable": "Darwin could not enforce the configured headless limits.",
    "operator_interrupt": "Darwin was interrupted by the operator.",
    "provider_schedule_denied": "Darwin could not acquire capacity on the recorded provider route.",
    "provider_policy_blocked": "Routing policy blocked the guarded Darwin phase.",
    "verification_unavailable": "Darwin could not start with the required local verifier.",
}

_STATUSES = frozenset({"in_progress", "complete", "stopped", "max_iterations", "circuit_breaker_tripped", "error", "other"})
_PHASES = frozenset({"perceive", "plan", "think", "validate", "act", "observe", "reflect", "update", "finalize", "complete", "error", "other"})
_REASONS = frozenset({"finish_tool", "final_answer_text", "forced_finalize", "synthesis_fallback",
                      "progress_stall_finalized", "plan_complete",
                      "update_stopped", "human_approval_required", "circuit_breaker", "max_iterations", "error", "other"})
_LIMIT = 128
_MAX_NUMBER = 2**53 - 1


def _enum(value, options):
    return value if isinstance(value, str) and value in options else "other"


def circuit_breaker_reason(update):
    """Read the specific engine cause without retaining arbitrary messages."""
    reason = update.get("stop_reason")
    if (update.get("is_final") is True and update.get("termination_reason") == "circuit_breaker"
            and isinstance(reason, str) and reason in BREAKER_LABELS):
        return reason
    return None


def update_fields(update, after_sequence, duration_ns):
    progress = update["progress"]
    reason = update.get("termination_reason")
    return {
        "after_sequence": after_sequence,
        "duration_ns": min(duration_ns, _MAX_NUMBER),
        "iteration": max(0, min(update["darwin_iteration"], _MAX_NUMBER)),
        "limit": max(0, min(update["max_iterations"], _MAX_NUMBER)),
        "progress_percent": round(min(1, max(0, progress)) * 100) if isfinite(progress) else None,
        "status": _enum(update["status"], _STATUSES),
        "phase": _enum(update["phase"], _PHASES),
        "terminal": update["is_final"],
        "reason": _enum(reason, _REASONS) if reason else None,
        **({"breaker_reason": cause} if (cause := circuit_breaker_reason(update)) is not None else {}),
    }


def _integer(value, minimum=0, maximum=_MAX_NUMBER):
    return type(value) is int and minimum <= value <= maximum


class DarwinTimeline:
    def __init__(self):
        self.updates = deque(maxlen=_LIMIT)
        self.activity = deque(maxlen=_LIMIT)
        self.previous = 1
        self.previous_terminal = False
        self.host_stop = None
        self.updates_seen = 0
        self.orphaned = 0
        self.evicted_at = 0

    def accept(self, row, sequence):
        kind = row["kind"]
        if kind == DARWIN_UPDATE:
            self._accept_update(row, sequence)
        elif kind == DARWIN_STOP:
            self._accept_stop(row, sequence)
        elif kind in ("attempt.started", "call.proposed"):
            if self.host_stop is not None:
                raise ValueError("New Darwin activity after host stop")
            key = "attempt" if kind == "attempt.started" else "call"
            if not _integer(number := row.get(key), 1):
                raise ValueError("Invalid observed Darwin activity number")
            if len(self.activity) == _LIMIT:
                self.evicted_at = self.activity[0][0]
                self.orphaned += 1
            self.activity.append((sequence, key, number))

    def _accept_update(self, row, sequence):
        observed = row.keys() - {"schema", "run", "seq", "sequence", "kind", "elapsed_ns"}
        if not set(UPDATE_FIELDS) <= observed <= {*UPDATE_FIELDS, *OPTIONAL_UPDATE_FIELDS}:
            raise ValueError("Invalid Darwin iteration observation fields")
        fields = {name: row[name] for name in (*UPDATE_FIELDS, *OPTIONAL_UPDATE_FIELDS) if name in observed}
        if "breaker_reason" in fields:
            cause = fields["breaker_reason"]
            if (fields["reason"] != "circuit_breaker" or fields["terminal"] is not True
                    or not isinstance(cause, str) or cause not in BREAKER_LABELS):
                raise ValueError("Invalid Darwin circuit breaker observation")
        if (self.previous_terminal or self.host_stop is not None
                or not _integer(fields["after_sequence"], self.previous, sequence - 1)
                or any(not _integer(fields[key]) for key in ("duration_ns", "iteration", "limit"))
                or (fields["progress_percent"] is not None and not _integer(fields["progress_percent"], 0, 100))
                or type(fields["terminal"]) is not bool
                or _enum(fields["status"], _STATUSES) != fields["status"]
                or _enum(fields["phase"], _PHASES) != fields["phase"]
                or (fields["reason"] is not None and _enum(fields["reason"], _REASONS) != fields["reason"])):
            raise ValueError("Invalid Darwin iteration observation")
        self.updates.append({**fields, "sequence": sequence, **self._take_activity(fields["after_sequence"])})
        self.updates_seen += 1
        self.previous = sequence
        self.previous_terminal = fields["terminal"]

    def _accept_stop(self, row, sequence):
        reason = row.get("reason")
        if (row.keys() - {"schema", "run", "seq", "sequence", "kind", "elapsed_ns"} != set(STOP_FIELDS)
                or not isinstance(reason, str) or reason not in HOST_STOP_MESSAGES
                or self.host_stop is not None):
            raise ValueError("Invalid Darwin host stop observation")
        self.host_stop = {"reason": reason, "sequence": sequence, "after_sequence": self.previous,
                          **self._take_activity(self.previous)}

    def _take_activity(self, after):
        attempts, calls = [], []
        for at, key, number in self.activity:
            if at <= after:
                self.orphaned += 1
            else:
                (attempts if key == "attempt" else calls).append(number)
        self.activity.clear()
        clipped = self.evicted_at > after
        self.evicted_at = 0
        return {"attempts": attempts, "calls": calls, "activity_clipped": clipped}

    def snapshot(self):
        return {"updates": list(self.updates), "omitted_updates": self.updates_seen - len(self.updates),
                "unassigned_activity": self.orphaned + len(self.activity),
                **({"host_stop": self.host_stop} if self.host_stop is not None else {})}


def format_darwin_timeline(timeline, *, limit=12):
    updates = timeline["updates"]
    total = len(updates) + timeline["omitted_updates"]
    lines = [f"Darwin iterations · {total} observed updates"]

    def append_activity(row):
        for key, label in (("attempts", "Model calls"), ("calls", "Tool calls")):
            if row[key]:
                ids = ", ".join(f"#{number}" for number in row[key][:12])
                more = f" and {len(row[key]) - 12} more" if len(row[key]) > 12 else ""
                lines.append(f"    {label} {ids}{more}")
        if row["activity_clipped"]:
            lines.append("    Additional activity falls outside the retained window")

    if total > limit:
        lines.append(f"Showing the latest {min(limit, len(updates))} updates")
    for row in updates[-limit:]:
        progress = f" · {row['progress_percent']}% progress" if row["progress_percent"] is not None else ""
        limit_text = f"/{row['limit']}" if row["limit"] else ""
        reason = f" · stop {row['reason'].replace('_', ' ')}" if row["reason"] else ""
        if cause := row.get("breaker_reason"):
            reason += f" · {BREAKER_LABELS[cause].lower()}"
        lines.append(f"  Iteration {row['iteration']}{limit_text} · {row['phase']} · {row['status'].replace('_', ' ')}"
                     f"{progress} · {row['duration_ns'] / 1_000_000:.1f} ms{reason}")
        append_activity(row)
    if stop := timeline.get("host_stop"):
        lines.append(f"  Host stop · {stop['reason'].replace('_', ' ')}")
        append_activity(stop)
    if timeline["unassigned_activity"]:
        lines.append(f"  {timeline['unassigned_activity']} activity starts without a retained timeline link")
    return "\n".join(lines)
