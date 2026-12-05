"""Project the recorded rounds that caused a tool-loop stop."""

from collections import deque

from wairu.sessions.tool_outcomes import (
    TOOL_CYCLE_STALL_REASONS,
    TOOL_READ_STALLED,
    TOOL_STALLED,
    shell_exit_details,
    source_range_summary,
    tool_error_summary,
    tool_outcome_ok,
)
from wairu.sessions.trace_context import PUBLIC_TOOLS

_MAX_ROUNDS = 6
_RESULT_LIMIT = 8


def tool_stall_steps(stop):
    end = stop["step"] + 1
    reason = stop.get("reason", TOOL_STALLED)
    if reason in TOOL_CYCLE_STALL_REASONS:
        count = 2 * stop["cycle_length"]
    else:
        count = 3 if reason == TOOL_READ_STALLED else 2
    return range(end - count, end)


class ToolStallFrames:
    """Keep bounded result metadata while projecting live or replayed receipts."""

    def __init__(self):
        self.rounds = deque(maxlen=_MAX_ROUNDS)
        self.closed_by = None
        self.verification_step = None

    def proposal(self, step, at, attempt_at, call_count):
        if call_count:
            self.rounds.append({"step": step, "proposal_at": at, "call_count": call_count,
                                "result_count": 0, "results": [],
                                **({"attempt_at": attempt_at} if attempt_at is not None else {})})

    def result(self, step, at, result, executed):
        if not self.rounds or self.rounds[-1]["step"] != step:
            return
        round_ = self.rounds[-1]
        if round_["result_count"] >= round_["call_count"]:
            return
        round_["result_count"] += 1
        if len(round_["results"]) < _RESULT_LIMIT:
            name = result["tool_name"]
            round_["results"].append({
                "at": at, "name": name if name in PUBLIC_TOOLS else "other", "executed": executed,
                "ok": tool_outcome_ok(name, result), **tool_error_summary(result), **shell_exit_details(name, result),
                **source_range_summary(name, result),
            })

    def stop(self, body, at):
        self.closed_by = body["step"], at
        expected = tool_stall_steps(body)
        return {
            "step": body["step"], "reason": body.get("reason", TOOL_STALLED),
            **({"cycle_length": body["cycle_length"]} if "cycle_length" in body else {}),
            "rounds": [round_ for round_ in self.rounds if round_["step"] in expected],
        }

    def synthesis(self, step):
        if self.closed_by and step == (self.verification_step or self.closed_by[0]) + 1:
            return {"tool_stall_at": self.closed_by[1]}
        return {}

    def verification(self, step, stop_at):
        if self.closed_by == (step - 1, stop_at):
            self.verification_step = step
