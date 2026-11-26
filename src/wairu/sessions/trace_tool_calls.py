"""Project observed approval and invocation intervals in a private trace."""

from __future__ import annotations

from dataclasses import dataclass, field

from wairu.sessions.trace_context import PUBLIC_TOOLS

TOOL_CALL_LABELS = {
    "call.proposed": "Proposal observed",
    "call.unknown": "Tool lookup failed",
    "call.denied": "Rejected by tool policy",
    "call.blocked": "Tool blocked before invocation",
    "approval.requested": "Approval prompted",
    "approval.granted": "Approval granted",
    "approval.denied": "Approval denied",
    "effect.started": "Invocation start observed",
    "effect.succeeded": "Effect succeeded",
    "effect.failed": "Effect failed",
}
RECENT_TOOL_CALLS = 128


def observed_call(row):
    call = row.get("call")
    return call if row["kind"] in TOOL_CALL_LABELS and type(call) is int and 0 < call < 2**63 else None


@dataclass
class _Boundary:
    sequence: int
    elapsed_ns: int
    gaps: int
    attempt: int | None


@dataclass
class ToolTraceCall:
    call: int
    tool: str = "other"
    last_observation: str = ""
    boundaries: dict[str, _Boundary | None] = field(default_factory=dict)

    def observe(self, row, gaps):
        self.last_observation = kind = row["kind"]
        if isinstance(tool := row.get("tool"), str) and tool in PUBLIC_TOOLS:
            self.tool = tool
        elapsed = row.get("elapsed_ns")
        valid = type(elapsed) is int and 0 <= elapsed < 2**63 and kind not in self.boundaries
        self.boundaries[kind] = _Boundary(row["seq"], elapsed, gaps, row.get("attempt")) if valid else None

    def _interval(self, opening, endings):
        start = self.boundaries.get(opening)
        finish = [self.boundaries[kind] for kind in endings if kind in self.boundaries]
        if start is None or len(finish) != 1 or finish[0] is None:
            return None
        end = finish[0]
        if (start.sequence >= end.sequence or start.elapsed_ns > end.elapsed_ns
                or start.gaps != end.gaps or start.attempt != end.attempt):
            return None
        return end.elapsed_ns - start.elapsed_ns

    def timings(self):
        return {
            "approval_wait_ns": self._interval("approval.requested", ("approval.granted", "approval.denied")),
            "invocation_ns": self._interval("effect.started", ("effect.succeeded", "effect.failed")),
        }

    def snapshot(self):
        return {
            "call": self.call, "tool": self.tool, "last_observation": self.last_observation,
            **self.timings(),
        }


def tool_call_timings(call: dict) -> list[str]:
    return [
        f"{label} · {value / 1_000_000:,.1f} ms"
        for key, label in (("approval_wait_ns", "Approval wait"), ("invocation_ns", "Invocation window"))
        if (value := call[key]) is not None
    ]


def describe_tool_call(call: dict) -> str:
    return f"Tool call {call['call']} · {call['tool']} · {TOOL_CALL_LABELS[call['last_observation']]}"
