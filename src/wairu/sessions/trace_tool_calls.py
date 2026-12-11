"""Project observed approval and invocation intervals in a private trace."""

from __future__ import annotations

from dataclasses import dataclass, field

from wairu.sessions.tool_outcomes import format_tool_proposal_issue, valid_tool_proposal_issue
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
    "effect.detached": "Detached job started",
    "effect.unconfirmed": "Effect outcome unconfirmed",
}
RECENT_TOOL_CALLS = 128


def validate_hook_observation(hook, kind):
    phases = {"pre_tool": {"effect.started", "call.blocked"},
              "post_tool": {"effect.succeeded", "effect.failed", "effect.detached", "effect.unconfirmed"}}
    if (not isinstance(hook, dict) or set(hook) != {"phase", "state", "allowed", "elapsed_ns", "exit_code"}
            or not isinstance(hook["phase"], str) or kind not in phases.get(hook["phase"], ())
            or not isinstance(hook["state"], str) or hook["state"] not in {"passed", "nonzero", "timeout", "unavailable"}
            or type(hook["allowed"]) is not bool or hook["allowed"] != (kind != "call.blocked")
            or type(hook["elapsed_ns"]) is not int or not 0 <= hook["elapsed_ns"] < 2**63
            or (hook["exit_code"] is not None and (type(hook["exit_code"]) is not int
                                                   or not -2**31 <= hook["exit_code"] < 2**32))):
        raise ValueError("Invalid tool hook observation")
    return hook


def validate_argument_issue(issue, kind):
    if (kind != "call.blocked" or not valid_tool_proposal_issue(issue)
            or issue["code"] != "argument_schema" or issue["call"] != 1
            or ("tool" in issue and issue["tool"] not in PUBLIC_TOOLS)):
        raise ValueError("Invalid tool argument issue")
    return issue


def observed_call(row):
    call = row.get("call")
    return call if row["kind"] in TOOL_CALL_LABELS and type(call) is int and 0 < call < 2**63 else None


@dataclass(frozen=True)
class TraceBoundary:
    sequence: int
    elapsed_ns: int
    gaps: int
    attempt: int | None

    @classmethod
    def read(cls, row, gaps):
        elapsed = row.get("elapsed_ns")
        if type(elapsed) is int and 0 <= elapsed < 2**63:
            return cls(row["seq"], elapsed, gaps, row.get("attempt"))


def observed_interval(start: TraceBoundary | None, end: TraceBoundary | None) -> tuple[int, int] | None:
    if (start is None or end is None or start.sequence >= end.sequence or start.elapsed_ns > end.elapsed_ns
            or start.gaps != end.gaps or start.attempt != end.attempt):
        return None
    return start.elapsed_ns, end.elapsed_ns


@dataclass
class ToolTraceCall:
    call: int
    tool: str = "other"
    last_observation: str = ""
    boundaries: dict[str, TraceBoundary | None] = field(default_factory=dict)
    hooks: dict[str, dict] = field(default_factory=dict)
    argument_issue: dict | None = None

    def observe(self, row, gaps):
        self.last_observation = kind = row["kind"]
        if isinstance(tool := row.get("tool"), str) and tool in PUBLIC_TOOLS:
            self.tool = tool
        self.boundaries[kind] = TraceBoundary.read(row, gaps) if kind not in self.boundaries else None
        if hook := row.get("hook"):
            self.hooks[hook["phase"]] = hook
        if issue := row.get("argument_issue"):
            self.argument_issue = issue

    def _interval(self, opening, endings):
        start = self.boundaries.get(opening)
        finish = [self.boundaries[kind] for kind in endings if kind in self.boundaries]
        return observed_interval(start, finish[0]) if len(finish) == 1 else None

    def intervals(self):
        return {
            "approval_wait_ns": self._interval("approval.requested", ("approval.granted", "approval.denied")),
            "invocation_ns": self._interval(
                "effect.started", ("effect.succeeded", "effect.failed", "effect.detached", "effect.unconfirmed"),
            ),
        }

    def timings(self):
        return {key: interval[1] - interval[0] if interval is not None else None
                for key, interval in self.intervals().items()}

    def snapshot(self):
        return {
            "call": self.call, "tool": self.tool, "last_observation": self.last_observation,
            **self.timings(),
            **({"hooks": list(self.hooks.values())} if self.hooks else {}),
            **({"argument_issue": self.argument_issue} if self.argument_issue is not None else {}),
        }


def tool_call_timings(call: dict) -> list[str]:
    lines = [
        f"{label} · {value / 1_000_000:,.1f} ms"
        for key, label in (("approval_wait_ns", "Approval wait"), ("invocation_ns", "Invocation window"))
        if (value := call[key]) is not None
    ]
    states = {"passed": "passed", "nonzero": "non-zero exit", "timeout": "timed out", "unavailable": "unavailable"}
    for hook in call.get("hooks", ()):
        phase = "Pre-tool guard" if hook["phase"] == "pre_tool" else "Post-tool hook"
        decision = (" · tool allowed" if hook["allowed"] else " · tool denied") if hook["phase"] == "pre_tool" else ""
        code = f" · exit {hook['exit_code']}" if hook["exit_code"] is not None else ""
        lines.append(f"{phase} {states[hook['state']]}{decision}{code} · {hook['elapsed_ns'] / 1_000_000:,.1f} ms")
    if issue := call.get("argument_issue"):
        lines.append(format_tool_proposal_issue(issue, include_position=False))
    return lines


def describe_tool_call(call: dict) -> str:
    return f"Tool call {call['call']} · {call['tool']} · {TOOL_CALL_LABELS[call['last_observation']]}"
