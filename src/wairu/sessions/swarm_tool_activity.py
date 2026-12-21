"""Summarize worker proposal rejections and tool outcomes from committed receipts."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from wairu.sessions.file_publication import PUBLICATION_LABELS
from wairu.sessions.swarm_index import INDEX_READER
from wairu.sessions.swarm_timeline import swarm_generation_events_in
from wairu.sessions.tool_outcomes import (
    HOST_TOOL_REJECTION,
    recorded_tool_result_state,
    valid_tool_proposal_issue,
)
from wairu.sessions.trace_context import PUBLIC_TOOLS

_TOOLS = frozenset(PUBLIC_TOOLS) | {INDEX_READER, "other"}
_STATES = ("succeeded", "reused", "failed", "stale", "denied", "skipped", "detached", "outcome unconfirmed",
           *PUBLICATION_LABELS.values())
_PROPOSAL_TOOLS = _TOOLS | {"unspecified"}
_LITE_REJECTIONS = frozenset({"malformed", "rejected", HOST_TOOL_REJECTION})
_DARWIN_REJECTIONS = {
    "invalid_model_reply": "malformed",
    "invalid_tool_arguments": HOST_TOOL_REJECTION,
    "unadmitted_tool_call": "unadvertised_tool",
    "unsupported_tool_batch": "unsupported_tool_batch",
    "tool_attempt_limit": "tool_attempt_limit",
    "redundant_read": "redundant_read",
    "required_edit_pending": "required_edit_pending",
}
_REJECTION_LABELS = {
    "malformed": "malformed proposal",
    "rejected": "rejected proposal",
    HOST_TOOL_REJECTION: "host validation",
    "argument_schema": "invalid arguments",
    "unadvertised_tool": "tool outside catalog",
    "exclusive_tool": "exclusive tool conflict",
    "output_limit": "output limit",
    "unsupported_tool_batch": "unsupported tool batch",
    "tool_attempt_limit": "tool attempt limit",
    "redundant_read": "redundant read",
    "required_edit_pending": "required edit pending",
}


@dataclass(frozen=True)
class WorkerProposalRejection:
    reason: str
    code: str | None
    tool: str | None
    repair_mode: str | None


def worker_proposal_rejection(body: dict) -> WorkerProposalRejection | None:
    """Classify a settled proposal without exposing its payload or diagnostic text."""
    if isinstance(phase := body.get("darwin_reply"), dict):
        rejection = phase.get("proposal_rejection")
        status = rejection.get("status") if isinstance(rejection, dict) else None
        reason = _DARWIN_REJECTIONS.get(status) if isinstance(status, str) else None
        issue, repair = body.get("darwin_proposal_issue"), "darwin"
    elif body.get("tool_round_rejected") is True and isinstance(rejection := body.get("tool_rejection"), dict):
        reason = rejection.get("reason")
        if not isinstance(reason, str) or reason not in _LITE_REJECTIONS:
            return None
        issue = rejection.get("issue") if reason != "malformed" else None
        repair = "lite" if rejection.get("repair") is True else None
    else:
        return None
    if reason is None:
        return None
    code, tool = None, None
    if valid_tool_proposal_issue(issue):
        code = issue["code"]
        if name := issue.get("tool"):
            tool = name if name in _TOOLS else "other"
    return WorkerProposalRejection(reason, code, tool, repair)


def proposal_rejection_label(reason: str) -> str:
    return _REJECTION_LABELS[reason]


def worker_tool_result_state(body: dict, *, denied: bool) -> str:
    """Classify verified tool feedback consistently in watch and usage."""
    result = body["result"]
    if "darwin_reused_read" in body:
        return "reused" if result["success"] else "stale"
    return recorded_tool_result_state(result["tool_name"], result, executed=body["executed"], denied=denied)


def swarm_tool_activity_in(db, batch, starts, turns, *, member=None, generation=None) -> dict:
    """Count each proposal or result in the generation that settled it."""
    origins = {(ordinal, origin) for ordinal, origin, *_ in turns}
    selected = [start for (ordinal, version), start in starts.items()
                if (member is None or ordinal == member) and (generation is None or generation == version)]
    coverage = {
        "started_assignments": len(selected),
        "assignments_with_journals": sum(
            (start["member"], start.get("origin")) in origins for start in selected
        ),
    }
    totals = Counter()
    tools = defaultdict(Counter)
    denied = set()
    rejections = Counter()
    rejected_tools = defaultdict(Counter)
    pending_repairs = {}
    inline_repairs = 0
    if turns:
        events = swarm_generation_events_in(db, batch, turns, worker_kinds=(
            "approval.decided", "tool.result", "attempt.started", "attempt.settled", "attempt.reconciled",
        ))
        for worker, iteration, admitted, kind, body, _ in events:
            if worker is None:
                continue
            scope = (worker.member, worker.origin, iteration, body.get("step"))
            if kind == "approval.decided":
                if body["approved"] is False:
                    denied.add((*scope, body["call_id"]))
                continue
            if kind == "attempt.started":
                repair = pending_repairs.pop(scope, None)
                if repair == "lite" or (repair == "darwin" and body.get("darwin_repair_of") == scope[-1]):
                    inline_repairs += 1
                continue
            if generation is not None and generation != admitted:
                continue
            if kind in ("attempt.settled", "attempt.reconciled"):
                if proposal := worker_proposal_rejection(body):
                    reason, tool = proposal.code or proposal.reason, proposal.tool or "unspecified"
                    rejections[reason] += 1
                    rejected_tools[tool][reason] += 1
                    if proposal.repair_mode and type(scope[-1]) is int:
                        pending_repairs[(*scope[:-1], scope[-1] + 1)] = proposal.repair_mode
                continue
            if body.get("pending") is not None:
                continue
            result, executed = body.get("result"), body.get("executed")
            if not isinstance(result, dict) or type(executed) is not bool:
                raise ValueError("Invalid recorded worker tool result")
            tool, call = result.get("tool_name"), result.get("call_id")
            if not isinstance(tool, str) or not isinstance(call, str):
                raise ValueError("Worker tool result has no recorded tool or call identity")
            outcome = worker_tool_result_state(body, denied=(*scope, call) in denied)
            totals[outcome] += 1
            tools[tool if tool in _TOOLS else "other"][outcome] += 1
    report = {
        "tool_results": {
            "coverage": coverage, "outcomes": dict(totals),
            "by_tool": [{"tool": name, "outcomes": dict(counts)} for name, counts in sorted(tools.items())],
        },
    }
    if rejections:
        report["tool_proposal_rejections"] = {
            "count": sum(rejections.values()), "inline_repair_admissions": inline_repairs,
            "by_reason": dict(rejections),
            "by_tool": [{"tool": name, "reasons": dict(counts)} for name, counts in sorted(rejected_tools.items())],
        }
    return report


def combine_swarm_tool_activity(batches) -> dict:
    """Combine receipt counts from disjoint batches without exposing call inputs."""
    coverage, outcomes, reasons = Counter(), Counter(), Counter()
    tools, rejected_tools = defaultdict(Counter), defaultdict(Counter)
    repairs = 0
    for batch in batches:
        results = batch["tool_results"]
        coverage.update(results["coverage"])
        outcomes.update(results["outcomes"])
        for row in results["by_tool"]:
            tools[row["tool"]].update(row["outcomes"])
        if rejected := batch.get("tool_proposal_rejections"):
            reasons.update(rejected["by_reason"])
            repairs += rejected["inline_repair_admissions"]
            for row in rejected["by_tool"]:
                rejected_tools[row["tool"]].update(row["reasons"])
    report = {"tool_results": {
        "coverage": dict(coverage), "outcomes": dict(outcomes),
        "by_tool": [{"tool": tool, "outcomes": dict(counts)} for tool, counts in sorted(tools.items())],
    }}
    if reasons:
        report["tool_proposal_rejections"] = {
            "count": reasons.total(), "inline_repair_admissions": repairs, "by_reason": dict(reasons),
            "by_tool": [{"tool": tool, "reasons": dict(counts)} for tool, counts in sorted(rejected_tools.items())],
        }
    return report


def valid_swarm_proposal_rejections(report) -> bool:
    def valid_counts(counts):
        return isinstance(counts, dict) and bool(counts) and all(
            reason in _REJECTION_LABELS and type(count) is int and count > 0 for reason, count in counts.items()
        )

    if not isinstance(report, dict) or report.keys() != {"count", "inline_repair_admissions", "by_reason", "by_tool"}:
        return False
    count, repairs, totals, tools = (report[key] for key in ("count", "inline_repair_admissions", "by_reason", "by_tool"))
    if (type(count) is not int or count < 1 or type(repairs) is not int or not 0 <= repairs <= count
            or not valid_counts(totals) or count != sum(totals.values())
            or not isinstance(tools, list) or len(tools) > len(_PROPOSAL_TOOLS)):
        return False
    observed, names = Counter(), set()
    for row in tools:
        if (not isinstance(row, dict) or row.keys() != {"tool", "reasons"} or not isinstance(row["tool"], str)
                or row["tool"] not in _PROPOSAL_TOOLS or row["tool"] in names or not valid_counts(row["reasons"])):
            return False
        names.add(row["tool"])
        observed.update(row["reasons"])
    return dict(observed) == totals


def swarm_proposal_rejection_lines(report: dict, row_limit=None) -> list[str]:
    lines = [f"Worker tool proposals rejected · {report['count']:,}"]
    if repairs := report["inline_repair_admissions"]:
        lines[0] += f" · inline repair admissions {repairs:,}"
    for row in report["by_tool"][:row_limit]:
        label = "Unspecified tool" if row["tool"] == "unspecified" else row["tool"]
        reasons = " · ".join(f"{count:,} {_REJECTION_LABELS[reason]}" for reason, count in sorted(row["reasons"].items()))
        lines.append(f"  {label} · {reasons}")
    return lines


def valid_swarm_tool_results(report) -> bool:
    def valid_counts(counts):
        return isinstance(counts, dict) and all(
            name in _STATES and type(count) is int and count > 0 for name, count in counts.items()
        )

    if not isinstance(report, dict) or report.keys() != {"coverage", "outcomes", "by_tool"}:
        return False
    coverage, totals, tools = (report[key] for key in ("coverage", "outcomes", "by_tool"))
    if (not isinstance(coverage, dict) or coverage.keys() != {"started_assignments", "assignments_with_journals"}
            or any(type(value) is not int or value < 0 for value in coverage.values())
            or coverage["assignments_with_journals"] > coverage["started_assignments"]
            or not valid_counts(totals) or not isinstance(tools, list) or len(tools) > len(_TOOLS)):
        return False
    observed, names = Counter(), set()
    for row in tools:
        if (not isinstance(row, dict) or row.keys() != {"tool", "outcomes"}
                or not isinstance(row["tool"], str) or row["tool"] not in _TOOLS or row["tool"] in names
                or not row["outcomes"] or not valid_counts(row["outcomes"])):
            return False
        names.add(row["tool"])
        observed.update(row["outcomes"])
    return dict(observed) == totals and (coverage["assignments_with_journals"] > 0 or not totals)


def swarm_tool_result_lines(report: dict, row_limit=None) -> list[str]:
    def counts_text(counts):
        return " · ".join(f"{counts[state]:,} {state}" for state in _STATES if state in counts)

    coverage = report["coverage"]
    started, journaled = coverage["started_assignments"], coverage["assignments_with_journals"]
    if not started:
        return []
    if not journaled:
        return [f"Worker tool results unavailable · no worker journals for {started:,} started assignments"]
    totals = counts_text(report["outcomes"]) or "no results recorded"
    return [
        f"Worker tool results · {totals}",
        f"Worker journals · {journaled:,}/{started:,} started assignments",
        *(f"  {row['tool']} · {counts_text(row['outcomes'])}" for row in report["by_tool"][:row_limit]),
    ]
