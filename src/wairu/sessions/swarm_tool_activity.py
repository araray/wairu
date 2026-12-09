"""Summarize worker tool outcomes from the selected Swarm journal snapshot."""

from collections import Counter, defaultdict

from wairu.sessions.swarm_index import INDEX_READER
from wairu.sessions.swarm_timeline import swarm_generation_events_in
from wairu.sessions.tool_outcomes import recorded_tool_result_state
from wairu.sessions.trace_context import PUBLIC_TOOLS

_TOOLS = frozenset(PUBLIC_TOOLS) | {INDEX_READER, "other"}
_STATES = ("succeeded", "failed", "denied", "skipped", "detached", "outcome unconfirmed")


def swarm_tool_results_in(db, batch, starts, turns, *, member=None, generation=None) -> dict:
    """Count durable result receipts once, where the worker recorded each outcome."""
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
    if turns:
        events = swarm_generation_events_in(db, batch, turns, worker_kinds=("approval.decided", "tool.result"))
        for worker, iteration, admitted, kind, body, _ in events:
            if worker is None:
                continue
            scope = (worker.member, worker.origin, iteration, body.get("step"))
            if kind == "approval.decided":
                if body["approved"] is False:
                    denied.add((*scope, body["call_id"]))
                continue
            if generation is not None and generation != admitted:
                continue
            result, executed = body.get("result"), body.get("executed")
            if not isinstance(result, dict) or type(executed) is not bool:
                raise ValueError("Invalid recorded worker tool result")
            tool, call = result.get("tool_name"), result.get("call_id")
            if not isinstance(tool, str) or not isinstance(call, str):
                raise ValueError("Worker tool result has no recorded tool or call identity")
            outcome = recorded_tool_result_state(tool, result, executed=executed, denied=(*scope, call) in denied)
            totals[outcome] += 1
            tools[tool if tool in _TOOLS else "other"][outcome] += 1
    return {
        "coverage": coverage, "outcomes": dict(totals),
        "by_tool": [{"tool": name, "outcomes": dict(counts)} for name, counts in sorted(tools.items())],
    }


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
