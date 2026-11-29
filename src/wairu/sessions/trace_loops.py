"""Inspect tool repetition from one validated snapshot of a recorded coding turn."""

from collections import OrderedDict, deque
from pathlib import Path
from uuid import UUID

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.tool_outcomes import (
    TOOL_MIXED_STALLED, TOOL_READ_CYCLE_STALLED, TOOL_READ_STALLED, shell_detached, tool_outcome_ok,
)
from wairu.sessions.tool_stall import ToolStallFrames, tool_stall_steps
from wairu.sessions.trace_context import PUBLIC_TOOLS

_CALL_WINDOW = 20
_MIN_ROUNDS = 3
_MAX_PATTERNS = 16


def _repeat_basis(call, result):
    name = call["name"]
    if (result.get("mcp_output") or result.get("output_artifacts")
            or result.get("error_code") == "outcome_unknown" or shell_detached(name, result)):
        return None
    payload = result.get("result")
    if name == "run_command" and isinstance(payload, dict):
        payload = {key: value for key, value in payload.items() if key not in {"duration_ms", "job_id"}}
    return contract_digest({
        "name": name, "arguments": call["arguments"], "success": result.get("success"),
        "result": payload, "error": result.get("error"), "error_code": result.get("error_code"),
    })


def _scan_repeats(turn):
    recent = deque(maxlen=_CALL_WINDOW)
    patterns = OrderedDict()
    coverage = dict(proposed=0, settled=0, comparable=0)
    truncated = False
    segment = 0
    for step, proposal in sorted(turn.steps.items()):
        if turn.has_step_input(step):
            recent.clear()
            segment += 1
        for invocation, call in enumerate(proposal["calls"], 1):
            coverage["proposed"] += 1
            key = turn.call_key(step, call["id"])
            receipt = turn.results.get(key)
            if receipt is None:
                recent.clear()
                segment += 1
                continue
            coverage["settled"] += 1
            result = receipt["result"]
            basis = _repeat_basis(call, result) if not receipt.get("pending") else None
            anchor = {"step": step, "invocation": invocation,
                      "proposal_sequence": turn.step_sequences[step], "result_sequence": turn.result_sequences[key]}
            recent.append((basis, anchor))
            if basis is None:
                continue
            coverage["comparable"] += 1
            repeated = [row for previous, row in recent if previous == basis]
            if len({row["step"] for row in repeated}) < _MIN_ROUNDS:
                continue
            pattern = segment, basis
            patterns[pattern] = {
                "tool": call["name"] if call["name"] in PUBLIC_TOOLS else "other",
                "outcome": "succeeded" if tool_outcome_ok(call["name"], result) else "failed",
                "calls": repeated,
            }
            patterns.move_to_end(pattern)
            if len(patterns) > _MAX_PATTERNS:
                patterns.popitem(last=False)
                truncated = True
    return coverage, list(reversed(patterns.values())), truncated


def inspect_trace_loops(*, turn_id=None, path=None, conversation=None) -> dict:
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    if path is not None:
        from wairu.sessions.trace import inspect_trace
        from wairu.sessions.trace_follow import open_capture

        with open_capture(Path(path).expanduser()) as (stream, info):
            capture = inspect_trace(stream, extent=info.st_size)
        if "turn_id" not in capture or "worker" in capture:
            raise ValueError("Choose a private coding-turn capture or use --turn TURN_ID")
        turn_id = capture["turn_id"]
    elif turn_id is None:
        from wairu.sessions.trace_timeline import conversation_timeline_turn

        turn_id = conversation_timeline_turn(journal, workspace, conversation)
    try:
        turn = CodingReceipts(journal, workspace, UUID(turn_id).hex)
    except ValueError:
        raise ValueError("Give a recorded coding turn ID with --turn") from None
    try:
        turn.load()
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded coding turn in this workspace") from None
    coverage, patterns, truncated = _scan_repeats(turn)
    return {
        "schema": "wairu.trace.loops.v1", "turn_id": turn.id, "journal_tail": turn.tail,
        "state": "archived" if turn.archived else "cancelled" if turn.cancelled else "closed" if turn.closed else "open",
        "coverage": coverage, "patterns_truncated": truncated, "repeats": patterns,
        "stop": _saved_stall(turn),
    }


def _saved_stall(turn):
    if not (stop := turn.tool_stall):
        return None
    projection = ToolStallFrames()
    for step in tool_stall_steps(stop):
        proposal = turn.steps[step]
        projection.proposal(step, turn.step_sequences[step], proposal.get("attempt_sequence"), len(proposal["calls"]))
        keys = (turn.call_key(step, call["id"]) for call in proposal["calls"])
        for key in sorted(keys, key=turn.result_sequences.__getitem__):
            receipt = turn.results[key]
            projection.result(step, turn.result_sequences[key], receipt["result"], receipt["executed"])
    return {"sequence": stop["sequence"], **projection.stop(stop, stop["sequence"])}


def format_trace_loops(report):
    coverage = report["coverage"]
    lines = [f"Tool repetition · Turn {report['turn_id']} · {report['state']} at #{report['journal_tail']}",
             f"{coverage['comparable']} comparable · {coverage['settled']} settled · {coverage['proposed']} proposed"]
    if stop := report["stop"]:
        outcome = "identical failed rounds"
        if stop.get("reason") == TOOL_READ_CYCLE_STALLED:
            outcome = f"a repeated {stop['cycle_length']}-round cycle of unchanged reads"
        elif stop.get("reason") == TOOL_READ_STALLED:
            outcome = "unchanged local reads"
        elif stop.get("reason") == TOOL_MIXED_STALLED:
            outcome = "repeated failures with unchanged local reads"
        lines.append(f"Wairu stopped after {outcome} · step {stop['step']} · receipt #{stop['sequence']}")
        for round_ in stop["rounds"]:
            results = []
            for result in round_["results"]:
                status = result.get("error_code") or ("ok" if result["ok"] else "failed" if result["executed"] else "skipped")
                if "exit_code" in result:
                    status = f"exit {result['exit_code']}"
                results.append(f"{result['name']} #{result['at']} ({status})")
            if omitted := round_["result_count"] - len(results):
                results.append(f"{omitted} more results")
            lines.append(f"  Step {round_['step']} · proposal #{round_['proposal_at']} · " + ", ".join(results))
    for repeat in report["repeats"]:
        calls = repeat["calls"]
        positions = ", ".join(f"{call['step']}.{call['invocation']} (#{call['result_sequence']})" for call in calls)
        lines.append(f"{repeat['tool']} · {len(calls)} equal {repeat['outcome']} outcomes · {positions}")
    if report["patterns_truncated"]:
        lines.append(f"Showing the {_MAX_PATTERNS} most recent patterns")
    if not report["repeats"] and not stop:
        lines.append("No repetition detected in the comparable results")
    return "\n".join(lines)
