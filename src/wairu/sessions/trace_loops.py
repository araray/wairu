"""Inspect tool repetition from one validated coding or worker turn snapshot."""

import json
from collections import OrderedDict, deque
from pathlib import Path
from uuid import UUID

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.tool_outcomes import (
    TOOL_FAILURE_CYCLE_STALLED, TOOL_MIXED_STALLED, TOOL_READ_CYCLE_STALLED, TOOL_READ_STALLED,
    shell_detached, shell_exit_details, tool_outcome_ok,
)
from wairu.sessions.tool_stall import ToolStallFrames, tool_stall_steps
from wairu.sessions.trace_context import PUBLIC_TOOLS

_CALL_WINDOW = 20
_MIN_ROUNDS = 3
_MAX_PATTERNS = 16
_RECOVERY_ROWS = 8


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
    capture = None
    if path is not None:
        from wairu.sessions.trace import inspect_trace
        from wairu.sessions.trace_follow import open_capture

        with open_capture(Path(path).expanduser()) as (stream, info):
            capture = inspect_trace(stream, extent=info.st_size)
        if "turn_id" not in capture:
            raise ValueError("Choose a recorded coding or worker capture, or use --turn TURN_ID")
        turn_id = capture["turn_id"]
    elif turn_id is None:
        from wairu.sessions.trace_timeline import conversation_timeline_turn

        turn_id = conversation_timeline_turn(journal, workspace, conversation)
    try:
        turn_id = UUID(turn_id).hex
    except ValueError:
        raise ValueError("Give a recorded coding turn ID with --turn") from None
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            turn, worker = _load_loop_turn(db, journal, workspace, turn_id, capture)
            stop = _saved_stall(turn, db)
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded turn in this workspace") from None
    coverage, patterns, truncated = _scan_repeats(turn)
    return {
        "schema": "wairu.trace.loops.v1", "turn_id": turn.id, "journal_tail": turn.tail,
        "state": "archived" if turn.archived else "cancelled" if turn.cancelled else "closed" if turn.closed else "open",
        "coverage": coverage, "patterns_truncated": truncated, "repeats": patterns,
        "stop": stop,
        **({"worker": worker} if worker is not None else {}),
    }


def _load_loop_turn(db, journal, workspace, turn_id, capture):
    row = db.execute(
        "SELECT category, parent, tail FROM streams WHERE workspace=? AND id=? "
        "AND category IN ('coding', 'swarm-turn')", (workspace, turn_id),
    ).fetchone()
    if row is None:
        raise ValueError("No recorded turn in this workspace")
    capture_worker = capture.get("worker") if capture is not None else None
    if row["category"] == "coding":
        if capture_worker is not None:
            raise ValueError("Worker capture differs from the recorded turn")
        turn = CodingReceipts(journal, workspace, turn_id, parent=row["parent"])
        turn.load_in(db)
        return turn, None
    if capture is not None and capture_worker is None:
        raise ValueError("Worker capture is missing its swarm scope")

    from wairu.sessions.swarm_timeline import _request_admission, resolve_worker_tool_turn_in

    admission = db.execute(
        "SELECT json_extract(body,'$.worker.batch') AS batch FROM events "
        "WHERE stream=? AND seq=1 AND kind='turn.opened'", (turn_id,),
    ).fetchone()
    if admission is None or not isinstance(batch := admission["batch"], str):
        raise ValueError("Recorded worker turn has no swarm admission")
    turn, starts = resolve_worker_tool_turn_in(journal, db, workspace, batch, turn_id)
    worker = turn.worker
    identity = {"batch": batch, "member": worker.member, "origin": worker.origin, "iteration": turn.iteration}
    if capture_worker is not None and (
        any(capture_worker.get(key) != value for key, value in identity.items())
        or starts.get((worker.member, capture_worker["generation"]), {}).get("origin") != worker.origin
        or capture_worker["after"] > row["tail"]
    ):
        raise ValueError("Worker capture differs from the recorded turn or generation")
    for event in db.execute("SELECT body FROM events WHERE stream=? AND kind='attempt.started'", (turn_id,)):
        _request_admission(starts, worker, json.loads(event["body"]))
    turn.load_in(db)
    return turn, identity


def _earlier_progress(turn, before_step):
    rows = []
    for step, proposal in turn.steps.items():
        if step >= before_step:
            continue
        for call in proposal["calls"]:
            key = turn.call_key(step, call["id"])
            saved = turn.results.get(key)
            if saved is None or saved["executed"] is not True:
                continue
            name, result = call["name"], saved["result"]
            if tool_outcome_ok(name, result):
                rows.append({"step": step, "at": turn.result_sequences[key],
                             "name": name if name in PUBLIC_TOOLS else "other", **shell_exit_details(name, result)})
    rows.sort(key=lambda row: row["at"])
    return {"count": len(rows), "results": rows[-_RECOVERY_ROWS:]}


def _stall_resolution(db, turn, stop):
    from wairu.sessions.required_check import check_follows_tool_stall, required_check_report
    from wairu.sessions.tool_inventory_receipts import _selected_outcome

    check_step = turn.check_reminder_step
    verification = (
        {"step": check_step, "result": required_check_report(turn, pending=turn.closed is None)}
        if check_follows_tool_stall(turn, check_step) else None
    )
    starts = list(db.execute(
        "SELECT seq, json_extract(body,'$.step') AS step FROM events "
        "WHERE stream=? AND seq>? AND kind='attempt.started' ORDER BY seq DESC LIMIT ?",
        (turn.id, stop["sequence"], _RECOVERY_ROWS + 1),
    ))
    attempts = [
        {"at": row["seq"], "step": row["step"], **_selected_outcome(db, turn.id, row["seq"], row["step"])[0],
         **({"phase": "verification"} if verification and row["step"] == check_step else {})}
        for row in reversed(starts[:_RECOVERY_ROWS])
    ]
    closing = db.execute(
        "SELECT seq, kind FROM events WHERE stream=? AND seq>? AND kind IN ('turn.closed','turn.cancelled','turn.archived') "
        "ORDER BY seq DESC LIMIT 1", (turn.id, stop["sequence"]),
    ).fetchone()
    at = closing["seq"] if closing is not None else None
    if closing is None:
        state = "paused" if turn.paused else "open"
        if turn.paused:
            at = turn.paused["sequence"]
    elif closing["kind"] != "turn.closed":
        state = closing["kind"].removeprefix("turn.")
    elif turn.closed.get("local_tool_stop_at") == stop["sequence"]:
        state = "closed_locally"
    else:
        state = "closed_after_model_attempt" if attempts else "closed"
    return {"state": state, "at": at, "model_attempts": attempts,
            **({"verification": verification} if verification else {}),
            "older_attempts": len(starts) > _RECOVERY_ROWS}


def _saved_stall(turn, db):
    if not (stop := turn.tool_stall):
        return None
    projection = ToolStallFrames()
    rounds = tool_stall_steps(stop)
    for step in rounds:
        proposal = turn.steps[step]
        saved_at = turn.step_sequences[step]
        attempt_at = proposal.get("attempt_sequence")
        if attempt_at is None:
            started = db.execute(
                "SELECT seq FROM events WHERE stream=? AND seq<? AND kind='attempt.started' "
                "AND json_extract(body,'$.step')=? ORDER BY seq DESC LIMIT 1", (turn.id, saved_at, step),
            ).fetchone()
            attempt_at = started["seq"] if started else None
        projection.proposal(step, saved_at, attempt_at, len(proposal["calls"]))
        keys = (turn.call_key(step, call["id"]) for call in proposal["calls"])
        for key in sorted(keys, key=turn.result_sequences.__getitem__):
            receipt = turn.results[key]
            projection.result(step, turn.result_sequences[key], receipt["result"], receipt["executed"])
    return {"sequence": stop["sequence"], **projection.stop(stop, stop["sequence"]),
            "earlier_progress": _earlier_progress(turn, rounds.start),
            "resolution": _stall_resolution(db, turn, stop)}


def format_trace_loops(report):
    coverage = report["coverage"]
    lines = [f"Tool repetition · Turn {report['turn_id']} · {report['state']} at #{report['journal_tail']}",
             f"{coverage['comparable']} comparable · {coverage['settled']} settled · {coverage['proposed']} proposed"]
    if worker := report.get("worker"):
        lines.insert(1, f"Swarm {worker['batch']} · worker {worker['member']} · iteration {worker['iteration'] + 1}")
    if stop := report["stop"]:
        outcome = "identical failed rounds"
        if stop.get("reason") == TOOL_READ_CYCLE_STALLED:
            outcome = f"a repeated {stop['cycle_length']}-round cycle of unchanged reads"
        elif stop.get("reason") == TOOL_FAILURE_CYCLE_STALLED:
            outcome = f"a repeated {stop['cycle_length']}-round cycle with failures"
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
            attempt = f" · attempt #{round_['attempt_at']}" if "attempt_at" in round_ else ""
            lines.append(f"  Step {round_['step']}{attempt} · proposal #{round_['proposal_at']} · " + ", ".join(results))
        lines.extend(_format_resolution(stop))
        target = next((row["at"] for group in reversed(stop["rounds"]) for row in group["results"] if not row["ok"]), None)
        if target is None:
            target = next((row["at"] for group in reversed(stop["rounds"]) for row in group["results"]), None)
        if target is not None:
            command = f"swarm receipt {worker['batch']}" if worker else "turn receipt"
            lines.append(f"Open a saved result · wairu {command} {report['turn_id']} {target} --output")
    for repeat in report["repeats"]:
        calls = repeat["calls"]
        positions = ", ".join(f"{call['step']}.{call['invocation']} (#{call['result_sequence']})" for call in calls)
        lines.append(f"{repeat['tool']} · {len(calls)} equal {repeat['outcome']} outcomes · {positions}")
    if report["patterns_truncated"]:
        lines.append(f"Showing the {_MAX_PATTERNS} most recent patterns")
    if not report["repeats"] and not stop:
        lines.append("No repetition detected in the comparable results")
    return "\n".join(lines)


def _format_resolution(stop):
    from wairu.sessions.required_check import required_check_summary

    progress, resolution = stop["earlier_progress"], stop["resolution"]
    lines = [f"Successful tool results before these rounds · {progress['count']}"]
    if len(progress["results"]) < progress["count"]:
        lines.append(f"  Showing the latest {len(progress['results'])}")
    for row in progress["results"]:
        exit_status = f" · exit {row['exit_code']}" if "exit_code" in row else ""
        lines.append(f"  Step {row['step']} · {row['name']} #{row['at']}{exit_status}")
    label = {
        "closed_locally": "Closed locally", "closed_after_model_attempt": "Closed after model attempt",
        "closed": "Closed", "cancelled": "Cancelled", "archived": "Archived",
        "paused": "Paused", "open": "Stop recorded · turn open",
    }[resolution["state"]]
    lines.append(label + (f" · receipt #{resolution['at']}" if resolution["at"] is not None else ""))
    if check := resolution.get("verification"):
        lines.append(f"  Reserved verification · step {check['step']} · {required_check_summary(check['result'])}")
    if resolution["older_attempts"]:
        lines.append("  Earlier synthesis attempts omitted")
    for attempt in resolution["model_attempts"]:
        receipt = f" #{attempt['outcome_sequence']}" if attempt["outcome_sequence"] is not None else ""
        phase = "Verification" if attempt.get("phase") == "verification" else "After stop"
        lines.append(f"  {phase} · model attempt #{attempt['at']} · {attempt['outcome']}{receipt}")
    return lines
