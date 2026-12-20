"""Join a recorded chess trial's journal and private trace metadata."""

import json
import os
import re
import stat
from collections import Counter, defaultdict
from uuid import UUID, uuid4

from wairu.cli.headless_jsonl import QUESTION_REQUEST_EVENTS, QUESTION_RESOLUTION_EVENTS
from wairu.sessions.headless_compaction import (
    HEADLESS_COMPACTION_EVENT,
    HEADLESS_COMPACTION_SKIPPED,
    INTERACTIVE_COMPACTION_EVENT,
    INTERACTIVE_COMPACTION_SKIPPED,
)
from wairu.sessions.hooks import valid_hook_outcome
from wairu.sessions.trace_accounting import ACCOUNTING_PENDING
from wairu.sessions.trace_context import compare_contexts, context_progression
from wairu.sessions.trace_links import model_start_link
from wairu.sessions.trace_tools import inspect_tool_surfaces

_CONTEXT_OUTCOMES = {
    "model.preflight_refused", "model.context_rejected", "model.context_limit",
    "model.context_retry_stopped",
}
_CONTEXT_MARKS = _CONTEXT_OUTCOMES | {"model.context_retry_prepared", "model.retry_scheduled"}
_CHECK_MARKS = {"check.checkpoint", "check.reminder", "check.finish", "check.repair_needed"}
_CHECK_SUFFIX = re.compile(r"[ \t]*(?:[012]?>&[012][ \t]*)*[|;&\n]")
_TOOL_MARKS = {
    "tool.proposed", "tool.approval_requested", "tool.approval", "tool.started", "tool.settled",
    "tool.hook.started", "tool.hook.settled",
    *QUESTION_REQUEST_EVENTS, *QUESTION_RESOLUTION_EVENTS,
}
_SHELL_SAMPLE = (
    "state", "output_basis", "elapsed_ms", "stdout_bytes", "stderr_bytes", "attachment", "job_id", "resource_usage",
)
_MODEL_SAMPLE = (
    "state", "elapsed_ms", "observed_routes", "instance", "model", "provider_phase", "provider_outcome",
    "http_state", "http_outcome", "exchange", "status_code", "first_visible_ms", "http_transfer", "prepared_context",
    "dispatch_timing", "context_packing", "context_change", "stream_activity", "native_input",
)
_HTTP_RESPONSE = ("state", "status_code", "byte_count", "fragments", "headers_elapsed_ns", "elapsed_ns")
_TRIAL_CAPTURE_LIMIT = 32
_GRADE_REPORTS = {
    "engine": "wairu.chess.perft.v1", "api": "wairu.chess.api.v1",
    "browser": "wairu.chess.browser.v2", "cli": "wairu.chess.cli.v1",
}
_GRADE_REPORT_LIMIT = 64 * 1024


def _trial_turn(run, workspace, turn_id=None):
    from wairu.sessions.journal import SessionJournal

    journal = SessionJournal(trial_journal_directory(run))
    if turn_id is not None:
        return journal, turn_id
    turns = journal.streams(str(workspace), "coding", limit=2)
    if not turns:
        raise ValueError("The trial has no recorded coding turn")
    if len(turns) > 1:
        raise ValueError("Choose the turn when the trial has more than one recorded coding turn")
    return journal, turns[0]["id"]


def trial_journal_directory(run):
    """Locate the journal within the trial's private runtime directories."""
    from wairu.sessions.journal import SessionJournal

    data = run / "data" / "wairu" / "journal"
    if SessionJournal(data).path.is_file():
        return data
    return run / "home" / ".local" / "share" / "wairu" / "journal"


def watch_trial(run, capture, workspace, emit):
    from wairu.cli.turn_watch import watch_turn

    journal, turn_id = _trial_turn(run, workspace)
    watch_turn(journal, str(workspace), turn_id, emit, captures=[capture / "native" / "trace.jsonl"],
               recorded_captures=True)


def steer_trial(run, workspace, at, text, command_id=None):
    from wairu.sessions.turn_steering import queue_steering

    journal, turn_id = _trial_turn(run, workspace)
    return queue_steering(journal, str(workspace), turn_id,
                          UUID(command_id).hex if command_id else uuid4().hex, at, text, headless=True)


def cancel_trial(run, workspace, at, command_id=None):
    import asyncio

    from wairu.sessions.turn_cancellation import cancel_headless_turn

    journal, turn_id = _trial_turn(run, workspace)
    return asyncio.run(cancel_headless_turn(journal, str(workspace), turn_id,
                                            UUID(command_id).hex if command_id else uuid4().hex, at))


def pause_trial(run, workspace, at, command_id=None):
    import asyncio

    from wairu.sessions.turn_pausing import pause_headless_turn

    journal, turn_id = _trial_turn(run, workspace)
    return asyncio.run(pause_headless_turn(journal, str(workspace), turn_id,
                                           UUID(command_id).hex if command_id else uuid4().hex, at))


def trial_approval(run, workspace, request_id=None):
    from wairu.sessions.coding_receipts import read_headless_approval

    journal, turn_id = _trial_turn(run, workspace)
    return read_headless_approval(journal, str(workspace), turn_id, request_id)


def decide_trial_approval(run, workspace, request_id, decision, at):
    from wairu.sessions.coding_receipts import decide_headless_approval

    if decision not in ("allow", "deny"):
        raise ValueError("Choose allow or deny")
    journal, turn_id = _trial_turn(run, workspace)
    return decide_headless_approval(journal, str(workspace), turn_id, request_id, at, decision == "allow")


def trial_question(run, workspace, question_id=None):
    from wairu.sessions.user_questions import read_headless_question

    journal, turn_id = _trial_turn(run, workspace)
    return read_headless_question(journal, str(workspace), turn_id, question_id)


def answer_trial_question(run, workspace, question_id, at, answer, command_id=None):
    from wairu.sessions.user_questions import answer_headless_question

    journal, turn_id = _trial_turn(run, workspace)
    return answer_headless_question(
        journal, str(workspace), turn_id, question_id, at, UUID(command_id).hex if command_id else uuid4().hex, answer,
    )


def observe_shell_process_sample(call, sample):
    activity = call.setdefault("process_activity", {"samples": 0, "peak_sampled_rss_sum_kib": 0})
    activity["samples"] += 1
    activity["last_sample"] = sample
    activity["peak_sampled_rss_sum_kib"] = max(activity["peak_sampled_rss_sum_kib"], sample["rss_sum_kib"])
    if sample["scan_limited"]:
        activity["limited_samples"] = activity.get("limited_samples", 0) + 1


def read_activity_capture(run, capture, workspace, *, binding=None, turn_id=None, trace_path=None):
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_bodies import _check_private_file, summarize_http_retention
    from wairu.sessions.trace_follow import open_capture
    from wairu.sessions.trace_timing import TraceTiming

    starts = []
    timing = TraceTiming()

    def observe(row):
        timing.observe(row)
        if row["kind"] == "attempt.started" and "journal_seq" in row:
            starts.append(row)

    path = trace_path if trace_path is not None else capture / "native" / "trace.jsonl"
    if path.parent.is_symlink():
        raise ValueError("Choose the original native trace directory")
    with open_capture(path, nofollow=True, binding=binding) as (stream, info):
        if turn_id is not None:
            _check_private_file(info)
        report = inspect_trace(stream, extent=info.st_size, include_context=True, on_record=observe)
        if turn_id is not None and (report.get("turn_id") != turn_id or "worker" in report):
            raise ValueError("Capture belongs to another turn")
        retention = None
        if report.get("http_bodies"):
            retention = summarize_http_retention(
                report, info, workspace=workspace, state=trial_journal_directory(run), summarize_requests=True,
            )
    timing.augment(report)
    if "timing" in report and (samples := timing.first_stream_text_samples()):
        report["first_stream_text_samples"] = samples
    return report, starts, retention


def _model_start_marks(trace, starts):
    marks = [mark for row in starts if (mark := model_start_link(row, turn_bound="turn_id" in trace)) is not None]
    attempts = Counter(mark["attempt"] for mark in marks)
    sequences = Counter(mark["journal_seq"] for mark in marks)
    return {mark["attempt"]: mark for mark in marks
            if attempts[mark["attempt"]] == sequences[mark["journal_seq"]] == 1}


def _provider_activity(trace, marks, retention):
    routes = []
    request_bodies = {(row["attempt"], row["exchange"]): row for row in (retention or {}).get("directions", ())
                      if row["direction"] == "request"}
    progression = context_progression(trace)
    trace_status = {key: trace[key] for key in (
        "run", "closed", "missing_events", "http_bodies", "draft_context_tracked",
    ) if key in trace}
    trace_status.update({key: progression[key] for key in ("missing_provider_observations", "unavailable_provider_calls")})
    provider_attempts = {item["provider_attempt"]: item for item in trace.get("provider_attempts", ())}
    tool_views = {}
    if trace.get("context_comparison"):
        tool_views = {item["number"]: item for item in inspect_tool_surfaces(trace)["attempts"]}
    for route in progression["attempts"]:
        observed = provider_attempts[route["provider_attempt"]]
        route["streaming"] = observed["streaming"]
        route["duration_ns"] = observed["duration_ns"]
        if view := tool_views.get(route["number"]):
            route["normalized_tool_catalog"] = {key: view[key] for key in (
                "catalog", "previous_attempt", "comparison", "changes",
            )}
        if http := observed.get("http"):
            route["http"]["responses"] = [
                {"exchange": exchange["exchange"], **{
                    key: exchange["response"][key] for key in _HTTP_RESPONSE if key in exchange["response"]
                }} for exchange in http["exchanges"]
            ]
        if policy := trace.get("http_bodies"):
            candidates = []
            for exchange in route.get("http", {}).get("requests", ()):
                if exchange.get("state") != "buffered":
                    continue
                key = route["number"], exchange["exchange"]
                candidate = {"attempt": key[0], "exchange": key[1], "expires_at": policy["expires_at"]}
                if retention is not None:
                    status = retention["state"]
                    if evidence := request_bodies.get(key):
                        candidate["retention_state"] = evidence["state"]
                        candidate.update({key: evidence[key] for key in ("transport_matches", "wire_summary", "gap")
                                          if key in evidence})
                    else:
                        candidate["retention_state"] = "uninspected" if status == "inspected" else status
                candidates.append(candidate)
            route["request_text_candidates"] = candidates
        routes.append((route, marks.get(route["attempt"])))
    return trace_status, routes


def report_activity(frames, trace=None, starts=(), *, retention=None):
    requests, tool_calls, context_events = {}, [], []
    check_marks = {}
    tool_stalls = {}
    current_calls = {}
    for frame in frames:
        kind = frame["type"].removeprefix("swarm.")
        turn = frame.get("worker_turn_id", frame.get("turn_id"))
        if kind.startswith("context.") or kind in _CONTEXT_MARKS:
            context_events.append(frame)
        if kind in _CHECK_MARKS:
            check_marks.setdefault((turn, frame["at"]), frame)
        if kind == "model.started":
            requests[turn, frame["at"]] = {"start": frame, "provider_attempts": [], "tool_calls": []}
            if stall := tool_stalls.get((turn, frame.get("tool_stall_at"))):
                previous = stall.get("verification_step", stall["stop"]["step"])
                if frame["step"] == previous + 1:
                    stall["synthesis_attempts"].append(frame["at"])
        elif kind == "tools.stalled":
            tool_stalls[turn, frame["at"]] = {"stop": frame, "synthesis_attempts": []}
        elif kind == "check.reminder":
            if stall := tool_stalls.get((turn, frame.get("tool_stall_at"))):
                stall.update(verification_step=frame["step"], verification_sequence=frame["at"])
        elif kind == "tools.stall_closed":
            if stall := tool_stalls.get((turn, frame["tool_stall_at"])):
                stall["closed_locally_at"] = frame["at"]
        elif kind == "tools.rejected":
            if request := requests.get((turn, frame.get("attempt_at"))):
                settlement = request.get("settlement", {})
                if (settlement.get("at"), settlement.get("step")) == (frame["at"], frame["step"]):
                    request["tool_rejection"] = frame
        elif kind in _CONTEXT_OUTCOMES:
            if request := requests.get((turn, frame.get("attempt_at"))):
                step = request["start"]["step"]
                if frame.get("step", step) == step:
                    request.setdefault("context_outcomes", []).append(frame)
        elif kind in ("model.settled", "model.progress") or "first_visible_s" in frame:
            if request := requests.get((turn, frame.get("attempt_at"))):
                if kind == "model.settled":
                    request["settlement"] = frame
                elif kind == "model.progress":
                    request["wait_samples"] = request.get("wait_samples", 0) + 1
                    request["latest_wait_sample"] = {key: frame[key] for key in _MODEL_SAMPLE if key in frame}
                else:
                    request["time_to_first_text_s"] = frame["first_visible_s"]
        if kind in _TOOL_MARKS or kind == "tool.shell_progress":
            key = (turn, frame.get("step"), frame["call_id"])
            call = current_calls.get(key) if kind != "tool.proposed" else None
            if call is None:
                call = {"turn_id": turn, "step": key[1], "call_id": key[2], "events": []}
                current_calls[key] = call
                tool_calls.append(call)
            if kind == "tool.shell_progress":
                call["shell_samples"] = call.get("shell_samples", 0) + 1
                call["latest_shell_sample"] = {key: frame[key] for key in _SHELL_SAMPLE if key in frame}
                if sample := frame.get("process_sample"):
                    observe_shell_process_sample(call, sample)
            else:
                call["events"].append(frame)
            if kind == "tool.proposed" and (request := requests.get((turn, frame.get("attempt_at")))):
                request["tool_calls"].append(len(tool_calls))

    unlinked = []
    trace_status = None
    if trace is not None:
        trace_status, routes = _provider_activity(trace, _model_start_marks(trace, starts), retention)
        for route, mark in routes:
            request = requests.get((trace.get("turn_id"), mark["journal_seq"])) if mark else None
            if request and not request["start"].get("replayed") and request["start"]["step"] == mark["step"]:
                request["provider_attempts"].append(route)
            else:
                unlinked.append(route)

    tool_outcomes = defaultdict(int)
    for number, call in enumerate(tool_calls, 1):
        call["number"] = number
        result = next((event for event in reversed(call["events"]) if event["type"].endswith("tool.settled")), None)
        call["outcome"] = ("pending" if result is None else "succeeded" if result["ok"] else
                           "failed" if result["executed"] else "skipped")
        if hooks := _tool_hook_activity(call["events"]):
            call["hooks"] = hooks
        usage = (result or {}).get("resource_usage") or call.get("latest_shell_sample", {}).get("resource_usage")
        if usage:
            call["resource_usage"] = usage
        if any(not event.get("replayed") for event in call["events"]):
            tool_outcomes[call["outcome"]] += 1
    return {
        "schema": "wairu.chess.activity.v1",
        "trace": trace_status,
        **({"body_retention": retention} if retention is not None else {}),
        "model_requests": list(requests.values()),
        "unlinked_provider_attempts": unlinked,
        "context_events": context_events,
        "tool_stalls": list(tool_stalls.values()),
        "verification_steps": _verification_steps(check_marks, requests, tool_calls),
        "tool_calls": tool_calls,
        "live_tool_outcomes": dict(tool_outcomes),
    }


def _verification_steps(marks, requests, tool_calls):
    if not marks:
        return []
    report = []
    by_step = defaultdict(list)
    for (turn, sequence), request in requests.items():
        by_step[turn, request["start"]["step"]].append((sequence, request))
    for (turn, sequence), mark in marks.items():
        step = mark["step"]
        attempts = [(at, request) for at, request in by_step[turn, step] if at > sequence]
        row = {"kind": mark["type"], "step": step, "sequence": sequence,
               "request_sequences": [at for at, _ in attempts], "calls": []}
        if turn is not None:
            row["turn_id"] = turn
        if mark["type"] in {"check.finish", "check.repair_needed"}:
            row.update({key: mark[key] for key in ("result_sequence", "unconfirmed_edit_count") if key in mark})
        elif mark.get("tool_stall_at") is not None:
            row["tool_stall_at"] = mark["tool_stall_at"]
        elif mark["type"] == "check.checkpoint":
            row.update({key: mark[key] for key in (
                "after_rounds", "ready_result_sequence", "ready_files_observed", "ready_edits_observed",
                "independent", "before_completion", "after_required_edits",
            ) if key in mark})
        for _, request in attempts:
            for index in request["tool_calls"]:
                call = tool_calls[index - 1]
                proposal = next(event for event in call["events"] if event["type"].endswith("tool.proposed"))
                if proposal.get("name") != "run_command":
                    continue
                row["calls"].append(_verification_outcome(call, proposal))
        report.append(row)
    return report


def _verification_outcome(call, proposal):
    outcome = {"proposal_sequence": proposal["at"], "outcome": call["outcome"]}
    for event in call["events"]:
        kind = event["type"].removeprefix("swarm.")
        if kind == "tool.approval_requested":
            outcome["approval_request_sequence"] = event["at"]
        elif kind == "tool.approval":
            outcome.update(approval_sequence=event["at"], approved=event["approved"])
            if "approval_source" in event:
                outcome["approval_source"] = event["approval_source"]
            if "approval_wait_us" in event:
                outcome["approval_wait_us"] = event["approval_wait_us"]
        elif kind == "tool.started":
            outcome["effect_sequence"] = event["at"]
        elif kind == "tool.settled":
            outcome["result_sequence"] = event["at"]
            outcome.update({key: event[key] for key in ("exit_code", "timed_out", "executed") if key in event})
    return outcome


def _verification_invocation(required, call):
    if call["name"] != "run_command" or not isinstance(command := call["arguments"].get("command"), str):
        return None
    if command == required:
        return "exact_command"
    command, prefix = command.lstrip(), required.strip()
    if prefix and command.startswith(prefix):
        suffix = command[len(prefix):]
        if suffix.startswith((" ", "\t", "|", ";", "&", "\n")) and _CHECK_SUFFIX.match(suffix):
            return "shell_suffix"
    return None


def _verification_invocations(tool_calls):
    for call in tool_calls:
        proposal = next((event for event in call["events"] if "verification_invocation" in event), None)
        if proposal:
            yield {"step": call["step"], "kind": proposal["verification_invocation"],
                   **_verification_outcome(call, proposal)}


def _tool_hook_activity(events):
    boundaries, hooks = {}, {}
    for event in events:
        kind, sequence = event["type"], event.get("at")
        if type(sequence) is not int or sequence <= 0:
            continue
        if kind in ("tool.started", "tool.settled"):
            boundaries.setdefault(sequence, event)
        elif kind == "tool.hook.started":
            phase, source = event.get("phase"), event.get("source_at")
            if phase not in ("pre_tool", "post_tool") or type(source) is not int or not 0 < source < sequence:
                continue
            call = boundaries.get(source, {})
            matched = (call.get("type") == "tool.started" if phase == "pre_tool"
                       else call.get("type") == "tool.settled" and call.get("executed") is True)
            if matched:
                hooks.setdefault(sequence, {"phase": phase, "state": "unconfirmed",
                                            "source_sequence": source, "started_sequence": sequence})
        elif kind == "tool.hook.settled":
            started = event.get("started_at")
            if type(started) is not int or not 0 < started < sequence:
                continue
            hook = hooks.get(started, {})
            outcome = {key: event[key] for key in ("state", "allowed", "elapsed_ns", "exit_code") if key in event}
            if (hook.get("state") == "unconfirmed" and hook["phase"] == event.get("phase")
                    and valid_hook_outcome(hook["phase"], outcome)):
                hook.update(outcome, settled_sequence=sequence)
    return list(hooks.values())


def _recorded_trial_activity(db, journal, workspace, turn_id, through):
    from wairu.cli.turn_watch import _WatchFrames

    projector = _WatchFrames()

    def frames():
        required = None
        for row in journal.replay_in(db, workspace, "coding", turn_id, through=through):
            if row["kind"] == "turn.opened":
                required = row["body"].get("required_check")
            invocations = {}
            if required and row["kind"] in ("attempt.settled", "attempt.reconciled"):
                invocations = {call["id"]: _verification_invocation(required, call) for call in row["body"]["calls"]}
            for frame in projector.consume(row):
                if frame["type"] == "tool.proposed" and (relation := invocations.get(frame["call_id"])):
                    frame["verification_invocation"] = relation
                yield {**frame, "turn_id": turn_id, "at": row["seq"], "recorded_at": row["at"]}

    report = report_activity(frames())
    return {**{key: report[key] for key in (
        "model_requests", "context_events", "tool_calls", "tool_stalls", "verification_steps",
    )},
            "verification_invocations": list(_verification_invocations(report["tool_calls"])),
            "tool_outcomes": report["live_tool_outcomes"]}


def _link_capture_accounting(requests, capture, trace):
    handoffs = trace.get("counts", {}).get(ACCOUNTING_PENDING, 0)
    lookups = trace.get("accounting", ())
    if not handoffs and not lookups:
        return
    counts = {"handoffs": handoffs, "linked": 0, "unlinked": 0}
    for row in lookups:
        request = requests.get(row["journal_seq"])
        if request is None or request["start"]["step"] != row["step"]:
            counts["unlinked"] += row["lookups"]
            continue
        counts["linked"] += row["lookups"]
        request.setdefault("accounting_lookups", []).append({"capture": capture["capture"], **row})
    capture["accounting_lookups"] = counts


def _compare_trial_context(requests, traces):
    previous = None
    for request in requests:
        if not request["provider_attempts"] and request["receipt"]["state"] != "not sent":
            previous = None
        for route in request["provider_attempts"]:
            if "required_input_tokens" in route:
                continue
            if "input" not in route or not route["adapter_entry_observed"]:
                previous = None
                continue
            if previous is not None and previous["capture"] != route["capture"]:
                earlier, current = (traces[item["capture"]] for item in (previous, route))
                route["cross_capture_context"] = {
                    "from_capture": previous["capture"],
                    **compare_contexts(earlier, str(previous["number"]), str(route["number"]), against=current),
                }
            previous = route


def _read_grade_result(path, schema):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return {"state": "unavailable"}
            content = stream.read(_GRADE_REPORT_LIMIT + 1)
        if len(content) > _GRADE_REPORT_LIMIT:
            return {"state": "unavailable"}
        data = json.loads(content)
    except FileNotFoundError:
        return {"state": "missing"}
    except (OSError, ValueError, RecursionError):
        return {"state": "unavailable"}
    if not isinstance(data, dict) or data.get("schema") != schema:
        return {"state": "unavailable"}
    status, cases = data.get("status"), data.get("cases")
    if (not isinstance(status, str) or len(status) > 40 or not status.isascii() or not status.isidentifier()
        or not isinstance(cases, list) or not all(isinstance(case, dict) and type(case.get("passed")) is bool for case in cases)):
        return {"state": "unavailable"}
    passed = sum(case["passed"] for case in cases)
    if status == "passed" and (not cases or passed != len(cases)):
        return {"state": "unavailable"}
    return {"state": status, "cases": len(cases), "passed": passed}


def workspace_grade(capture):
    """Summarize evaluator-owned outcomes without reading case or model text."""
    graders = {kind: _read_grade_result(capture / f"{kind}-grade.json", schema)
               for kind, schema in _GRADE_REPORTS.items()}
    states = {report["state"] for report in graders.values()}
    if states == {"passed"}:
        state = "passed"
    elif states == {"missing"}:
        state = "not_run"
    else:
        state = "failed" if "failed" in states else "incomplete"
    return {"state": state, "graders": graders}


def _request_evidence(trial, requests):
    prepared, native, wire, waits, changes = [], [], [], [], []
    native_attempts = paired_exchanges = 0
    largest_measured = None
    drafts = []
    catalogs = []
    visible = {"journal_dispatch": [], "trace_host_attempt": []}
    retention_states, retention_gaps = Counter(), Counter()
    coverage = Counter(linked_requests=0, linked_attempts=0, prepared_attempts=0,
                       wire_request_sizes=0, matching_retained_requests=0, measured_wire_summaries=0)
    for request in requests:
        receipt = request["receipt"]
        coordinate = {"request_sequence": receipt["request_sequence"], "step": receipt["step"]}
        if change := request.get("context_change"):
            changes.append({**coordinate, **change})
        if (elapsed := receipt.get("receipt_elapsed_us")) is not None:
            waits.append({**coordinate, "state": receipt["state"], "elapsed_us": elapsed})
        if sample := request.get("first_visible_text"):
            visible[sample["source"]].append({**coordinate, **sample})
        attempts = request["provider_attempts"]
        coverage["linked_requests"] += bool(attempts)
        coverage["linked_attempts"] += len(attempts)
        for attempt in attempts:
            label = attempt["capture"]
            selector = {**coordinate, "capture": trial if label == trial else f"{trial}/{label}",
                        "attempt": attempt["number"]}
            if draft := attempt.get("draft_context"):
                drafts.append({**selector, "instance": attempt.get("configured_instance"), "model": attempt["model"], **draft})
            estimates = attempt.get("native_inputs") or ([attempt["native_input"]] if "native_input" in attempt else [])
            if estimates:
                native_attempts += 1
                native.extend({**selector, **estimate} for estimate in estimates)
            if attempt["adapter_entry_observed"] and (context := attempt.get("input")) is not None:
                coverage["prepared_attempts"] += 1
                budget = context["estimated_budget"]
                if (tokens := budget.get("final_token_count")) is not None:
                    prepared.append({**selector, "estimated_input_tokens": tokens,
                                     "available_context_tokens": budget.get("available_context_tokens"),
                                     "messages": context["messages"]["total"], "tools": context["tools"]["total"]})
            candidates = {row["exchange"]: row for row in attempt.get("request_text_candidates", ())}
            for exchange in attempt.get("http", {}).get("requests", ()):
                if catalog := exchange.get("wire_tool_catalog"):
                    catalogs.append({**selector, "exchange": exchange["exchange"], **catalog})
                if exchange["state"] != "buffered" or "byte_count" not in exchange:
                    continue
                number = exchange["exchange"]
                candidate = candidates.get(number, {})
                retention = candidate.get("retention_state", "uninspected") if candidate else "policy_unobserved"
                gap = candidate.get("gap")
                retention_states[retention] += 1
                if gap is not None:
                    retention_gaps[gap] += 1
                coverage["wire_request_sizes"] += 1
                coverage["matching_retained_requests"] += (
                    retention == "complete" and candidate.get("transport_matches") is True
                )
                summary = candidate.get("wire_summary", {})
                coverage["measured_wire_summaries"] += summary.get("state") == "measured"
                shape = {**selector, "exchange": number, "bytes": exchange["byte_count"], "retention_state": retention,
                         **({"retention_gap": gap} if gap is not None else {})}
                if estimate := exchange.get("native_input"):
                    shape["native_input"] = estimate
                    paired_exchanges += 1
                if "response_status" in exchange:
                    shape["response_status"] = exchange["response_status"]
                wire.append(shape)
                if (size := summary.get("wire_size")) is not None and (
                    largest_measured is None or shape["bytes"] > largest_measured["bytes"]
                ):
                    largest_measured = {**shape, "wire_size": size}
    measured_deltas = [row for row in changes if "estimated_input_tokens" in row.get("count_delta", {})]
    return {
        "coverage": {**coverage, "prepared_estimates": len(prepared)},
        "wire_request_retention": {"states": dict(retention_states), "gaps": dict(retention_gaps)},
        "slowest_model_request": max(waits, key=lambda row: row["elapsed_us"], default=None),
        "first_visible_text": {
            "requests": len(requests), "unmeasured": len(requests) - sum(map(len, visible.values())),
            "by_source": {source: {"measured": len(rows),
                                   "longest": max(rows, key=lambda row: row["elapsed_ns"], default=None)}
                          for source, rows in visible.items()},
        },
        "prepared_context": {
            "first": prepared[0] if prepared else None,
            "peak": max(prepared, key=lambda row: row["estimated_input_tokens"], default=None),
            "last": prepared[-1] if prepared else None,
            "comparison_states": dict(Counter(row["state"] for row in changes)),
            "largest_increase": max((row for row in measured_deltas if row["count_delta"]["estimated_input_tokens"] > 0),
                                    key=lambda row: row["count_delta"]["estimated_input_tokens"], default=None),
            "largest_decrease": min((row for row in measured_deltas if row["count_delta"]["estimated_input_tokens"] < 0),
                                    key=lambda row: row["count_delta"]["estimated_input_tokens"], default=None),
        },
        "prepared_native_input": {
            "measured_attempts": native_attempts, "measured_exchanges": len(native), "paired_exchanges": paired_exchanges,
            "first": native[0] if native else None,
            "peak": max(native, key=lambda row: row["input_bytes"], default=None),
            "last": native[-1] if native else None,
        },
        "largest_wire_request": max(wire, key=lambda row: row["bytes"], default=None),
        **({"largest_measured_wire_request": largest_measured} if largest_measured else {}),
        **({"draft_comparisons": {"states": dict(Counter(row["status"] for row in drafts)), "attempts": drafts}}
           if drafts else {}),
        **({"wire_tool_catalogs": {"states": dict(Counter(row["state"] for row in catalogs)), "exchanges": catalogs}}
           if catalogs else {}),
    }


def _trial_summary(trial, usage, activity, captures, omitted, outcomes):
    from wairu.sessions.turn_comparison import turn_usage_observation

    slowest_tool = None
    tool_failures = Counter()
    test_output = defaultdict(list)
    hook_counts = defaultdict(Counter)
    slowest_hooks = {}
    for call in activity["tool_calls"]:
        proposal = next((row for row in call["events"] if row["type"] == "tool.proposed"), {})
        result = next((row for row in call["events"] if row["type"] == "tool.settled"), {})
        if call["outcome"] == "failed" and result.get("state") != "detached":
            tool_failures[result["name"], result.get("error_code"), result.get("exit_code"), result.get("timed_out") is True] += 1
        for name in ("pytest_output", "test_output"):
            if evidence := result.get(name):
                test_output[name].append({"step": call["step"], "result_sequence": result["at"],
                                          "exit_code": result.get("exit_code"), **evidence})
        if (elapsed := result.get("effect_to_result_us")) is not None and (
            slowest_tool is None or elapsed > slowest_tool["elapsed_us"]
        ):
            slowest_tool = {"name": proposal.get("name"), "call_id": call["call_id"], "step": call["step"],
                            "outcome": call["outcome"], "result_sequence": result["at"], "elapsed_us": elapsed}
        for hook in call.get("hooks", ()):
            phase = hook["phase"]
            hook_counts[phase][hook["state"]] += 1
            if "elapsed_ns" in hook and hook["elapsed_ns"] > slowest_hooks.get(phase, {}).get("elapsed_ns", -1):
                slowest_hooks[phase] = {"name": proposal.get("name"), "call_id": call["call_id"],
                                        "step": call["step"], **hook}
    observation = turn_usage_observation(usage)
    accounting = [row for request in activity["model_requests"] for row in request.get("accounting_lookups", ())]
    pressure_fields = ("at", "step", "before_tokens", "after_tokens", "watermark_tokens",
                       "before_bytes", "after_bytes", "watermark_bytes", "saved_text_read_count")
    headless_cuts = [{key: event[key] for key in pressure_fields if key in event}
                     for event in activity["context_events"] if event["type"] == HEADLESS_COMPACTION_EVENT]
    headless_skips = [{key: event[key] for key in (*pressure_fields, "outcome") if key in event}
                      for event in activity["context_events"] if event["type"] == HEADLESS_COMPACTION_SKIPPED]
    interactive_cuts = [{key: event[key] for key in pressure_fields if key in event}
                        for event in activity["context_events"] if event["type"] == INTERACTIVE_COMPACTION_EVENT]
    interactive_skips = [{key: event[key] for key in (*pressure_fields, "outcome") if key in event}
                         for event in activity["context_events"] if event["type"] == INTERACTIVE_COMPACTION_SKIPPED]
    rejections = [row["tool_rejection"] for row in activity["model_requests"] if "tool_rejection" in row]
    return {
        "schema": "wairu.chess.trial-summary.v1", "trial": trial,
        **{field: observation[field] for field in (
            "turn_id", "through_seq", "phase", "closed", "recorded_route", "serving_routes", "model_requests",
            "usage_sources", "metrics", "tool_stop", "output_truncated",
        )},
        **{field: usage[field] for field in ("tool_round_limit_reached", "required_check", "check_checkpoint", "checkpoints",
                                           "required_edits_checkpoint", "check_finish", "file_feedback_offload")
           if field in usage},
        **({"verification_steps": activity["verification_steps"]} if activity["verification_steps"] else {}),
        **({"verification_invocations": evidence} if (evidence := activity["verification_invocations"]) else {}),
        "tools": usage["tool_activity"]["by_tool"], "local_reads": usage["tool_activity"]["local_reads"],
        **({"approvals": approvals} if (approvals := usage["tool_activity"].get("approvals")) else {}),
        **({"saved_text_recovery": recovery} if (recovery := usage["tool_activity"].get("saved_text_recovery")) else {}),
        "slowest_tool_effect": slowest_tool,
        "tool_failures": [{"name": name, "error_code": code, "exit_code": exit_code, "count": count,
                           **({"timed_out": True} if timed_out else {})}
                          for (name, code, exit_code, timed_out), count in tool_failures.most_common()],
        "tool_stalls": activity["tool_stalls"],
        **test_output,
        **({"tool_proposal_rejections": rejections} if rejections else {}),
        **({"task_list": usage["task_list"]} if "task_list" in usage else {}),
        "request_transitions": usage["request_transitions"], "provider_latency": usage["provider_latency"],
        "tool_hooks": {"outcomes_by_phase": {phase: dict(counts) for phase, counts in hook_counts.items()},
                       "slowest_by_phase": slowest_hooks},
        "context_events": dict(Counter(event["type"] for event in activity["context_events"])),
        **({"headless_compaction": headless_cuts} if headless_cuts else {}),
        **({"headless_compaction_skips": headless_skips} if headless_skips else {}),
        **({"interactive_compaction": interactive_cuts} if interactive_cuts else {}),
        **({"interactive_compaction_skips": interactive_skips} if interactive_skips else {}),
        **_request_evidence(trial, activity["model_requests"]),
        **({"accounting_lookups": accounting} if accounting else {}),
        "observed_provider_outcomes": dict(outcomes), "omitted_captures": omitted,
        "captures": [{field: capture[field] for field in (
            "capture", "state", "workspace_grade", "missing_events", "missing_provider_observations",
            "linked_attempts", "unlinked_attempts", "duplicate_attempts", "accounting_lookups",
        ) if field in capture} for capture in captures],
    }


def _explicit_captures(run, paths):
    root = run.resolve()
    if len(paths) > _TRIAL_CAPTURE_LIMIT:
        raise ValueError(f"Select up to {_TRIAL_CAPTURE_LIMIT} native captures")
    selected, seen = [], set()
    for item in paths:
        path = root / item
        try:
            resolved = path.resolve()
        except RuntimeError as exc:
            raise ValueError("Select native capture paths without symbolic links") from exc
        if path == root or not path.is_relative_to(root) or path != resolved or path in seen:
            raise ValueError("Select distinct native capture paths within this trial")
        seen.add(path)
        directory = path.parent.parent if path.parent != root and path.parent.name == "native" else path.parent
        selected.append((str(path.relative_to(root)), directory, path))
    return selected


def report_trial(run, workspace, *, summary=False, interactive=False, turn_id=None, capture_paths=()):
    """Join one workspace's durable turn and its original and successor observations."""
    from wairu.sessions.recorded_provider import prepared_request_change, provider_summary
    from wairu.sessions.trace_catalog import recorded_turn_captures
    from wairu.sessions.trace_follow import TraceSourceChanged
    from wairu.sessions.turn_usage import turn_usage_in

    workspace = str(workspace.resolve())
    journal, turn_id = _trial_turn(run, workspace, turn_id)
    bindings = {item.path: item.binding for item in recorded_turn_captures(
        journal, workspace, turn_id, limit=_TRIAL_CAPTURE_LIMIT + 1,
    )}
    root = run.resolve()
    flat = [path for path in bindings if path.parent == root / "trace"]
    if capture_paths:
        selected, omitted = _explicit_captures(run, capture_paths), 0
    elif interactive:
        omitted = max(0, len(flat) - _TRIAL_CAPTURE_LIMIT)
        selected = [(path.stem, None, path) for path in reversed(flat[:_TRIAL_CAPTURE_LIMIT])]
    elif flat:
        paths = [path for path in bindings if path in flat or (
            path.parent.name == "native" and path.parent.parent.is_relative_to(root)
        )]
        omitted = max(0, len(paths) - _TRIAL_CAPTURE_LIMIT)
        selected = [
            (str(path.relative_to(root)), root if path in flat else path.parent.parent, path)
            for path in reversed(paths[:_TRIAL_CAPTURE_LIMIT])
        ]
    else:
        continuations = sorted(path for path in run.glob("resume-*") if not path.is_symlink() and path.is_dir())
        omitted = max(0, len(continuations) + 1 - _TRIAL_CAPTURE_LIMIT)
        selected = [(path.name, path, path / "native" / "trace.jsonl") for path in [run, *continuations[omitted:]]]
    captures, sources, traces, seen_runs = [], [], {}, set()
    text_links = defaultdict(list)
    for label, directory, path in selected:
        capture = {"capture": label}
        if directory is not None:
            capture["workspace_grade"] = workspace_grade(directory)
        captures.append(capture)
        binding = bindings.get(path)
        try:
            trace, starts, retention = read_activity_capture(
                run, directory, workspace, binding=binding, turn_id=turn_id, trace_path=path,
            )
        except FileNotFoundError:
            capture["state"] = "missing"
            continue
        except TraceSourceChanged:
            capture["state"] = "binding_changed"
            continue
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            capture["state"] = "unavailable"
            continue
        if trace["run"] in seen_runs:
            capture.update(state="duplicate", run=trace["run"])
            continue
        seen_runs.add(trace["run"])
        traces[label] = trace
        samples = trace.get("first_stream_text_samples", {})
        marks = _model_start_marks(trace, starts)
        for attempt, mark in marks.items():
            text_links[mark["journal_seq"]].append((mark, label, samples.get(attempt)))
        trace_status, routes = _provider_activity(trace, marks, retention)
        capture.update(trace_status, state="read", binding="registered" if binding is not None else "turn_identity")
        capture.update({key: trace[key] for key in ("timing", "timing_error") if key in trace})
        if retention is not None:
            capture["body_retention"] = {key: value for key, value in retention.items() if key != "directions"}
        sources.append((capture, routes))

    with journal.transaction() as db:
        db.execute("BEGIN")
        usage = turn_usage_in(db, journal, workspace, None, turn_id, include_requests=True)
        if usage is None or bool(usage["parent_session"]) != interactive:
            surface = "AVUI" if interactive else "headless"
            raise ValueError(f"Choose a recorded {surface} trial")
        activity = _recorded_trial_activity(db, journal, workspace, turn_id, usage["through_seq"])
        checkpoints = usage["provider_checkpoints"]

    requests = {row["start"]["at"]: row for row in activity["model_requests"]}
    for receipt in usage["model_request_details"]:
        sequence = receipt["request_sequence"]
        request = requests[sequence]
        request["receipt"] = receipt
        if (elapsed := receipt["first_stream_text_ns"]) is not None:
            request["first_visible_text"] = {"source": "journal_dispatch", "elapsed_ns": elapsed}
        elif receipt["state"] != "not sent" and len(links := text_links.get(sequence, ())) == 1:
            [(mark, label, elapsed)] = links
            if elapsed is not None and mark["step"] == receipt["step"]:
                request["first_visible_text"] = {"source": "trace_host_attempt", "elapsed_ns": elapsed,
                                                 "capture": label, "host_attempt": mark["attempt"]}
    previous = None
    for at, request in sorted(requests.items()):
        checkpoint = checkpoints.get(at)
        if checkpoint and checkpoint["step"] == request["start"]["step"]:
            request["provider_checkpoint"] = provider_summary(checkpoint)
            if change := prepared_request_change(checkpoint, previous):
                request["context_change"] = change
        else:
            checkpoint = None
        previous = at, checkpoint
    unlinked, outcomes, seen_attempts = [], Counter(), set()
    for capture, routes in sources:
        _link_capture_accounting(requests, capture, traces[capture["capture"]])
        capture["linked_attempts"] = capture["unlinked_attempts"] = capture["duplicate_attempts"] = 0
        for route, mark in routes:
            identifier = route["provider_attempt"]
            if identifier in seen_attempts:
                capture["duplicate_attempts"] += 1
                continue
            seen_attempts.add(identifier)
            outcomes[route["outcome"]] += 1
            route["capture"] = capture["capture"]
            request = requests.get(mark["journal_seq"]) if mark is not None else None
            if request is not None and request["start"]["step"] == mark["step"]:
                request["provider_attempts"].append(route)
                capture["linked_attempts"] += 1
            else:
                unlinked.append(route)
                capture["unlinked_attempts"] += 1
    if summary:
        return _trial_summary(run.name, usage, activity, captures, omitted, outcomes)
    _compare_trial_context(activity["model_requests"], traces)
    usage_fields = ("phase", "closed", "recorded_route", "model_requests", "model_request_timing", "journal_span_us",
                    "wall_timing", "request_transitions", "first_stream_text_timing", "provider_latency", "tool_activity",
                    "output_truncated", "tool_stop", "steps",
                    "shell_feedback_offload", "file_feedback_offload", "max_output_tokens", "task_list", "required_check",
                    "check_checkpoint", "checkpoints", "required_edits_checkpoint", "check_finish")
    return {
        "schema": "wairu.chess.trial.v1", "trial": run.name, "turn_id": turn_id, "through_seq": usage["through_seq"],
        "usage": {field: usage[field] for field in usage_fields if field in usage},
        "captures": captures, "omitted_captures": omitted, "observed_provider_outcomes": dict(outcomes),
        "unlinked_provider_attempts": unlinked,
        **activity,
    }


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Inspect a recorded chess trial without contacting the provider.")
    parser.add_argument("trial", type=Path, help="Trial directory with its isolated journal and trace folder.")
    parser.add_argument("--turn", help="Recorded turn ID for a trial with multiple turns.")
    parser.add_argument("--headless", action="store_true", help="Inspect a headless trial instead of an AVUI turn.")
    parser.add_argument("--capture", type=Path, action="append", default=[],
                        help="Select a native trace path within the trial. Repeat for successor captures.")
    parser.add_argument("--summary", action="store_true", help="Show counts, timing and verification boundaries.")
    options = parser.parse_args()
    root = options.trial.resolve()
    try:
        report = report_trial(root, root / "chess", summary=options.summary, interactive=not options.headless,
                              turn_id=options.turn, capture_paths=options.capture)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
