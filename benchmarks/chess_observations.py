"""Join one chess trial's headless events and private trace metadata."""

from collections import defaultdict
from uuid import UUID, uuid4

from wairu.cli.headless_jsonl import QUESTION_REQUEST_EVENTS, QUESTION_RESOLUTION_EVENTS
from wairu.sessions.trace_context import context_progression
from wairu.sessions.trace_links import model_start_link

_CONTEXT_MARKS = {
    "model.preflight_refused", "model.context_rejected", "model.context_limit",
    "model.context_retry_prepared", "model.context_retry_stopped", "model.retry_scheduled",
}
_TOOL_MARKS = {
    "tool.proposed", "tool.approval_requested", "tool.approval", "tool.started", "tool.settled",
    *QUESTION_REQUEST_EVENTS, *QUESTION_RESOLUTION_EVENTS,
}
_SHELL_SAMPLE = (
    "state", "output_basis", "elapsed_ms", "stdout_bytes", "stderr_bytes", "attachment", "job_id", "resource_usage",
)
_MODEL_SAMPLE = ("state", "elapsed_ms", "provider_phase", "provider_outcome", "http_state", "exchange", "status_code")
_HTTP_RESPONSE = ("state", "status_code", "byte_count", "fragments", "headers_elapsed_ns", "elapsed_ns")


def _trial_turn(run, workspace):
    from wairu.sessions.journal import SessionJournal

    journal = SessionJournal(run / "home" / ".local" / "share" / "wairu" / "journal")
    turns = journal.streams(str(workspace), "coding", limit=2)
    if len(turns) != 1:
        raise ValueError("The trial must have one recorded coding turn")
    return journal, turns[0]["id"]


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


def report_activity(frames, trace=None, starts=(), *, retention=None):
    requests, tool_calls, context_events = {}, [], []
    current_calls = {}
    for frame in frames:
        kind = frame["type"].removeprefix("swarm.")
        turn = frame.get("worker_turn_id", frame.get("turn_id"))
        if kind.startswith("context.") or kind in _CONTEXT_MARKS:
            context_events.append(frame)
        if kind == "model.started":
            requests[turn, frame["at"]] = {"start": frame, "provider_attempts": [], "tool_calls": []}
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
        request_bodies = {(row["attempt"], row["exchange"]): row for row in (retention or {}).get("directions", ())
                          if row["direction"] == "request"}
        progression = context_progression(trace)
        trace_status = {key: trace[key] for key in ("run", "closed", "missing_events", "http_bodies") if key in trace}
        trace_status.update({key: progression[key] for key in ("missing_provider_observations", "unavailable_provider_calls")})
        provider_attempts = {item["provider_attempt"]: item for item in trace.get("provider_attempts", ())}
        marks = {}
        for row in starts:
            mark = model_start_link(row, turn_bound="turn_id" in trace)
            if mark is not None:
                attempt = mark["attempt"]
                marks[attempt] = mark if attempt not in marks else None
        for route in progression["attempts"]:
            observed = provider_attempts[route["provider_attempt"]]
            route["streaming"] = observed["streaming"]
            route["duration_ns"] = observed["duration_ns"]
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
                            if "transport_matches" in evidence:
                                candidate["transport_matches"] = evidence["transport_matches"]
                        else:
                            candidate["retention_state"] = "uninspected" if status == "inspected" else status
                    candidates.append(candidate)
                route["request_text_candidates"] = candidates
            mark = marks.get(route["attempt"])
            request = requests.get((trace.get("turn_id"), mark["journal_seq"])) if mark is not None else None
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
        "tool_calls": tool_calls,
        "live_tool_outcomes": dict(tool_outcomes),
    }
