"""Read one recorded Darwin turn's model, tool and budget observations."""

import sqlite3
from collections import Counter
from itertools import islice

from wairu.sessions.darwin_attempts import FLY_ATTEMPTS, _attempt_fields, attempt_total_tokens
from wairu.sessions.darwin_native_timing import native_stream_summary
from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, load_darwin_turn_in
from wairu.sessions.darwin_tool_receipts import DarwinToolHistory
from wairu.sessions.fly_checkpoint import FlyDarwinRoute
from wairu.sessions.journal import (
    UninitializedJournal,
    contract_digest,
    journal_elapsed_us,
    summarize_intervals,
)
from wairu.sessions.tool_inventory_receipts import tool_handoff_windows
from wairu.sessions.turn_pausing import DARWIN_PAUSED, DARWIN_RESUMED
from wairu.sessions.turn_timing import covered_turn_timing, request_transition_timing
from wairu.sessions.usage import TokenDetails


def read_darwin_turn_usage(
    journal, workspace, turn_id, *, parent=None, attempts=False, limit=12, before=None, include_headless=True,
):
    """Read a workspace turn, optionally scoped to a conversation and headless turns."""
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            timing = None if attempts else DarwinTurnTiming(include_transitions=True)
            recording = load_darwin_turn_in(db, journal, workspace, turn_id, parent=parent, include_headless=include_headless,
                                            on_receipt=timing.observe if timing else None)
            if recording is None:
                return None
            report = _read_usage(db, recording, attempts=attempts, limit=limit, before=before)
            if timing:
                report.update(timing.report(recording, dispatched_darwin_attempts(recording)))
            return report
    except (FileNotFoundError, UninitializedJournal):
        return None


class DarwinTurnTiming:
    """Collect original receipt boundaries during one verified Darwin replay."""

    def __init__(self, *, include_transitions=False):
        self.include_transitions = include_transitions
        self.tools = DarwinToolHistory(include_source_reads=include_transitions)
        self.starts = {}
        self.returns = {}
        self.pauses = {}
        self.verifiers = {}
        self._verifier_start = None

    def observe(self, event, recording):
        self.tools.observe(event, recording)
        if event["kind"] != "darwin.checkpoint":
            return
        sequence, body = event["seq"], event["body"]
        if self.include_transitions:
            self._observe_transitions(sequence, body, recording)
        for row in (body.get(FLY_ATTEMPTS) or {}).get("recent", ()):
            number, outcome = row["number"], row["outcome"]
            if outcome == "started":
                self.starts.setdefault(number, sequence)
            elif outcome != "unconfirmed":
                self.returns.setdefault(number, sequence)

    def _observe_transitions(self, sequence, body, recording):
        if DARWIN_PAUSED in body:
            self.pauses[sequence] = None
        elif DARWIN_RESUMED in body:
            self.pauses[body[DARWIN_RESUMED]["pause_seq"]] = sequence
        pending = body.get("pending_verifier")
        if pending is None:
            return
        arguments = recording.opening.get("verifier_arguments")
        command = arguments.get("command") if isinstance(arguments, dict) else None
        if pending is True and self._verifier_start is None and isinstance(command, str):
            self._verifier_start = sequence
            self.verifiers[sequence] = None
        elif pending is False and self._verifier_start is not None:
            report, edit = body.get("check_report"), body.get("edit_verdict")
            if report is None and isinstance(edit, dict):
                report = edit.get("report")
            if isinstance(report, dict) and report.get("command_sha256") == contract_digest({"command": command}):
                verdict = report.get("checkpoint", report)
                if isinstance(verdict, dict) and isinstance(status := verdict.get("status"), str) and status != "unconfirmed":
                    self.verifiers[self._verifier_start] = sequence
            self._verifier_start = None

    def report(self, recording, attempts):
        stamps, tail = self.tools.stamps, recording.writer.tail
        model_windows = [(self.starts.get(number), self.returns.get(number)) for number in attempts]
        report = {
            "journal_span_us": journal_elapsed_us(stamps.get(1), stamps.get(tail)) if tail > 1 else None,
            "wall_timing": covered_turn_timing(stamps, tail, {
                "model_request": model_windows,
                **self.tools.timing_windows(),
            }),
        }
        if self.include_transitions:
            requests = [{"request_sequence": first, "boundary_sequence": last} for first, last in model_windows]
            report["request_transitions"] = request_transition_timing(
                stamps, requests, tools=tool_handoff_windows(self.tools.rows(recording)),
                close=tail if recording.completed is not None else None, pauses=self.pauses.items(),
                verifiers=self.verifiers.items(),
            )
        return report


def dispatched_darwin_attempts(turn):
    """Select recorded provider requests, excluding local preparation refusals."""
    return {number: row for number, row in turn.attempts.items() if number not in turn.input_preflights}


def darwin_request_counts(turn, attempts):
    outcomes = {"completed": "settled", "started": "unconfirmed"}
    counts = Counter(outcomes.get(row["outcome"], row["outcome"]) for row in attempts.values())
    if turn.input_preflights:
        counts["not sent"] = len(turn.input_preflights)
    return counts


def _read_usage(db, recording, *, attempts, limit, before):
    from wairu.sessions.darwin_parent_spending import parent_usage_in

    saved = recording.attempts
    route = FlyDarwinRoute.from_extra(recording.opening)
    interactive = recording.writer.category == INTERACTIVE_DARWIN_RECORDING
    state = "open" if recording.pending else ("abandoned" if recording.abandoned else "completed")
    report = {
        "schema": 1, "engine": "darwin", "scope": "interactive" if interactive else "headless",
        "state": state,
        "turn_id": recording.writer.id, "through_seq": recording.writer.tail,
        "recorded_route": {"instance": route.provider, "model": route.model},
        "unconfirmed_attempt": recording.unconfirmed_provider_attempt,
    }
    if attempts:
        if type(limit) is not int or not 1 <= limit <= 50 or (
            before is not None and (type(before) is not int or not 1 <= before <= len(saved) + 1)
        ):
            raise ValueError("Use a page size from 1 to 50 and a valid Darwin attempt number.")
        eligible = (number for number in reversed(saved) if before is None or number < before)
        numbers = list(islice(eligible, limit + 1))
        page = numbers[:limit]
        report["next_before"] = page[-1] if len(numbers) > limit else None
        spending, states = parent_usage_in(db, recording, page)
        report["requests"] = [_request(recording, number, states.get(number)) for number in page]
    else:
        spending, _ = parent_usage_in(db, recording, ())
        report.update(_summary(recording))
        fields = {key for row in recording.native_effects.values() for key in row}
        if fields & {"swarm_id", "council_id"}:
            report.update(_coordination_usage_in(db, recording, fields))
    if spending is not None:
        report["spending"] = spending
    return report


def _coordination_usage_in(db, recording, fields):
    from wairu.sessions.council_usage import darwin_council_usage_in
    from wairu.sessions.swarm_usage import darwin_swarm_usage_in

    sections = {}
    for tool, read in (("swarm", darwin_swarm_usage_in), ("council", darwin_council_usage_in)):
        if f"{tool}_id" not in fields:
            continue
        try:
            if usage := read(db, recording):
                sections[tool] = usage
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            sections[f"{tool}_unavailable"] = True
    return sections


def _request(recording, number, spending_state):
    attempt = recording.attempts[number]
    record = _attempt_fields(attempt)
    record.pop("trace", None)
    record.update(
        number=number,
        request_sequence=recording.attempt_sequences[number],
        outcome=attempt["outcome"],
    )
    if original := recording.provider_resends.get(number):
        record["resend_of"] = original
    if number in recording.input_preflights:
        record["local_input_refused"] = True
    if number in recording.native_stream_timings:
        record["native_stream_timing"] = recording.native_stream_timings[number]
    if spending_state is not None:
        record["spending_state"] = spending_state
    return record


def darwin_token_coverage(records):
    """Count each token direction and only include fully measured totals."""
    coverage = {"input": sum("prompt_tokens" in row for row in records),
                "output": sum("completion_tokens" in row for row in records)}
    totals = [attempt_total_tokens(row) for row in records
              if "total_tokens" in row or {"prompt_tokens", "completion_tokens"} <= row.keys()]
    coverage["total"] = len(totals)
    return coverage, sum(totals) if totals else None


def _summary(recording):
    records = recording.attempts.values()
    effects = Counter((row["tool"], row["state"]) for row in recording.native_effects.values())
    details = TokenDetails()
    for row in records:
        details.merge(TokenDetails.observed(row))
    coverage, total = darwin_token_coverage(records)
    streams = native_stream_summary(recording.native_stream_timings.values())
    return {
        "usage": recording.usage_summary(),
        "model_attempt_outcomes": dict(Counter(row["outcome"] for row in records)),
        "token_coverage": coverage,
        "measured_total_tokens": total,
        "token_details": {key: {"tokens": details.tokens[key], "samples": samples}
                          for key, samples in details.samples.items()},
        "cache_read_input_tokens": details.cache_read_input,
        "model_request_timing": summarize_intervals(
            row["elapsed_ns"] // 1_000 if "elapsed_ns" in row else None for row in records
        ),
        **({"native_stream_timing": streams} if streams else {}),
        "native_effects": [{"tool": tool, "state": state, "count": count}
                           for (tool, state), count in sorted(effects.items())],
    }
