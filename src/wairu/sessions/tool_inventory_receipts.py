"""Bounded tool-catalog evidence captured at recorded model-attempt admission."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, deque
from contextlib import nullcontext
from uuid import UUID

from wairu.plugins.line_reader import READ_FILE_RANGES_LIMIT
from wairu.sessions.journal import contract_digest, format_elapsed_us, journal_elapsed_us, summarize_intervals
from wairu.sessions.test_output import format_test_output_rows, observed_test_output
from wairu.sessions.recorded_provider import provider_outcomes_in
from wairu.sessions.saved_text_reads import SAVED_TEXT_ORIGIN_LABELS, SAVED_TEXT_READ_TOOL, format_saved_text_range
from wairu.sessions.shell_grants import SHELL_GRANT_SOURCE
from wairu.sessions.tool_artifacts import MODEL_RANGE_LIMIT
from wairu.sessions.tool_outcomes import (
    HOST_TOOL_REJECTION, REPEATABLE_READ_TOOLS, TOOL_ERROR_CODES,
    format_source_range_summary, format_tool_proposal_issue, local_read_round,
    recorded_tool_result_state, shell_exit_details, shell_exit_label, source_range_summary, tool_error_summary, tool_outcome_ok,
    valid_tool_proposal_issue,
)

_VERSION = 1
_ROW_LIMIT = 128
_READ_REPEAT_LIMIT = 32
_OBSERVED_READ_TOOLS = REPEATABLE_READ_TOOLS | {"read_file"}
_ATTEMPT_LIMIT = 64
_LABEL_LIMIT = 160
_DIGEST = re.compile(r"[0-9a-f]{64}")
_SOURCE_FIELDS = ("name", "build", "profile", "platform", "backend", "authentication", "owner_grant")
_POLICY_FIELDS = ("name", "source", "exposure", "risk", "approval")
_COUNTS = ("requested", "catalog", "sources")
_NOT_SENT = (
    "attempt.not_sent", "attempt.input_changed", "attempt.feedback_input_changed", "attempt.capacity_retry",
    "attempt.undispatched_retry",
)
_REPLY = ("attempt.settled", "attempt.reconciled")
ATTEMPT_OUTCOMES = frozenset({"unconfirmed", "reply recorded", "rate limited", "not sent", "context rejected"})
DARWIN_TOOL_RECEIPT = "wairu.darwin.tool-result.v1"
_TOOL_STATES = frozenset({"succeeded", "failed", "denied", "skipped", "detached", "effect pending",
                          "outcome unconfirmed", "not run", "approved", "awaiting approval", "proposed"})
_REJECTIONS = frozenset({"malformed", "rejected", HOST_TOOL_REJECTION})
_TOOL_TIMINGS = {
    "approval_wait_us": ("approval_request", "approval_decision"),
    "effect_to_result_us": ("effect_start", "result"),
}


def _label(value: str) -> str:
    if not isinstance(value, str):
        return "unknown"
    if len(value) > _LABEL_LIMIT or any(not char.isprintable() for char in value):
        return "label-sha256:" + hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()
    return value


def requested_tool_definitions(requested) -> list[dict]:
    return [
        {"name": _label(tool.name), "definition_sha256": contract_digest({
            "name": tool.name, "description": tool.description, "parameters": tool.parameters,
        })}
        for tool in requested or ()
    ]


def capture_tool_inventory(runtime: str, provider, model, requested, catalog, sources) -> dict:
    """Keep ordered definition digests and allowlisted metadata from this boundary."""
    requested = list(requested or ())
    names = {tool.name for tool in requested}
    offer = requested_tool_definitions(requested)
    rows = []
    for tool in catalog[:_ROW_LIMIT]:
        row = {key: _label(tool[key]) for key in _POLICY_FIELDS}
        if tool["name"] in names:
            row["exposure"] = "prepared"
        elif row["exposure"] == "eligible":
            row["exposure"] = "withheld"
        rows.append(row)
    source_rows = [
        {key: _label(row[key]) for key in _SOURCE_FIELDS} for row in (sources or ())[:_ROW_LIMIT]
    ]
    body = {
        "version": _VERSION, "runtime": runtime,
        "route": {"provider": _label(provider), "model": _label(model)},
        "requested": offer[:_ROW_LIMIT], "request_sha256": contract_digest({"tools": offer}),
        "catalog": rows, "sources": source_rows,
        "sources_observed": sources is not None,
        "counts": {"requested": len(requested), "catalog": len(catalog), "sources": len(sources or ())},
    }
    return {**body, "sha256": contract_digest(body)}


def _valid_label(value) -> bool:
    return isinstance(value, str) and len(value) <= _LABEL_LIMIT and all(char.isprintable() for char in value)


def saved_catalog_members(inventory, names, *, include_blocked=False):
    """Match live names against a complete saved inventory."""
    catalog = inventory["catalog"]
    if inventory["counts"]["catalog"] != len(catalog):
        return None
    recorded = {
        row["name"] for row in catalog
        if include_blocked or row["exposure"] in {"prepared", "withheld", "on demand"}
    }
    return {name for name in names if _label(name) in recorded}


def _valid_digest(value) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _labels(row, fields) -> bool:
    return isinstance(row, dict) and row.keys() == set(fields) and all(_valid_label(value) for value in row.values())


def valid_tool_inventory(inventory) -> bool:
    if not isinstance(inventory, dict) or inventory.keys() != {
        "version", "runtime", "route", "requested", "request_sha256", "catalog", "sources", "sources_observed",
        "counts", "sha256",
    }:
        return False
    counts = inventory["counts"]
    if (type(inventory["version"]) is not int or inventory["version"] != _VERSION
            or type(inventory["sources_observed"]) is not bool
            or not _valid_digest(inventory["runtime"]) or not _valid_digest(inventory["sha256"])
            or not _valid_digest(inventory["request_sha256"])
            or not _labels(inventory["route"], ("provider", "model"))
            or not isinstance(counts, dict) or counts.keys() != set(_COUNTS)):
        return False
    for key in _COUNTS:
        total, rows = counts[key], inventory[key]
        if type(total) is not int or total < 0 or not isinstance(rows, list) or len(rows) != min(total, _ROW_LIMIT):
            return False
    if not inventory["sources_observed"] and counts["sources"]:
        return False
    if any(
        not isinstance(row, dict) or row.keys() != {"name", "definition_sha256"}
        or not _valid_label(row["name"]) or not _valid_digest(row["definition_sha256"])
        for row in inventory["requested"]
    ):
        return False
    if counts["requested"] <= _ROW_LIMIT and inventory["request_sha256"] != contract_digest({"tools": inventory["requested"]}):
        return False
    if any(not _labels(row, _POLICY_FIELDS) or row["exposure"] not in {
        "prepared", "withheld", "on demand", "persona blocked", "approval blocked", "outside task scope",
    } for row in inventory["catalog"]) or any(not _labels(row, _SOURCE_FIELDS) for row in inventory["sources"]):
        return False
    return inventory["sha256"] == contract_digest({key: value for key, value in inventory.items() if key != "sha256"})


def _event_body(event, *, label="model-attempt") -> dict:
    payload = event["body"]
    if hashlib.sha256((event["kind"] + "\0" + payload).encode()).hexdigest() != event["digest"]:
        raise ValueError(f"The {label} receipt failed verification.")
    return json.loads(payload)


def _selected_outcome(db, turn: str, selected: int, step: int) -> tuple[dict, dict | None]:
    related = (*_NOT_SENT, *_REPLY, "attempt.context_rejected", "attempt.throttled_retry")
    kinds = ",".join("?" for _ in related)
    event = db.execute(
        f"SELECT seq, kind, digest, body FROM events WHERE stream=? AND seq>? AND kind IN ({kinds}) "
        "AND json_extract(body,'$.step')=? AND seq < COALESCE((SELECT MIN(seq) FROM events "
        "WHERE stream=? AND seq>? AND kind='attempt.started'), 9223372036854775807) ORDER BY seq LIMIT 1",
        (turn, selected, *related, step, turn, selected),
    ).fetchone()
    if event is None:
        return {"outcome": "unconfirmed", "outcome_sequence": None}, None
    body = _event_body(event)
    if event["kind"] in _REPLY:
        if event["kind"] == "attempt.reconciled" and body.get("attempt_sequence") != selected:
            raise ValueError("The reconciled model reply belongs to a different start.")
        outcome = "reply recorded"
    elif event["kind"] == "attempt.throttled_retry":
        outcome = "rate limited"
    elif event["kind"] in _NOT_SENT or body.get("request_not_sent") is True:
        outcome = "not sent"
    else:
        outcome = "context rejected"
    return {"outcome": outcome, "outcome_sequence": event["seq"]}, body if event["kind"] in _REPLY else None


def _call_outcome(turn, key, tool, *, live, ended):
    denied = turn.approvals.get(key, {}).get("approved") is False
    if saved := turn.results.get(key):
        result, executed = saved["result"], saved["executed"]
        error = tool_error_summary(result)
        state = recorded_tool_result_state(tool, result, executed=executed, denied=denied)
        return {"state": state, "executed": executed, **error, **shell_exit_details(tool, result),
                **source_range_summary(tool, result)}
    if key in turn.effects:
        return {"state": "effect pending" if live else "outcome unconfirmed"}
    if denied:
        return {"state": "denied"}
    if ended:
        return {"state": "not run"}
    if key in turn.approvals:
        return {"state": "approved"}
    return {"state": "awaiting approval" if key in turn.requests else "proposed"}


def _call_record(turn, step, call, *, live, ended):
    from wairu.sessions.coding_receipts import WORKSPACE_EDIT_PERMISSION
    from wairu.sessions.tool_outcomes import PARTICIPANT_VETO_SOURCE

    key = turn.call_key(step, call["id"])
    decision = {}
    if type((approval := turn.approvals.get(key, {})).get("approved")) is bool:
        source = approval.get("source")
        decision = {
            "approval_granted": approval["approved"],
            "approval_source": source if source in (SHELL_GRANT_SOURCE, WORKSPACE_EDIT_PERMISSION, PARTICIPANT_VETO_SOURCE)
            else "unattributed",
        }
    receipts = {
        "approval_request": turn.requests.get(key, {}).get("sequence"),
        "approval_decision": turn.approval_sequences.get(key),
        "effect_start": turn.effect_sequences.get(key),
        "result": turn.result_sequences.get(key),
    }
    return {"tool": _label(call["name"]),
            "receipts": {name: seq for name, seq in receipts.items() if seq is not None},
            **decision,
            **({"saved_text_page": page} if (page := turn.saved_text_pages.get(key)) else {}),
            **_call_outcome(turn, key, call["name"], live=live, ended=ended)}


def _ended(turn):
    return bool(turn.closed or turn.archive_request or turn.archived or turn.cancelled)


def _execution(db, turn, step, sequence, proposal, *, include_timing):
    rejection = proposal.get("tool_rejection")
    if (isinstance(rejection, dict) and isinstance(reason := rejection.get("reason"), str)
            and reason in _REJECTIONS and type(rejection.get("repair")) is bool):
        issue = rejection.get("issue")
        return {"state": "rejected", "proposal_sequence": sequence, "reason": reason, "repair": rejection["repair"],
                **({"issue": issue} if reason != "malformed" and valid_tool_proposal_issue(issue) else {})}
    if not proposal.get("calls"):
        return None
    try:
        turn.load_in(db)
        if turn.step_sequences.get(step) != sequence:
            raise ValueError("The selected reply is not the recorded tool proposal for this step")
    except (KeyError, TypeError, ValueError):
        return {"state": "unavailable", "proposal_sequence": sequence}
    ended = _ended(turn)
    live = not ended and turn.claimed()
    calls = turn.steps[step]["calls"]
    rows = [{"ordinal": ordinal, **_call_record(turn, step, call, live=live, ended=ended)}
            for ordinal, call in enumerate(calls[:_ROW_LIMIT], 1)]
    if include_timing:
        add_tool_timings(db, turn.id, rows)
    return {"state": "observed", "proposal_sequence": sequence, "count": len(calls), "calls": rows}


def model_tool_outcome_in(db, turn, sequence, step, *, include_timing=False):
    """Project the reply before another start, and its scoped tool lifecycle."""
    outcome, proposal = _selected_outcome(db, turn.id, sequence, step)
    if proposal and (execution := _execution(
        db, turn, step, outcome["outcome_sequence"], proposal, include_timing=include_timing,
    )):
        outcome["tool_execution"] = execution
    return outcome


def _timing_pairs(receipts):
    for field, (start, end) in _TOOL_TIMINGS.items():
        first, last = receipts.get(start), receipts.get(end)
        if first is not None and last is not None and first < last:
            yield field, first, last


def add_tool_timings(db, turn_id, rows, *, stamps=None):
    pairs = [(row, field, first, last) for row in rows for field, first, last in _timing_pairs(row["receipts"])
             if field != "effect_to_result_us" or not row.get("recovered")]
    if not pairs:
        return
    if stamps is None:
        sequences = sorted({seq for _, _, first, last in pairs for seq in (first, last)})
        stamps = dict(db.execute("SELECT seq, at FROM events WHERE stream=? AND seq IN (SELECT value FROM json_each(?))",
                                 (turn_id, json.dumps(sequences))))
    for row, field, first, last in pairs:
        if (elapsed := journal_elapsed_us(stamps.get(first), stamps.get(last))) is not None:
            row[field] = elapsed


def recorded_tool_calls_in(db, turn, *, live=False, stamps=None):
    """Read call outcomes and timing from a loaded turn, without its arguments or result bodies."""
    ended = _ended(turn)
    rows = [_call_record(turn, step, call, live=live and not ended, ended=ended)
            for step, proposal in turn.steps.items() for call in proposal["calls"]]
    add_tool_timings(db, turn.id, rows, stamps=stamps)
    return rows


def _local_read_repetition(turn):
    """Match executed results of the same built-in read without publishing their content."""
    comparable = []
    successful = 0
    batch_ranges = Counter()
    for step, proposal in turn.steps.items():
        for call in proposal["calls"]:
            tool = call["name"]
            if tool not in _OBSERVED_READ_TOOLS:
                continue
            key = turn.call_key(step, call["id"])
            saved = turn.results.get(key)
            if not saved or not saved["executed"]:
                continue
            execution = saved["result"]
            local_read = turn.effects.get(key, {}).get("proof") == {"local_read": True}
            if tool == "read_file_ranges" and local_read and execution.get("success") is True:
                pages = execution["result"].get("results", ())
                batch_ranges.update("failed" if "error" in page else "succeeded" for page in pages)
            if not tool_outcome_ok(tool, execution):
                continue
            successful += 1
            if tool == "read_file" and execution.get("local_text_read") is True:
                digest = contract_digest({"tool": tool, "arguments": call["arguments"], "result": execution["result"]})
            elif local_read:
                digest = local_read_round([call], [execution])
            else:
                continue
            if digest is not None:
                comparable.append((turn.result_sequences[key], tool, digest))

    previous_results = {}
    repeats_by_tool = Counter()
    repeats = deque(maxlen=_READ_REPEAT_LIMIT)
    for sequence, tool, digest in sorted(comparable):
        previous = previous_results.get(digest)
        previous_results[digest] = sequence
        if previous is not None:
            repeats_by_tool[tool] += 1
            repeats.append({"tool": tool, "previous_result_sequence": previous, "result_sequence": sequence})
    return {"successful": successful, "comparable": len(comparable), "repeated": sum(repeats_by_tool.values()),
            "repeated_by_tool": dict(repeats_by_tool), "recent_repeats": list(repeats),
            **({"batch_ranges": dict(batch_ranges)} if batch_ranges else {})}


def tool_handoff_windows(rows):
    """Keep the admission and terminal tool receipts paired by recorded call."""
    for row in rows:
        receipts = row["receipts"]
        first = receipts.get("approval_request", receipts.get("effect_start"))
        last = receipts.get("result")
        if last is None and "effect_start" not in receipts and row.get("approval_granted") is False:
            last = receipts.get("approval_decision")
        if first is not None or last is not None:
            yield first, last


def recorded_tool_activity_in(db, turn, *, live, stamps):
    """Project a loaded turn's native tool calls and timing windows."""
    rows = recorded_tool_calls_in(db, turn, live=live, stamps=stamps)
    by_tool = {}
    for row in rows:
        by_tool.setdefault(row["tool"], Counter())[row["state"]] += 1
    windows = {field: [(row["receipts"][first], row["receipts"].get(last))
                       for row in rows if first in row["receipts"]]
               for field, (first, last) in _TOOL_TIMINGS.items()}
    pages = sorted(turn.saved_text_pages.values(), key=lambda page: page["result_sequence"])
    recovery = {"pages": len(pages), "bytes": sum(page.get("disclosed_bytes", page["end"] - page["start"]) for page in pages),
                "source_results": len({page["source_result_sequence"] for page in pages}),
                "recent_pages": pages[-_READ_REPEAT_LIMIT:]}
    return {
        "outcomes": dict(Counter(row["state"] for row in rows)),
        "by_tool": {tool: dict(counts) for tool, counts in by_tool.items()},
        "rejected_groups": sum("tool_rejection" in step for step in turn.steps.values()),
        "local_reads": _local_read_repetition(turn),
        **({"approvals": approvals} if (approvals := approval_activity(rows)) else {}),
        **({"saved_text_recovery": recovery} if pages else {}),
        "timings": {field: summarize_intervals(
            row.get(field) for row in rows for key, _, _ in _timing_pairs(row["receipts"]) if key == field
        ) for field in _TOOL_TIMINGS},
    }, windows, list(tool_handoff_windows(rows))


def approval_activity(rows):
    """Group verified decisions without inferring a person from an unlabelled receipt."""
    pending = 0
    by_source = {}
    for row in rows:
        receipts = row["receipts"]
        if "approval_decision" not in receipts:
            pending += "approval_request" in receipts
            continue
        source = row.get("approval_source", "unattributed")
        group = by_source.setdefault(source, {"approved": 0, "denied": 0, "without_request": 0, "samples": []})
        if type(granted := row.get("approval_granted")) is bool:
            group["approved" if granted else "denied"] += 1
        else:
            group["unknown_outcomes"] = group.get("unknown_outcomes", 0) + 1
        if "approval_request" in receipts:
            group["samples"].append(row.get("approval_wait_us"))
        else:
            group["without_request"] += 1
    if not (pending or by_source):
        return {}
    for group in by_source.values():
        group["wait_us"] = summarize_intervals(group.pop("samples"))
    return {"by_source": by_source, "unanswered_requests": pending}


def approval_activity_rows(activity):
    rows = []
    for source, group in sorted(activity.get("by_source", {}).items()):
        timing = group["wait_us"]
        details = [f"{group['approved']:,} approved", f"{group['denied']:,} denied"]
        if count := group.get("unknown_outcomes"):
            details.append(f"{count:,} missing outcome")
        if count := group["without_request"]:
            details.append(f"{count:,} without a request receipt")
        if timing["boundaries"]:
            details.append(f"{timing['measured']:,}/{timing['boundaries']:,} waits measured")
        if timing["measured"]:
            details.append(f"{format_elapsed_us(timing['sum_us'])} summed")
        rows.append((f"Approval · {source.replace('-', ' ')}", " · ".join(details)))
    if count := activity.get("unanswered_requests"):
        rows.append(("Unanswered approval requests", f"{count:,}"))
    return rows


def tool_execution_lines(execution):
    state, sequence = execution["state"], execution["proposal_sequence"]
    if state == "unavailable":
        yield f"Tool execution · receipt #{sequence} · could not verify call history"
    elif state == "rejected":
        reason = execution["reason"].replace("_", " ")
        yield f"Tool proposal rejected · receipt #{sequence} · {reason}"
        if issue := execution.get("issue"):
            yield "  " + format_tool_proposal_issue(issue)
    else:
        yield f"Tool execution · proposal #{sequence} · {execution['count']} calls"
        for call in execution["calls"]:
            details = [call["state"]]
            if ranges := call.get("source_ranges"):
                details.append(format_source_range_summary(ranges))
            if "exit_code" in call:
                details.append(shell_exit_label(call))
            if code := call.get("error_code"):
                details.append(code.replace("_", " "))
            if source := call.get("approval_source"):
                details.append(f"approval {source.replace('-', ' ')}")
            details.extend(f"{name.replace('_', ' ')} #{seq}" for name, seq in call["receipts"].items())
            yield f"  {call['ordinal']}. {call['tool']} · " + " · ".join(details)
            if page := call.get("saved_text_page"):
                yield f"     {format_saved_text_range(page)}"
            timing = ((label, call[key]) for key, label in (
                ("approval_wait_us", "approval wait"), ("effect_to_result_us", "effect to result"),
            ) if key in call)
            if elapsed := " · ".join(f"{label} {format_elapsed_us(value)}" for label, value in timing):
                yield f"     {elapsed}"
        if extra := execution["count"] - len(execution["calls"]):
            yield f"  … {extra} additional calls"


def valid_tool_execution(view, *, proposal, through):
    if (not isinstance(view, dict) or type(view.get("proposal_sequence")) is not int
            or type(proposal) is not int or view["proposal_sequence"] != proposal or not 1 < proposal <= through):
        return False
    base = {"state", "proposal_sequence"}
    state = view.get("state")
    if state == "unavailable":
        return view.keys() == base
    if state == "rejected":
        required = base | {"reason", "repair"}
        return (required <= view.keys() <= required | {"issue"} and isinstance(view["reason"], str)
                and view["reason"] in _REJECTIONS and type(view["repair"]) is bool
                and ("issue" not in view or (view["reason"] != "malformed" and valid_tool_proposal_issue(view["issue"]))))
    if state != "observed" or view.keys() != base | {"count", "calls"}:
        return False
    rows, count = view["calls"], view["count"]
    if type(count) is not int or count < 1 or not isinstance(rows, list) or len(rows) != min(count, _ROW_LIMIT):
        return False
    required = {"ordinal", "tool", "state", "receipts"}
    for ordinal, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or not required <= row.keys() <= required | {
            "executed", "exit_code", "timed_out", "error_code", "saved_text_page", "source_ranges", *_TOOL_TIMINGS,
        } or type(row["ordinal"]) is not int or row["ordinal"] != ordinal or not _valid_label(row["tool"])
                or not isinstance(row["state"], str) or row["state"] not in _TOOL_STATES):
            return False
        receipts = row["receipts"]
        if (not isinstance(receipts, dict) or receipts.keys() - {"approval_request", "approval_decision", "effect_start", "result"}
                or any(type(seq) is not int or not proposal < seq <= through for seq in receipts.values())
                or ("executed" in row and (type(row["executed"]) is not bool or "result" not in receipts))
                or ("exit_code" in row and (type(row["exit_code"]) is not int or type(row.get("timed_out")) is not bool))
                or ("error_code" in row and (not isinstance(row["error_code"], str) or row["error_code"] not in TOOL_ERROR_CODES))):
            return False
        if "saved_text_page" in row and not _valid_saved_text_page(row, proposal):
            return False
        if "source_ranges" in row:
            counts = row["source_ranges"]
            if (row["tool"] != "read_file_ranges" or row.get("executed") is not True or "effect_start" not in receipts
                    or not isinstance(counts, dict) or counts.keys() != {"succeeded", "failed"}
                    or any(type(n) is not int or not 0 <= n <= 4 for n in counts.values())
                    or not 1 <= sum(counts.values()) <= 4
                    or row["state"] != ("succeeded" if counts["succeeded"] else "failed")):
                return False
        paired = {field for field, *_ in _timing_pairs(receipts)}
        if any(field not in paired or type(row[field]) is not int or not 0 <= row[field] < 2**63
               for field in _TOOL_TIMINGS.keys() & row.keys()):
            return False
    return True


def _valid_saved_text_page(row, proposal):
    page = row["saved_text_page"]
    if not isinstance(page, dict):
        return False
    origins = SAVED_TEXT_ORIGIN_LABELS.keys() & page.keys()
    if len(origins) != 1:
        return False
    [origin] = origins
    fields = {origin, "source_result_sequence", "result_sequence", "start", "end", "available_bytes"}
    numbered = "first_line" in page
    if numbered:
        fields.update(("first_line", "last_line"))
    if "batch_index" in page:
        fields.add("batch_index")
    partial_search = "withheld_hits" in page or "disclosed_bytes" in page
    if partial_search:
        fields.update(("withheld_hits", "disclosed_bytes"))
    return (row["tool"] == SAVED_TEXT_READ_TOOL and row["state"] == "succeeded" and row.get("executed") is True
            and page.keys() == fields and all(type(value) is int for value in page.values())
            and page["result_sequence"] == row["receipts"].get("result")
            and 0 < page["source_result_sequence"] < page[origin] < proposal
            and (not numbered or 1 <= page["first_line"] <= page["last_line"] < 2**53)
            and ("batch_index" not in page or 1 <= page["batch_index"] <= READ_FILE_RANGES_LIMIT)
            and 0 <= page["start"] <= page["end"] <= page["available_bytes"] < 2**63
            and page["end"] - page["start"] <= MODEL_RANGE_LIMIT
            and (not partial_search or (
                not numbered and "batch_index" not in page
                and 0 <= page["disclosed_bytes"] < page["end"] - page["start"]
                and 1 <= page["withheld_hits"] <= page["end"] - page["start"] - page["disclosed_bytes"]
            )))


def read_tool_inventory(journal, workspace: str, turn_id: str, attempt: int | None = None, *, include_timing=True) -> dict:
    from wairu.sessions.coding_receipts import CodingReceipts

    turn = UUID(turn_id).hex
    if attempt is not None and (type(attempt) is not int or not 1 <= attempt <= 2**63 - 1):
        raise ValueError("Use a positive model-attempt receipt sequence.")
    with journal.transaction() as db:
        db.execute("BEGIN")
        stream = db.execute(
            "SELECT tail, parent FROM streams WHERE workspace=? AND id=? AND category='coding'", (workspace, turn),
        ).fetchone()
        if stream is None:
            raise ValueError("Unknown coding turn in this workspace.")
        rows = list(db.execute(
            "SELECT seq, json_extract(body,'$.step') AS step, json_type(body,'$.tool_inventory') AS inventory "
            "FROM events WHERE stream=? AND kind='attempt.started' ORDER BY seq LIMIT ?", (turn, _ATTEMPT_LIMIT + 1),
        ))
        selected = attempt if attempt is not None else rows[0]["seq"] if rows else None
        view = {
            "turn_id": turn, "through_seq": stream["tail"], "selected_attempt": selected,
            "attempts": [
                {"sequence": row["seq"], "step": row["step"], "captured": row["inventory"] == "object"}
                for row in rows[:_ATTEMPT_LIMIT]
            ],
            "more_attempts": len(rows) > _ATTEMPT_LIMIT,
            "state": "unobserved", "inventory": None, "outcome": "unconfirmed", "outcome_sequence": None,
        }
        if selected is None:
            return view
        event = db.execute(
            "SELECT kind, digest, body FROM events WHERE stream=? AND kind='attempt.started' AND seq=?", (turn, selected),
        ).fetchone()
        if event is None:
            raise ValueError("The sequence does not identify an attempt in this turn.")
        body = _event_body(event)
        if type(body.get("step")) is not int or body["step"] < 0:
            raise ValueError("Invalid recorded model-attempt step.")
        if "tool_inventory" in body:
            inventory = body["tool_inventory"]
            if not valid_tool_inventory(inventory) or inventory["runtime"] != body.get("completion", {}).get(
                "runtime", inventory["runtime"],
            ):
                raise ValueError("The tool-inventory receipt failed verification.")
            view.update(state="captured", inventory=inventory)
        step = body["step"]
        receipts = CodingReceipts(journal, workspace, turn, parent=stream["parent"])
        view.update(selected_step=step, **model_tool_outcome_in(
            db, receipts, selected, step, include_timing=include_timing,
        ))
        if observation := provider_outcomes_in(db, turn, attempt_sequence=selected, step=step):
            view["provider_outcome"] = observation
        return view


TOOL_OUTPUT_PAGE = 4_000
TOOL_OUTPUT_PAGE_MAX = 12_000


class ToolReceiptNotFound(ValueError):
    """The selected coordinate does not identify a settled tool result."""


class ToolReceiptOutputUnavailable(ValueError):
    """The selected receipt has no readable output page."""


def _receipt_turn_id(value):
    if value is None:
        return None
    try:
        if re.fullmatch(r"[0-9a-fA-F]{8,32}", value):
            return value.lower()
        return UUID(value).hex
    except (TypeError, ValueError):
        raise ValueError("Enter a turn ID or a prefix of at least eight hexadecimal characters.") from None


def read_tool_receipt(journal, workspace, sequence, *, turn_id=None, parent=None, output=False,
                      offset=0, limit=TOOL_OUTPUT_PAGE, db=None):
    """Resolve one committed result to its exact native call under the current scope."""
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.conversation_index import MIXED_INTERACTIVE_TURN
    from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING
    from wairu.sessions.journal import UninitializedJournal

    prefix = _receipt_turn_id(turn_id)
    if prefix is None and parent is None:
        raise ValueError("Enter a recorded turn ID.")
    scope = "conversation" if parent is not None else "workspace"
    selector = prefix + "%" if prefix is not None else None
    try:
        with (journal.transaction() if db is None else nullcontext(db)) as connection:
            if db is None:
                connection.execute("BEGIN")
            streams = connection.execute(f"""
                SELECT s.id, s.parent, s.category FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                WHERE s.workspace=? AND s.category IN ('coding', ?, ?)
                  AND (? IS NULL OR (s.parent=? AND {MIXED_INTERACTIVE_TURN}))
                  AND (? IS NULL OR s.id LIKE ?)
                ORDER BY opening.rowid DESC LIMIT ?
            """, (workspace, DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING,
                  parent, parent, selector, selector, 2 if prefix else 1)).fetchall()
            if not streams:
                raise ValueError(f"No matching recorded turn in this {scope}.")
            if len(streams) > 1:
                raise ValueError("The turn prefix matches multiple turns. Use a longer prefix.")
            stream = streams[0]
            if stream["category"] != "coding":
                from wairu.sessions.darwin_tool_receipts import read_darwin_tool_receipt_in

                return read_darwin_tool_receipt_in(connection, journal, workspace, stream["id"], sequence,
                                                   parent=parent, output=output, offset=offset, limit=limit)
            turn = CodingReceipts(journal, workspace, stream["id"], parent=stream["parent"])
            return read_tool_receipt_in(connection, turn, sequence, output=output, offset=offset, limit=limit,
                                        research_scope="session" if parent is not None else None)
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError(f"No matching recorded turn in this {scope}.") from None


def validate_tool_output_range(offset, limit):
    if type(offset) is not int or type(limit) is not int or not 0 <= offset < 2**63 or not 1 <= limit <= TOOL_OUTPUT_PAGE_MAX:
        raise ValueError(f"Use a nonnegative output offset and a limit between 1 and {TOOL_OUTPUT_PAGE_MAX:,}.")


def read_tool_receipt_in(db, turn, sequence, *, output=False, offset=0, limit=TOOL_OUTPUT_PAGE, research_scope=None):
    """Verify and project a result inside the snapshot that resolved its turn."""
    from wairu.sessions.council_research import (
        RESEARCH_RECEIPT_TOOLS,
        operator_research_batch,
    )

    validate_tool_output_range(offset, limit)
    report, step, call, result = verified_tool_result_in(db, turn, sequence)
    if call["name"] in RESEARCH_RECEIPT_TOOLS:
        scope = research_scope if (
            research_scope == "session" or research_scope and operator_research_batch(db, turn.workspace, research_scope)
        ) else None
        if reference := _research_result_reference(turn, sequence, report, step, call, result, scope):
            report["research"] = reference
    if report["executed"]:
        report.update(observed_test_output(call["name"], result))
    draft_output = None
    source = getattr(getattr(turn, "worker", None), "draft_check", None)
    if source and report["state"] == "succeeded":
        from wairu.sessions.swarm_draft_checks import draft_check_at

        if check := draft_check_at(db, turn.workspace, turn.id, step, call["id"], source, output=output):
            diagnostics = check.pop("diagnostics", {})
            report["draft_check"] = check
            draft_output = {"check": check["check"], "state": check["state"], **diagnostics}
    if output:
        report["output"] = _tool_output_page(result, offset, limit, draft_check=draft_output)
    return report


def _research_result_reference(turn, sequence, metadata, step, call, result, scope):
    from wairu.sessions.council_research import research_receipt_reference

    proof = turn.effects.get(turn.call_key(step, call["id"]), {}).get("proof")
    reference = research_receipt_reference(metadata, call, result, proof)
    if scope and reference and (
        reference["kind"] == "passage" or reference["claim_status"] in {"supported", "contested"}
    ):
        reference["council_selector"] = f"SEAT=research:{scope}/{turn.id}/{sequence}"
    return reference


def verified_tool_result_in(db, turn, sequence):
    """Resolve a result and its exact call for a native consumer inside the journal snapshot."""
    from wairu.sessions.session_redaction import redact_known_secrets

    if type(sequence) is not int or not 1 <= sequence < 2**63:
        raise ValueError("Enter a positive tool result receipt number.")
    selected = db.execute(
        "SELECT kind, body, digest FROM events WHERE stream=? AND seq=? AND kind='tool.result'", (turn.id, sequence),
    ).fetchone()
    if selected is None:
        raise ToolReceiptNotFound(f"Receipt #{sequence} is not a tool result in turn {turn.id}.")
    _event_body(selected, label="tool result")
    turn.load_in(db, through=sequence)
    matched = _tool_result_call(turn, sequence)
    if matched is None:
        raise ToolReceiptNotFound(f"Receipt #{sequence} is not a tool result in turn {turn.id}.")
    step, ordinal, call = matched
    record, result = _verified_projected_result(db, turn, step, call, sequence)
    record["tool"] = redact_known_secrets(record["tool"])
    add_tool_timings(db, turn.id, [record])
    report = {"schema": "wairu.tool.result.v1", "turn_id": turn.id, "receipt": sequence,
              "proposal_sequence": turn.step_sequences[step], "tool_call": ordinal, **record}
    return report, step, call, result


def _verified_projected_result(db, turn, step, call, sequence):
    record = _call_record(turn, step, call, live=False, ended=_ended(turn))
    linked = {turn.step_sequences[step], *record["receipts"].values()} - {sequence}
    rows = db.execute(
        "SELECT kind, body, digest FROM events WHERE stream=? AND seq IN (SELECT value FROM json_each(?))",
        (turn.id, json.dumps(sorted(linked))),
    ).fetchall()
    if len(rows) != len(linked):
        raise ValueError("A linked tool receipt is missing.")
    for event in rows:
        _event_body(event, label="linked tool")
    return record, turn.results[turn.call_key(step, call["id"])]["result"]


def verified_research_findings_in(db, turn, scope):
    """Verify research results after replaying the worker turn once."""
    selected = db.execute(
        """SELECT rowid AS position, seq, kind, body, digest FROM events
           WHERE stream=? AND kind='tool.result'
             AND json_extract(body,'$.result.tool_name') IN ('research_claim','research_read_claim')
           ORDER BY seq""",
        (turn.id,),
    ).fetchall()
    if not selected:
        return []
    turn.load_in(db, through=selected[-1]["seq"])
    calls = {}
    for step, proposal in turn.steps.items():
        for call in proposal["calls"]:
            if call["name"] in {"research_claim", "research_read_claim"}:
                if sequence := turn.result_sequences.get(turn.call_key(step, call["id"])):
                    calls[sequence] = step, call
    findings = []
    for event in selected:
        sequence = event["seq"]
        _event_body(event, label="tool result")
        if (match := calls.get(sequence)) is None:
            raise ValueError(f"Research finding receipt #{sequence} differs from its proposal.")
        step, call = match
        record, result = _verified_projected_result(db, turn, step, call, sequence)
        if reference := _research_result_reference(turn, sequence, record, step, call, result, scope):
            findings.append((event["position"], sequence, call["name"], reference))
    return findings


def _tool_result_call(turn, sequence):
    for step, proposal in turn.steps.items():
        for ordinal, call in enumerate(proposal["calls"], 1):
            if turn.result_sequences.get(turn.call_key(step, call["id"])) == sequence:
                return step, ordinal, call
    return None


def _tool_output_page(result, offset, limit, *, draft_check=None):
    from wairu.sessions.session_redaction import redact_receipt_payload

    payload = {key: result[key] for key in ("result", "error", "output_artifacts", "recovery") if key in result}
    if draft_check is not None:
        payload["draft_check"] = draft_check
    text = json.dumps(redact_receipt_payload(payload), ensure_ascii=False, indent=2, sort_keys=True)
    text = re.sub(r"[\x7f-\x9f]", lambda m: f"\\u{ord(m[0]):04x}", text)
    if offset > len(text):
        raise ValueError("The output offset exceeds the saved result display length.")
    end = min(len(text), offset + limit)
    return {"text": text[offset:end], "offset": offset, "end": end, "length": len(text), "limit": limit,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "next_offset": end if end < len(text) else None}


def format_tool_receipt(report, *, command="/tools receipt", coordinate=None):
    receipt, turn = report["receipt"], report["turn_id"]
    darwin = report.get("schema") == DARWIN_TOOL_RECEIPT
    lines = [f"Tool result receipt #{receipt} · turn {turn}",
             f"{report['tool']} · {report['state']}"]
    if darwin:
        lines[1] += " · Darwin"
        if report.get("recovered"):
            lines.append("Recovered result · Execution time unavailable")
    else:
        lines[1] += f" · proposal #{report['proposal_sequence']} · call {report['tool_call']}"
    if worker := report.get("worker"):
        lines.insert(1, f"Member {worker['member']} · origin {worker['origin']} · iteration {worker['iteration']}")
    if check := report.get("draft_check"):
        lines.extend((f"Draft check {check['check']} · {check['state']}", f"Checked draft {check['draft_commit']}"))
    for key, label in (("approval_request", "Approval request"), ("approval_decision", "Approval decision"),
                       ("effect_start", "Effect started")):
        if key in report["receipts"]:
            lines.append(f"{label} · #{report['receipts'][key]}")
    if source := report.get("approval_source"):
        lines.append(f"Approval source · {source.replace('-', ' ')}")
    for key, label in (("approval_wait_us", "Approval wait"), ("effect_to_result_us", "Effect to result")):
        if key in report:
            lines.append(f"{label} · {format_elapsed_us(report[key])}")
    if "exit_code" in report:
        lines.append("Shell · " + shell_exit_label(report))
    if ranges := report.get("source_ranges"):
        lines.append(format_source_range_summary(ranges))
    if research := report.get("research"):
        if research["kind"] == "finding":
            lines.append(f"Research finding · {research['claim_id']} · {research['claim_status'].replace('_', ' ')}")
            lines.append(f"Research job · {research['job_id']}")
        else:
            lines.append(f"Research passage · {research['snapshot_id']} · "
                         f"characters {research['text_start']} to {research['text_end']}")
        if selector := research.get("council_selector"):
            label = "Private Council" if selector.startswith("SEAT=research:session/") else "Council"
            lines.append(f"{label} · use --cite-receipt {selector}")
    lines.extend(format_test_output_rows(report))
    if error := report.get("error_code"):
        lines.append("Error · " + error.replace("_", " "))
    if report.get("numbered_output"):
        lines.append("Source · Historical numbered file read")
    if not command or (darwin and not report.get("numbered_output")):
        open_output = None
    elif coordinate is not None:
        open_output = f"{command} {coordinate} --output"
    elif command.startswith("/"):
        open_output = f"{command} {receipt} --turn {turn[:8]} --output"
    else:
        open_output = f"{command} {turn} {receipt} --output"
    if page := report.get("output"):
        lines.extend([f"Redacted output · [{page['offset']}, {page['end']}) of {page['length']} characters", page["text"]])
        if open_output and page["next_offset"] is not None:
            page_size = f" --limit {page['limit']}" if page["limit"] != TOOL_OUTPUT_PAGE else ""
            lines.append(f"Next page · {open_output} --offset {page['next_offset']}{page_size}")
    elif open_output:
        lines.append(open_output)
    return "\n".join(lines)
