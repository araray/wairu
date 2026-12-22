"""Inspect and compare coding turns at one local journal snapshot."""

import shlex
from collections import Counter
from math import ceil, fsum
from uuid import UUID

from wairu.sessions.conversation_index import (
    INTERACTIVE_DARWIN_RECORDING,
    MIXED_INTERACTIVE_TURN,
)
from wairu.sessions.journal import UninitializedJournal, format_elapsed_us
from wairu.sessions.required_check import required_check_summary
from wairu.sessions.spending import format_usd
from wairu.sessions.turn_usage import turn_usage_in

_METRICS = (
    ("journal_span_us", "Journal span", "us"),
    ("covered_wall_us", "Wall time covered once", "us"),
    ("request_wall_us", "Model request wall time", "us"),
    ("approval_wall_us", "Approval wait wall time", "us"),
    ("tool_wall_us", "Tool effect wall time", "us"),
    ("first_text_p50_ns", "First streamed text p50", "ns"),
    ("first_text_p95_ns", "First streamed text p95", "ns"),
    ("native_first_content_p50_ns", "First native decision payload p50", "ns"),
    ("native_first_content_p95_ns", "First native decision payload p95", "ns"),
    ("provider_input_tokens", "Provider input tokens", "tokens"),
    ("peak_provider_input_tokens", "Peak input per request", "tokens"),
    ("provider_output_tokens", "Provider output tokens", "tokens"),
    ("provider_total_tokens", "Provider total tokens", "tokens"),
    ("provider_cache_read_tokens", "Provider cache-read tokens", "tokens"),
    ("provider_reasoning_tokens", "Provider reasoning tokens", "tokens"),
    ("reported_fees_usd", "Provider-reported fees", "usd"),
    ("ledger_settled_nano_usd", "Ledger settled", "nano_usd"),
    ("ledger_held_nano_usd", "Ledger held", "nano_usd"),
)

_CLOSED_MIXED_TURNS = f"""
    FROM streams s
    JOIN events opening ON opening.stream=s.id AND opening.seq=1
    JOIN events closing ON closing.stream=s.id AND closing.kind=
        CASE WHEN s.category='{INTERACTIVE_DARWIN_RECORDING}' THEN 'darwin.completed' ELSE 'turn.closed' END
    WHERE s.workspace=? AND s.parent=? AND {MIXED_INTERACTIVE_TURN}
"""
TURN_HISTORY_MAX = 20


def _history_anchor(before, limit):
    if type(limit) is not int or not 1 <= limit <= TURN_HISTORY_MAX:
        raise ValueError(f"Turn history limit must be between 1 and {TURN_HISTORY_MAX}.")
    try:
        return UUID(before).hex if before is not None else None
    except (AttributeError, TypeError, ValueError):
        raise ValueError("Enter a complete recorded turn ID after --before.") from None


def _closed_page_in(db, workspace, parent, anchor, limit):
    query = f"SELECT s.id, s.category, closing.rowid AS position {_CLOSED_MIXED_TURNS}"
    position = None
    if anchor is not None:
        row = db.execute(f"{query} AND s.id=?", (workspace, parent, anchor)).fetchone()
        if row is None:
            raise ValueError("The history cursor must be a closed turn from this conversation.")
        position = row["position"]
    rows = db.execute(
        f"{query} AND (? IS NULL OR closing.rowid < ?) ORDER BY closing.rowid DESC LIMIT ?",
        (workspace, parent, position, position, limit + 1),
    ).fetchall()
    return rows[:limit], rows[limit - 1]["id"] if len(rows) > limit else None


def read_turn_usage_history(journal, workspace, parent, *, limit=8, before=None):
    """Page through closed interactive turns without opening a model session."""
    anchor = _history_anchor(before, limit)
    turns = []
    next_before = None
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            page, next_before = _closed_page_in(db, workspace, parent, anchor, limit)
            for row in page:
                turn_id = row["id"]
                try:
                    observation = _turn_observation_in(db, journal, workspace, parent, turn_id)
                    if observation is None or not observation["closed"]:
                        raise ValueError("Missing verified closed turn")
                    turns.append(observation)
                except (ValueError, KeyError, TypeError, OSError):
                    turns.append({"turn_id": turn_id, "unavailable": True})
    except (FileNotFoundError, UninitializedJournal):
        if anchor is not None:
            raise ValueError("The history cursor must be a closed turn from this conversation.") from None
    return {"schema": "wairu.turn.usage-history.v1", "turns": turns, "next_before": next_before}


def read_tool_profile(journal, workspace, parent, *, tool=None, limit=TURN_HISTORY_MAX, before=None):
    """Profile recorded tool activity across one page of closed interactive turns."""
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_tool_receipts import darwin_tool_calls_in
    from wairu.sessions.session_redaction import redact_known_secrets
    from wairu.sessions.tool_inventory_receipts import approval_activity, recorded_tool_calls_in

    anchor = _history_anchor(before, limit)
    if tool is not None and (not isinstance(tool, str) or not 1 <= len(tool) <= 160 or not tool.isprintable()):
        raise ValueError("Choose a recorded tool name.")
    page, unavailable, rejected_groups = [], [], 0
    groups = {}
    next_before = None
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            page, next_before = _closed_page_in(db, workspace, parent, anchor, limit)
            for row in page:
                turn_id = row["id"]
                try:
                    if row["category"] == INTERACTIVE_DARWIN_RECORDING:
                        _, calls = darwin_tool_calls_in(db, journal, workspace, turn_id, parent=parent, closed=True)
                    else:
                        turn = CodingReceipts(journal, workspace, turn_id, parent=parent)
                        turn.load_in(db)
                        if turn.closed is None:
                            raise ValueError("Missing closed turn")
                        calls = recorded_tool_calls_in(db, turn)
                        rejected_groups += sum("tool_rejection" in step for step in turn.steps.values())
                except (ValueError, KeyError, TypeError, OSError):
                    unavailable.append(turn_id)
                    continue
                for call in calls:
                    name = redact_known_secrets(call["tool"])
                    if tool is None or name == tool:
                        groups.setdefault(name, []).append((turn_id, call))
    except (FileNotFoundError, UninitializedJournal):
        if anchor is not None:
            raise ValueError("The history cursor must be a closed turn from this conversation.") from None
    tools = []
    for name, calls in groups.items():
        outputs = [(turn_id, call["receipts"]["result"]) for turn_id, call in calls if call.get("numbered_output")]
        latest_output = None
        if outputs:
            newest_turn = outputs[0][0]
            latest_output = {"turn_id": newest_turn, "receipt": max(seq for turn, seq in outputs if turn == newest_turn)}
        tools.append({
            "tool": name, "calls": len(calls),
            "outcomes": dict(Counter(call["state"] for _, call in calls)),
            "approval_wait": _tool_timing(calls, "approval_wait_us", "approval_request", "approval_decision"),
            "effect_to_result": _tool_timing(calls, "effect_to_result_us", "effect_start", "result"),
            **({"latest_numbered_output": latest_output} if latest_output else {}),
            **({"approvals": approvals} if (approvals := approval_activity(call for _, call in calls)) else {}),
        })
    tools.sort(key=lambda row: (-(row["effect_to_result"]["sum_us"] or 0), -row["calls"], row["tool"]))
    engines = Counter("darwin" if row["category"] == INTERACTIVE_DARWIN_RECORDING else "lite" for row in page)
    return {
        "schema": "wairu.session.tool-profile.v1", "conversation": parent,
        "turns": [row["id"] for row in page], "turns_by_engine": dict(engines),
        "unavailable_turns": unavailable, "rejected_groups": rejected_groups,
        "tools": tools, "next_before": next_before,
    }


def _tool_timing(calls, key, start, end):
    samples = []
    paired = open_count = 0
    for turn_id, call in calls:
        receipts = call["receipts"]
        if start not in receipts:
            continue
        if end not in receipts:
            open_count += 1
            continue
        paired += 1
        if key in call:
            samples.append((call[key], turn_id, receipts[end]))
    samples.sort()
    values = [elapsed for elapsed, _, _ in samples]
    count = len(values)
    result = {
        "paired": paired, "open": open_count, "measured": count,
        "p50_us": values[ceil(count * .50) - 1] if count else None,
        "p95_us": values[ceil(count * .95) - 1] if count else None,
        "sum_us": sum(values) if count else None,
    }
    if count:
        elapsed, turn_id, sequence = samples[-1]
        result["slowest"] = {"elapsed_us": elapsed, "turn_id": turn_id, "receipt": sequence}
    return result


def tool_profile_rows(report, *, tool=None, limit=TURN_HISTORY_MAX):
    from wairu.sessions.tool_inventory_receipts import approval_activity_rows

    row_count = len(report["turns"])
    engines = report.get("turns_by_engine", {})
    label = "Lite"
    if engines.get("darwin"):
        label = "Lite and Darwin" if engines.get("lite") else "Darwin"
    rows = [("Scope", f"{row_count:,} closed {label} {'turn' if row_count == 1 else 'turns'} in this conversation")]
    if count := len(report["unavailable_turns"]):
        rows.append(("Unreadable turns", f"{count:,}"))
    if rejected := report["rejected_groups"]:
        rows.append(("Rejected tool groups", f"{rejected:,}"))
    for summary in report["tools"]:
        counts = " · ".join(f"{count:,} {state}" for state, count in sorted(summary["outcomes"].items()))
        count = summary["calls"]
        rows.append((summary["tool"], f"{count:,} {'call' if count == 1 else 'calls'} · {counts}"))
        if source := summary.get("latest_numbered_output"):
            rows.append(("Saved file read", f"/tools receipt {source['receipt']} --turn {source['turn_id']} --output"))
        for key, label in (("effect_to_result", "Effect to result"), ("approval_wait", "Approval wait")):
            timing = summary[key]
            if not (timing["paired"] or timing["open"]):
                continue
            details = [f"{timing['measured']:,}/{timing['paired']:,} measured"]
            if timing["open"]:
                details.append(f"{timing['open']:,} without an end receipt")
            if timing["measured"]:
                details.extend([
                    f"p50 {format_elapsed_us(timing['p50_us'])}", f"p95 {format_elapsed_us(timing['p95_us'])}",
                    f"{format_elapsed_us(timing['sum_us'])} summed",
                ])
            rows.append((label, " · ".join(details)))
            if key == "effect_to_result" and (slowest := timing.get("slowest")):
                rows.append(("Slowest call", f"{format_elapsed_us(slowest['elapsed_us'])} · "
                             f"/tools receipt {slowest['receipt']} --turn {slowest['turn_id']}"))
        rows.extend(approval_activity_rows(summary.get("approvals", {})))
    if not report["tools"]:
        rows.append(("Tool activity", "No matching calls in the selected turns"))
    if cursor := report["next_before"]:
        name = f" {shlex.quote(tool)}" if tool else ""
        rows.append(("Older turns", f"/status tools{name} --limit {limit} --before {cursor}"))
    return rows


def read_turn_comparison(journal, workspace, turn_ids=(), *, parent=None):
    """Read an exact pair or the newest two closed turns of one conversation."""
    if turn_ids:
        if len(turn_ids) != 2:
            raise ValueError("Choose two recorded turn IDs.")
        try:
            turn_ids = tuple(UUID(value).hex for value in turn_ids)
        except ValueError:
            raise ValueError("Enter two complete recorded turn IDs.") from None
        if turn_ids[0] == turn_ids[1]:
            raise ValueError("Choose two different recorded turns.")
    elif not parent:
        raise ValueError("Choose two recorded turns in this workspace.")
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if not turn_ids:
                recent, _ = _closed_page_in(db, workspace, parent, None, 2)
                if len(recent) < 2:
                    raise ValueError("This conversation needs two closed recorded turns for comparison.")
                turn_ids = tuple(row["id"] for row in reversed(recent))
            reports = [_turn_observation_in(db, journal, workspace, parent, ident) for ident in turn_ids]
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded turns in this workspace.") from None
    if any(report is None for report in reports):
        scope = "conversation" if parent else "workspace"
        raise ValueError(f"Both recorded turns must belong to this {scope}.")
    left, right = reports
    deltas = {}
    if left["closed"] and right["closed"]:
        for key, before in left["metrics"].items():
            after = right["metrics"][key]
            if (before["possible"] or after["possible"]) and all(
                sample["value"] is not None and sample["measured"] == sample["possible"] for sample in (before, after)
            ):
                deltas[key] = after["value"] - before["value"]
    return {"schema": "wairu.turn.usage-comparison.v1", "left": left, "right": right, "deltas": deltas}


def _sample(value, measured, possible):
    return {"value": value, "measured": measured, "possible": possible}


def _total(fields, key, possible, *, reduce=sum):
    values = [row[key] for row in fields if key in row]
    return _sample(reduce(values) if values else None, len(values), possible)


def _turn_observation_in(db, journal, workspace, parent, turn_id):
    if report := turn_usage_in(db, journal, workspace, parent, turn_id):
        return turn_usage_observation(report)
    return _darwin_observation_in(db, journal, workspace, parent, turn_id)


def _token_samples(reported, usage, possible):
    totals = []
    for row in reported:
        if "total_tokens" in row:
            totals.append(row["total_tokens"])
        elif "prompt_tokens" in row and "completion_tokens" in row:
            totals.append(row["prompt_tokens"] + row["completion_tokens"])
    return {
        "provider_input_tokens": _total(reported, "prompt_tokens", possible),
        "peak_provider_input_tokens": _total(reported, "prompt_tokens", possible, reduce=max),
        "provider_output_tokens": _total(reported, "completion_tokens", possible),
        "provider_total_tokens": _sample(sum(totals) if totals else None, len(totals), possible),
        "provider_cache_read_tokens": _total(reported, "cached_tokens", possible),
        "provider_reasoning_tokens": _total(reported, "reasoning_tokens", possible),
        "reported_fees_usd": _total(usage, "reported_cost_usd", possible, reduce=fsum),
    }


def _spending_samples(spending):
    metrics = {}
    for field in ("settled", "held"):
        value = (spending or {}).get(field)
        metrics[f"ledger_{field}_nano_usd"] = _sample(value, int(value is not None), 1)
    return metrics


def _wall_sample(row):
    total = row["measured"] + row["unmeasured"] + row["open"]
    return _sample(row["wall_us"] if total else 0, row["measured"], total)


def _wall_metrics(wall):
    categories = wall["categories"]
    measured = sum(row["measured"] for row in categories.values())
    possible = measured + sum(row["unmeasured"] + row["open"] for row in categories.values())
    return {
        "covered_wall_us": _sample(wall["covered_us"], measured, possible),
        "request_wall_us": _wall_sample(categories["model_request"]),
        "approval_wall_us": _wall_sample(categories["approval_wait"]),
        "tool_wall_us": _wall_sample(categories["effect_to_result"]),
    }


def _darwin_observation_in(db, journal, workspace, parent, turn_id):
    from wairu.sessions.darwin_attempts import attempt_has_token_counts
    from wairu.sessions.darwin_native_timing import native_stream_summary
    from wairu.sessions.darwin_parent_spending import parent_usage_in
    from wairu.sessions.darwin_recording import load_darwin_turn_in
    from wairu.sessions.darwin_turn_usage import (
        DarwinTurnTiming,
        darwin_request_counts,
        dispatched_darwin_attempts,
    )
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute

    timing = DarwinTurnTiming()
    turn = load_darwin_turn_in(db, journal, workspace, turn_id, parent=parent, on_receipt=timing.observe)
    if turn is None:
        return None
    attempts = dispatched_darwin_attempts(turn)
    requests = darwin_request_counts(turn, attempts)
    sources = Counter("provider-reported" if attempt_has_token_counts(row) else "unavailable"
                      for row in attempts.values())
    routes = Counter((row.get("configured_instance") or row.get("provider", ""), row["model"])
                     for row in attempts.values() if row.get("model"))
    metrics = {key: _sample(None, 0, 0) for key, _, _ in _METRICS}
    clock = timing.report(turn, attempts)
    span = clock["journal_span_us"]
    spending, _ = parent_usage_in(db, turn, ())
    metrics.update(
        journal_span_us=_sample(span, int(span is not None), 1),
        **_wall_metrics(clock["wall_timing"]),
        **_token_samples(attempts.values(), attempts.values(), len(attempts)),
        **_spending_samples(spending),
    )
    if streams := native_stream_summary(turn.native_stream_timings.values()):
        first = streams["first_content"]
        for percentile in ("p50", "p95"):
            key = f"{percentile}_ns"
            metrics[f"native_first_content_{key}"] = _sample(first[key], first["measured"], streams["streams"])
    route = FlyDarwinRoute.from_extra(turn.opening)
    check = (turn.completed or {}).get("required_check")
    verification = {key: check[key] for key in ("status", "exit_code", "test_summary_conflicts", "test_pipeline_runner")
                    if key in check} if check else None
    return {
        "turn_id": turn_id, "engine": "darwin", "through_seq": turn.writer.tail,
        "phase": "abandoned" if turn.abandoned else ("open" if turn.pending else "completed"),
        "closed": turn.completed is not None,
        "recorded_route": {"provider": route.provider, "model": route.model} if route else None,
        "serving_routes": [{"instance": instance or None, "model": model, "reported_model": None, "steps": count}
                           for (instance, model), count in sorted(routes.items())],
        "model_requests": dict(requests), "usage_sources": dict(sources),
        "tool_outcomes": dict(Counter(effect["state"] for effect in turn.native_effects.values())), "metrics": metrics,
        "verification": verification if verification and "status" in verification else None,
        "tool_stop": None, "output_truncated": False, "budget_id": (spending or {}).get("budget_id"),
    }


def turn_usage_observation(report):
    """Summarize one usage snapshot with the coverage of every measured total."""
    steps = report["steps"]
    requests = report["model_requests"]
    gap = sum(count for state, count in requests.items() if state not in ("settled", "not sent"))
    possible = len(steps) + gap
    usage = [row["fields"] for row in steps if "fields" in row]
    reported = [row["fields"] for row in steps if row.get("source") == "provider-reported"]
    sources = Counter(step.get("source", "unavailable") for step in steps)
    routes = Counter((row.get("configured_instance") or row.get("provider", ""), row["model"], row.get("reported_model", ""))
                     for row in usage if row.get("model"))
    span, wall, first = report["journal_span_us"], report["wall_timing"], report["first_stream_text_timing"]
    metrics = {
        "journal_span_us": _sample(span, int(span is not None), 1),
        **_wall_metrics(wall),
        "first_text_p50_ns": _sample(first["p50_ns"], first["measured"], first["requests"]),
        "first_text_p95_ns": _sample(first["p95_ns"], first["measured"], first["requests"]),
        "native_first_content_p50_ns": _sample(None, 0, 0),
        "native_first_content_p95_ns": _sample(None, 0, 0),
        **_token_samples(reported, usage, possible),
        **_spending_samples(report["spending"]),
    }
    return {
        "turn_id": report["turn_id"], "engine": "lite", "through_seq": report["through_seq"], "phase": report["phase"],
        "closed": report["closed"], "recorded_route": report["recorded_route"],
        "serving_routes": [{"instance": instance or None, "model": model, "reported_model": actual or None, "steps": count}
                           for (instance, model, actual), count in sorted(routes.items())],
        "model_requests": dict(requests), "usage_sources": dict(sources),
        "tool_outcomes": report["tool_activity"]["outcomes"], "metrics": metrics,
        "verification": report.get("required_check"), "tool_stop": report["tool_stop"],
        "output_truncated": report["output_truncated"], "budget_id": report["budget_id"],
    }


def _format_value(value, unit):
    if unit in ("us", "ns"):
        return format_elapsed_us(value // 1_000 if unit == "ns" else value)
    if unit == "nano_usd":
        return format_usd(value)
    if unit == "usd":
        return f"${value:.6f}"
    return f"{value:,}"


def _format_sample(sample, unit):
    value = sample["value"]
    detail = _format_value(value, unit) if value is not None else "unavailable"
    if sample["possible"]:
        detail += f" ({sample['measured']}/{sample['possible']})"
    return detail


def _format_counts(counts):
    return " · ".join(f"{count:,} {state}" for state, count in sorted(counts.items())) or "0 recorded"


def turn_usage_history_rows(report):
    from wairu.sessions.turn_recovery import recorded_route_row

    rows = [("Turn history", "Newest closed turns first · coverage shown as measured/possible")]
    if not report["turns"]:
        return [("Turn history", "No closed recorded turns in this conversation")]
    columns = (
        ("journal_span_us", "elapsed", "us"),
        ("approval_wall_us", "approvals", "us"),
        ("tool_wall_us", "tool effects", "us"),
        ("provider_input_tokens", "input", "tokens"),
        ("provider_output_tokens", "output", "tokens"),
        ("provider_total_tokens", "total", "tokens"),
        ("reported_fees_usd", "provider fees", "usd"),
        ("ledger_settled_nano_usd", "ledger settled", "nano_usd"),
    )
    for turn in report["turns"]:
        ident = turn["turn_id"]
        if turn.get("unavailable"):
            rows.append((ident, "Receipts unavailable"))
            continue
        route = turn["recorded_route"]
        details = ["Darwin" if turn["engine"] == "darwin" else "Lite",
                   recorded_route_row(route)[1] if route else "Route unavailable", turn["phase"]]
        for key, label, unit in columns:
            sample = turn["metrics"][key]
            if key == "ledger_settled_nano_usd" and turn["budget_id"] is None:
                continue
            if key in ("approval_wall_us", "tool_wall_us") and not sample["possible"]:
                continue
            details.append(f"{label} {_format_sample(sample, unit)}")
        rows.append((ident, " · ".join(details)))
    if cursor := report["next_before"]:
        rows.append(("Older turns", f"/usage history --before {cursor}"))
    return rows


def turn_comparison_rows(report):
    from wairu.sessions.turn_recovery import recorded_route_row

    left, right = report["left"], report["right"]
    rows = []
    for side, turn in (("Left", left), ("Right", right)):
        engine = "Darwin" if turn["engine"] == "darwin" else "Lite"
        rows.append((f"{side} turn", f"{turn['turn_id']} · {engine} · #{turn['through_seq']} · {turn['phase']}"))
        if route := turn["recorded_route"]:
            _, label = recorded_route_row(route)
            rows.append((f"{side} recorded route", label))
        if routes := turn["serving_routes"]:
            labels = []
            for route in routes:
                label = f"{route['instance']}:{route['model']}" if route["instance"] else route["model"]
                if route["reported_model"] and route["reported_model"] != route["model"]:
                    label += f" ({route['reported_model']})"
                count = route["steps"]
                unit = "request" if turn["engine"] == "darwin" else "step"
                labels.append(f"{label} ({count} {unit}{'s' if count != 1 else ''})")
            rows.append((f"{side} serving routes", " · ".join(labels)))
        rows.append((f"{side} model requests", _format_counts(turn["model_requests"])))
        rows.append((f"{side} usage sources", _format_counts(turn["usage_sources"])))
        if turn["tool_outcomes"]:
            rows.append((f"{side} tools", _format_counts(turn["tool_outcomes"])))
        if check := turn["verification"]:
            rows.append((f"{side} required shell check", required_check_summary(check)))
        if turn["tool_stop"]:
            rows.append((f"{side} tool stop", turn["tool_stop"].replace("_", " ")))
        if turn["output_truncated"]:
            rows.append((f"{side} answer", "Output truncated"))
    rows.append(("Measurements", "Left → Right · measured/possible · change when both are covered"))
    for key, label, unit in _METRICS:
        before, after = left["metrics"][key], right["metrics"][key]
        if before["value"] is None and after["value"] is None and not before["possible"] and not after["possible"]:
            continue
        if key in ("approval_wall_us", "tool_wall_us") and not before["possible"] and not after["possible"]:
            continue
        if key.startswith("ledger_") and not (left["budget_id"] or right["budget_id"]):
            continue
        line = f"{_format_sample(before, unit)} → {_format_sample(after, unit)}"
        if (delta := report["deltas"].get(key)) is not None:
            sign = "+" if delta >= 0 else "-"
            line += f" · {sign}{_format_value(abs(delta), unit)}"
        rows.append((label, line))
    return rows
