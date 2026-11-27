"""Inspect and compare coding turns at one local journal snapshot."""

from collections import Counter
from math import fsum
from uuid import UUID

from wairu.sessions.conversation_index import INTERACTIVE_TURN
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
    ("provider_input_tokens", "Provider input tokens", "tokens"),
    ("peak_provider_input_tokens", "Peak input per request", "tokens"),
    ("provider_output_tokens", "Provider output tokens", "tokens"),
    ("provider_cache_read_tokens", "Provider cache-read tokens", "tokens"),
    ("reported_fees_usd", "Provider-reported fees", "usd"),
    ("ledger_settled_nano_usd", "Ledger settled", "nano_usd"),
    ("ledger_held_nano_usd", "Ledger held", "nano_usd"),
)

_CLOSED_TURNS = f"""
    FROM streams s
    JOIN events opening ON opening.stream=s.id AND opening.seq=1
    JOIN events closing ON closing.stream=s.id AND closing.kind='turn.closed'
    WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
"""


def read_turn_usage_history(journal, workspace, parent, *, limit=8, before=None):
    """Page through closed interactive turns without opening a model session."""
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Turn history limit must be between 1 and 20.")
    try:
        anchor = UUID(before).hex if before is not None else None
    except ValueError:
        raise ValueError("Enter a complete recorded turn ID after --before.") from None

    turns = []
    next_before = None
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            query = f"SELECT s.id, closing.rowid AS position {_CLOSED_TURNS}"
            position = None
            if anchor is not None:
                row = db.execute(f"{query} AND s.id=?", (workspace, parent, anchor)).fetchone()
                if row is None:
                    raise ValueError("The history cursor must be a closed turn from this conversation.")
                position = row["position"]
            ids = db.execute(
                f"{query} AND (? IS NULL OR closing.rowid < ?) ORDER BY closing.rowid DESC LIMIT ?",
                (workspace, parent, position, position, limit + 1),
            ).fetchall()
            for row in ids[:limit]:
                try:
                    report = turn_usage_in(db, journal, workspace, parent, row["id"])
                    if report is None or not report["closed"]:
                        raise ValueError("Missing verified closed turn")
                    turns.append(_observation(report))
                except (ValueError, KeyError, TypeError, OSError):
                    turns.append({"turn_id": row["id"], "unavailable": True})
            if len(ids) > limit:
                next_before = ids[limit - 1]["id"]
    except (FileNotFoundError, UninitializedJournal):
        if anchor is not None:
            raise ValueError("The history cursor must be a closed turn from this conversation.") from None
    return {"schema": "wairu.turn.usage-history.v1", "turns": turns, "next_before": next_before}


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
                recent = db.execute(f"""
                    SELECT s.id {_CLOSED_TURNS}
                    ORDER BY closing.rowid DESC LIMIT 2
                """, (workspace, parent)).fetchall()
                if len(recent) < 2:
                    raise ValueError("This conversation needs two closed recorded turns for comparison.")
                turn_ids = (recent[1]["id"], recent[0]["id"])
            reports = [turn_usage_in(db, journal, workspace, parent, ident) for ident in turn_ids]
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded turns in this workspace.") from None
    if any(report is None for report in reports):
        scope = "conversation" if parent else "workspace"
        raise ValueError(f"Both recorded turns must belong to this {scope}.")
    left, right = [_observation(report) for report in reports]
    deltas = {}
    if left["closed"] and right["closed"]:
        for key, before in left["metrics"].items():
            after = right["metrics"][key]
            if all(sample["value"] is not None and sample["measured"] == sample["possible"] for sample in (before, after)):
                deltas[key] = after["value"] - before["value"]
    return {"schema": "wairu.turn.usage-comparison.v1", "left": left, "right": right, "deltas": deltas}


def _sample(value, measured, possible):
    return {"value": value, "measured": measured, "possible": possible}


def _total(fields, key, possible, *, reduce=sum):
    values = [row[key] for row in fields if key in row]
    return _sample(reduce(values) if values else None, len(values), possible)


def _observation(report):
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
    categories = wall["categories"]
    measured = sum(category["measured"] for category in categories.values())
    full = measured + sum(category["unmeasured"] + category["open"] for category in categories.values())
    metrics = {
        "journal_span_us": _sample(span, int(span is not None), 1),
        "covered_wall_us": _sample(wall["covered_us"], measured, full),
        "first_text_p50_ns": _sample(first["p50_ns"], first["measured"], first["requests"]),
        "first_text_p95_ns": _sample(first["p95_ns"], first["measured"], first["requests"]),
        "provider_input_tokens": _total(reported, "prompt_tokens", possible),
        "peak_provider_input_tokens": _total(reported, "prompt_tokens", possible, reduce=max),
        "provider_output_tokens": _total(reported, "completion_tokens", possible),
        "provider_cache_read_tokens": _total(reported, "cached_tokens", possible),
        "reported_fees_usd": _total(usage, "reported_cost_usd", possible, reduce=fsum),
    }
    for field, category in (("request_wall_us", "model_request"), ("approval_wall_us", "approval_wait"),
                            ("tool_wall_us", "effect_to_result")):
        row = categories[category]
        total = row["measured"] + row["unmeasured"] + row["open"]
        metrics[field] = _sample(row["wall_us"] if total else 0, row["measured"], total)
    spending = report["spending"]
    for field in ("settled", "held"):
        value = spending[field] if spending is not None else None
        metrics[f"ledger_{field}_nano_usd"] = _sample(value, int(value is not None), 1)
    return {
        "turn_id": report["turn_id"], "through_seq": report["through_seq"], "phase": report["phase"],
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
        ("provider_input_tokens", "input", "tokens"),
        ("provider_output_tokens", "output", "tokens"),
        ("reported_fees_usd", "provider fees", "usd"),
        ("ledger_settled_nano_usd", "ledger settled", "nano_usd"),
    )
    for turn in report["turns"]:
        ident = turn["turn_id"]
        if turn.get("unavailable"):
            rows.append((ident, "Receipts unavailable"))
            continue
        route = turn["recorded_route"]
        details = [recorded_route_row(route)[1] if route else "Route unavailable", turn["phase"]]
        for key, label, unit in columns:
            sample = turn["metrics"][key]
            if key == "ledger_settled_nano_usd" and turn["budget_id"] is None:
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
        rows.append((f"{side} turn", f"{turn['turn_id']} · #{turn['through_seq']} · {turn['phase']}"))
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
                labels.append(f"{label} ({count} {'step' if count == 1 else 'steps'})")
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
