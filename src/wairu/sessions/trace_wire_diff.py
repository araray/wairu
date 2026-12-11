"""Inspect and compare explicitly selected, completely retained wire requests."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from itertools import islice
from pathlib import Path

from wairu.sessions.trace_bodies import _load_http_body
from wairu.sessions.trace_context import PUBLIC_TOOLS
from wairu.sessions.trace_http import MAX_EXCHANGES

_ROW_LIMIT = 512
_CHANGE_LIMIT = 24
_ROLES = {"system", "developer", "user", "assistant", "tool"}
_TOOL_BLOCKS = {
    "function_call": ("declaration", "call_id"), "function_call_output": ("result", "call_id"),
    "tool_use": ("declaration", "id"), "tool_result": ("result", "tool_use_id"),
}
_FIELDS = frozenset({
    "messages", "input", "system", "instructions", "model", "tools", "tool_choice", "parallel_tool_calls",
    "stream", "stream_options", "max_tokens", "max_completion_tokens", "max_output_tokens", "temperature",
    "top_p", "stop", "reasoning", "reasoning_effort", "thinking", "response_format", "text", "truncation",
    "previous_response_id", "store",
})
_RECEIPT_FIELDS = ("attempt", "exchange", "state", "retained", "observed", "gap")
WIRE_DIFF_USAGE = "Use trace wire-diff FILE ATTEMPT.EXCHANGE ATTEMPT.EXCHANGE [--against OTHER_FILE]."
WIRE_TOOLS_USAGE = "Use trace wire-tools FILE ATTEMPT.EXCHANGE."


def _selector(text, usage=WIRE_DIFF_USAGE):
    attempt, dot, exchange = text.rpartition(".")
    if not (dot and attempt and len(exchange) <= 2 and exchange.isascii() and exchange.isdecimal()
            and 1 <= int(exchange) <= MAX_EXCHANGES):
        raise ValueError(usage)
    return attempt, int(exchange)


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate request fields")
    return result


def _non_json(value):
    raise ValueError("Non-JSON number")


def _request(data):
    body = json.loads(data, object_pairs_hook=_unique_object, parse_float=Decimal, parse_int=Decimal,
                      parse_constant=_non_json)
    if not isinstance(body, dict):
        return None
    if "messages" in body and isinstance(body["messages"], list) and "input" not in body:
        return body, "messages", body["messages"]
    if "messages" not in body and isinstance(content := body.get("input"), (str, list)):
        return body, "input", [content] if isinstance(content, str) else content
    return None


def _value_key(value):
    # Keep JSON types distinct and object order insignificant. Decimal preserves
    # number precision without interpreting strings such as tool arguments.
    if isinstance(value, dict):
        return "object", tuple((name, _value_key(item)) for name, item in sorted(value.items()))
    if isinstance(value, list):
        return "array", tuple(map(_value_key, value))
    return type(value), value


def _message_label(item):
    if isinstance(item, str):
        return "text_input"
    if isinstance(item, dict):
        if isinstance(role := item.get("role"), str) and role in _ROLES:
            return role
        if isinstance(kind := item.get("type"), str) and kind in _TOOL_BLOCKS:
            return kind
    return "other"


def _tool_label(item):
    if isinstance(name := _tool_name(item), str):
        return name if name in PUBLIC_TOOLS else "custom_tool"
    return "other"


def _tool_name(item):
    if isinstance(item, dict):
        function = item.get("function")
        return (function if isinstance(function, dict) else item).get("name")
    return None


def _ranges(before, after, label):
    report = {"before": len(before), "after": len(after)}
    if max(len(before), len(after)) > _ROW_LIMIT:
        return {**report, "state": "row_limit"}
    tokens = {}
    left, right = ([tokens.setdefault(_value_key(row), len(tokens)) for row in rows] for rows in (before, after))
    changes, unchanged = [], 0
    for opcode, first, last, start, end in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if opcode == "equal":
            unchanged += last - first
        else:
            changes.append({"kind": opcode, "before": [first + 1, last] if last > first else None,
                            "after": [start + 1, end] if end > start else None,
                            "before_labels": dict(Counter(map(label, before[first:last]))),
                            "after_labels": dict(Counter(map(label, after[start:end])))})
    return {**report, "state": "compared", "unchanged": unchanged,
            "changes": changes[:_CHANGE_LIMIT], "omitted_changes": max(0, len(changes) - _CHANGE_LIMIT)}


def _tool_markers(messages):
    for message, row in enumerate(messages, 1):
        if not isinstance(row, dict):
            continue
        if row.get("role") == "tool":
            yield "result", row.get("tool_call_id"), row, {"message": message}
        if isinstance(calls := row.get("tool_calls"), list):
            for index, call in enumerate(calls, 1):
                if isinstance(call, dict):
                    yield "declaration", call.get("id"), call, {"message": message, "tool_calls": index}
        if isinstance(kind := row.get("type"), str) and kind in _TOOL_BLOCKS:
            role, key = _TOOL_BLOCKS[kind]
            yield role, row.get(key), row, {"message": message}
        if isinstance(content := row.get("content"), list):
            for index, block in enumerate(content, 1):
                if isinstance(block, dict) and isinstance(kind := block.get("type"), str) and kind in _TOOL_BLOCKS:
                    role, key = _TOOL_BLOCKS[kind]
                    yield role, block.get(key), block, {"message": message, "content": index}


def _pair_state(calls, replies):
    if len(calls) > 1 or len(replies) > 1:
        return "ambiguous"
    if not calls:
        return "missing_call"
    if not replies:
        return "missing_result"
    return "paired" if calls[0][0] < replies[0][0] else "out_of_order"


def _tool_pairs(messages):
    declarations, results = defaultdict(list), defaultdict(list)
    for ordinal, (kind, identifier, value, _) in enumerate(_tool_markers(messages)):
        if isinstance(identifier, str) and identifier:
            target = declarations if kind == "declaration" else results
            target[identifier].append((ordinal, value))

    pairs, ambiguous, reversed_order = {}, 0, 0
    for identifier in declarations.keys() | results.keys():
        calls, replies = declarations.get(identifier, ()), results.get(identifier, ())
        match _pair_state(calls, replies):
            case "ambiguous":
                ambiguous += 1
            case "paired":
                pairs[identifier] = _value_key(calls[0][1]), _value_key(replies[0][1])
            case "out_of_order":
                reversed_order += 1
    return pairs, {"declarations": sum(map(len, declarations.values())), "results": sum(map(len, results.values())),
                   "pairs": len(pairs), "ambiguous_ids": ambiguous, "out_of_order": reversed_order}


def _compare_pairs(before, after):
    if max(len(before), len(after)) > _ROW_LIMIT:
        return {"state": "row_limit"}
    left, before_counts = _tool_pairs(before)
    right, after_counts = _tool_pairs(after)
    common = left.keys() & right.keys()
    return {"state": "compared", "before": before_counts, "after": after_counts,
            "common_pairs": len(common), "removed_pairs": len(left.keys() - right.keys()),
            "added_pairs": len(right.keys() - left.keys()),
            "unchanged_declarations": sum(left[key][0] == right[key][0] for key in common),
            "unchanged_results": sum(left[key][1] == right[key][1] for key in common)}


def _compare_structure(before, after):
    left, left_field, left_rows = before
    right, right_field, right_rows = after
    differences = {"added": right.keys() - left.keys(), "removed": left.keys() - right.keys(),
                   "changed": {field for field in left.keys() & right.keys() if _value_key(left[field]) != _value_key(right[field])}}
    left_tools, right_tools = left.get("tools", []), right.get("tools", [])
    return {
        "json_equal": not any(differences.values()),
        "fields": {change: {"known": sorted(fields & _FIELDS), "other": len(fields - _FIELDS)}
                   for change, fields in differences.items()},
        "messages": {"before_field": left_field, "after_field": right_field,
                     **_ranges(left_rows, right_rows, _message_label)},
        "tools": (_ranges(left_tools, right_tools, _tool_label)
                  if isinstance(left_tools, list) and isinstance(right_tools, list) else {"state": "unrecognized_format"}),
        "tool_pairs": _compare_pairs(left_rows, right_rows),
    }


def inspect_wire_diff(path: Path, left: str, right: str, *, against: Path | None = None):
    left_attempt, left_exchange = _selector(left)
    right_attempt, right_exchange = _selector(right)
    before, left_bytes = _load_http_body(path, left_attempt, left_exchange, "request", include_run=True)
    same_run = before["run"] if against is None else None
    after, right_bytes = _load_http_body(against or path, right_attempt, right_exchange, "request", expected_run=same_run)
    sides = {side: {key: receipt[key] for key in _RECEIPT_FIELDS if key in receipt}
             for side, receipt in (("before", before), ("after", after))}
    report = {"schema": "wairu.trace.wire-diff.v1", **sides}

    def unavailable():
        for side, receipt in (("before", before), ("after", after)):
            if time.time() >= receipt["expires_at"]:
                sides[side]["state"] = "expired"
        return any(row["state"] != "complete" for row in sides.values())

    if unavailable():
        return {**report, "state": "unavailable"}
    try:
        left_request, right_request = _request(left_bytes), _request(right_bytes)
        structure = _compare_structure(left_request, right_request) if left_request and right_request else None
    except (ValueError, RecursionError, InvalidOperation):
        structure = None
    byte_delta = None
    if structure is not None:
        from wairu.sessions.trace_wire_size import measure_wire_size, wire_size_delta

        try:
            left_size = measure_wire_size(left_bytes, left_request[1])
            right_size = measure_wire_size(right_bytes, right_request[1])
        except (ValueError, RecursionError, InvalidOperation):
            pass
        else:
            if left_size is not None and right_size is not None:
                byte_delta = wire_size_delta(left_size, right_size)
    if unavailable():
        return {**report, "state": "unavailable"}
    sizes = {"before": len(left_bytes), "after": len(right_bytes), "delta": len(right_bytes) - len(left_bytes)}
    return {**report, "state": "compared" if structure is not None else "bytes_only", "bytes": sizes,
            **({"wire_size_delta": byte_delta} if byte_delta is not None else {}),
            "bytes_equal": left_bytes == right_bytes, **(structure or {})}


def _bounded_label(value):
    return value if isinstance(value, str) and 1 <= len(value) <= 256 and value.isprintable() else None


def _advertised_tools(tools):
    if not isinstance(tools, list):
        return {"state": "unrecognized_format"}
    if len(tools) > _ROW_LIMIT:
        return {"state": "row_limit", "total": len(tools)}
    return {"state": "observed", "total": len(tools), "entries": [
        {"position": index, "name": _bounded_label(_tool_name(tool)),
         "type": _bounded_label(tool.get("type")) if isinstance(tool, dict) else None}
        for index, tool in enumerate(tools, 1)
    ]}


def _native_tool_sites(messages):
    if len(messages) > _ROW_LIMIT:
        return {"state": "row_limit"}
    sites = list(islice(_tool_markers(messages), _ROW_LIMIT + 1))
    if len(sites) > _ROW_LIMIT:
        return {"state": "row_limit"}
    groups, unidentified = {}, []
    for ordinal, (kind, identifier, block, coordinates) in enumerate(sites):
        site = coordinates if kind == "result" else {**coordinates, "name": _bounded_label(_tool_name(block))}
        if not isinstance(identifier, str) or not identifier:
            unidentified.append({"kind": kind, **site})
            continue
        group = groups.setdefault(identifier, {"declaration": [], "result": []})
        group[kind].append((ordinal, site))
    entries = []
    for identifier, group in groups.items():
        calls, replies = group["declaration"], group["result"]
        entries.append({"call_id": _bounded_label(identifier), "state": _pair_state(calls, replies),
                        "calls": [site for _, site in calls], "results": [site for _, site in replies]})
    return {"state": "observed", "counts": dict(Counter(row["state"] for row in entries)),
            "entries": entries, "unidentified": unidentified}


def inspect_wire_tools(path: Path, selector: str):
    """Inspect the catalog and native tool sites of one verified retained request."""
    attempt, exchange = _selector(selector, WIRE_TOOLS_USAGE)
    receipt, data = _load_http_body(path, attempt, exchange, "request")
    report = {"schema": "wairu.trace.wire-tools.v1", **{
        key: receipt[key] for key in ("attempt", "exchange", "state", "expires_at")
    }}
    if receipt["state"] != "complete":
        return report
    try:
        parsed = _request(data)
    except (ValueError, RecursionError, InvalidOperation):
        parsed = None
    if parsed is not None:
        body, field, messages = parsed
        catalog = _advertised_tools(body.get("tools", []))
        history = _native_tool_sites(messages)
    if time.time() >= receipt["expires_at"]:
        return {**report, "state": "expired"}
    if parsed is None:
        return {**report, "state": "unrecognized_format"}
    return {**report, "state": "readable", "message_field": field, "message_count": len(messages),
            "catalog": catalog, "history": history}


def format_wire_tools(report):
    lines = [f"Retained wire tools · attempt {report['attempt']} · exchange {report['exchange']}"]
    if report["state"] != "readable":
        return "\n".join([*lines, f"Request evidence · {report['state'].replace('_', ' ')}"])
    catalog, history = report["catalog"], report["history"]
    if catalog["state"] == "observed":
        lines.append(f"Advertised tools · {catalog['total']}")
        for row in catalog["entries"]:
            label = json.dumps(row["name"] or row["type"]) if row["name"] or row["type"] else "unlabeled"
            lines.append(f"  {row['position']}. {label}")
    else:
        lines.append(f"Advertised tools · {catalog['state'].replace('_', ' ')}")
    if history["state"] != "observed":
        lines.append(f"Native tool history · {history['state'].replace('_', ' ')}")
        return "\n".join(lines)

    def position(site):
        if "content" in site:
            return f"{site['message']}.content.{site['content']}"
        if "tool_calls" in site:
            return f"{site['message']}.tool_calls.{site['tool_calls']}"
        return str(site["message"])

    lines.append(f"Native tool history · {report['message_count']} {report['message_field']} rows")
    for row in history["entries"]:
        identity = json.dumps(row["call_id"]) if row["call_id"] else "ID withheld"
        calls = ", ".join(position(site) + (f" {json.dumps(site['name'])}" if site["name"] else "")
                          for site in row["calls"])
        results = ", ".join(map(position, row["results"]))
        lines.append(f"  {identity} · {row['state'].replace('_', ' ')} · calls {calls or 'none'} · results {results or 'none'}")
    for site in history["unidentified"]:
        lines.append(f"  {position(site)} · {site['kind']} without a call ID")
    if not history["entries"] and not history["unidentified"]:
        lines.append("  No native tool calls or results")
    return "\n".join(lines)


def format_wire_diff(report):
    lines = ["Retained wire requests"]
    for side in ("before", "after"):
        row = report[side]
        lines.append(f"{side.capitalize()} · attempt {row['attempt']} · exchange {row['exchange']} · "
                     f"{row['state'].replace('_', ' ')}")
    if report["state"] == "unavailable":
        return "\n".join([*lines, "Comparison requires both complete requests."])
    sizes = report["bytes"]
    lines.append(f"Bytes · {sizes['before']:,} → {sizes['after']:,} ({sizes['delta']:+,}) · "
                 f"{'identical' if report['bytes_equal'] else 'different'}")
    if report["state"] == "bytes_only":
        return "\n".join([*lines, "Structured request comparison unavailable."])
    if delta := report.get("wire_size_delta"):
        for field, label in (("value_bytes", "Field values"), ("input_item_bytes", "Input items"),
                             ("history_bytes", "Within input")):
            if changes := delta[field]:
                fields = " · ".join(f"{name.replace('_', ' ')} {size:+,} B" for name, size in changes.items())
                lines.append(f"{label} · {fields}")
        if framing := delta["json_framing_bytes"]:
            lines.append(f"JSON framing · {framing:+,} B")
        if framing := delta["input_framing_bytes"]:
            lines.append(f"Input array framing · {framing:+,} B")
    for change, fields in report["fields"].items():
        if fields["known"] or fields["other"]:
            labels = fields["known"] + ([f"{fields['other']} other"] if fields["other"] else [])
            lines.append(f"{change.capitalize()} fields · " + ", ".join(labels))
    for key in ("messages", "tools"):
        row = report[key]
        if row["state"] != "compared":
            lines.append(f"{key.capitalize()} · {row['state'].replace('_', ' ')}")
            continue
        lines.append(f"{key.capitalize()} · {row['before']} → {row['after']} · {row['unchanged']} aligned unchanged")
        for change in row["changes"]:
            left, right = (_format_range(change[side], change[f"{side}_labels"]) for side in ("before", "after"))
            lines.append(f"  {change['kind']} · {left} → {right}")
        if omitted := row["omitted_changes"]:
            lines.append(f"  {omitted} more ranges")
    pair = report["tool_pairs"]
    if pair["state"] == "compared":
        lines.append(f"Native tool pairs · {pair['before']['pairs']} → {pair['after']['pairs']} · "
                     f"{pair['common_pairs']} shared · {pair['unchanged_declarations']} unchanged declarations · "
                     f"{pair['unchanged_results']} unchanged results")
        for side in ("before", "after"):
            if (row := pair[side])["ambiguous_ids"] or row["out_of_order"]:
                lines.append(f"  {side.capitalize()} · {row['ambiguous_ids']} ambiguous IDs · {row['out_of_order']} out of order")
    else:
        lines.append("Native tool pairs · row limit")
    return "\n".join(lines)


def _format_range(span, labels):
    if span is None:
        return "—"
    first, last = span
    positions = str(first) if first == last else f"{first}-{last}"
    return positions + " · " + ", ".join(f"{count} {label.replace('_', ' ')}" for label, count in labels.items())
