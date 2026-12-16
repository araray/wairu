"""Attribute exact retained JSON request bytes without exposing its contents."""

import json
import re
import time
from collections import Counter
from decimal import Decimal, InvalidOperation

from wairu.sessions.trace_bodies import _load_http_body
from wairu.sessions.trace_wire_diff import _message_label, _request, _selector

WIRE_SIZE_USAGE = "Use trace wire-size FILE ATTEMPT.EXCHANGE."
_WHITESPACE = re.compile(r"[ \t\r\n]*")
_DECODER = json.JSONDecoder(parse_int=Decimal, parse_float=Decimal)
_INPUT_FIELDS = frozenset({"messages", "input", "system", "instructions", "tools"})
_REASONING_FIELDS = frozenset({"reasoning", "reasoning_content", "reasoning_details"})
_BLOCK_KINDS = {
    "function_call": "tool_calls", "tool_use": "tool_calls", "function_call_output": "tool_results",
    "tool_result": "tool_results", "reasoning": "reasoning", "thinking": "reasoning", "redacted_thinking": "reasoning",
}


def _skip(text, start):
    return _WHITESPACE.match(text, start).end()


def _members(text, start):
    """Yield immediate members and their value spans in a validated container."""
    is_object = text[start] == "{"
    close = "}" if is_object else "]"
    start = _skip(text, start + 1)
    while text[start] != close:
        key = None
        if is_object:
            key, colon = _DECODER.raw_decode(text, start)
            start = _skip(text, _skip(text, colon) + 1)
        value, end = _DECODER.raw_decode(text, start)
        yield key, value, start, end
        start = _skip(text, end)
        if text[start] == ",":
            start = _skip(text, start + 1)


def _bytes(text, start, end):
    return len(text[start:end].encode("utf-8"))


def _block_kind(value):
    kind = value.get("type") if isinstance(value, dict) else None
    return _BLOCK_KINDS.get(kind) if isinstance(kind, str) else None


def _history_sizes(text, message, start, end, sizes):
    if not isinstance(message, dict):
        return
    kind = "tool_results" if message.get("role") == "tool" else _block_kind(message)
    if kind is not None:
        sizes[kind] += _bytes(text, start, end)
        return
    for field, value, first, last in _members(text, start):
        if field in ("tool_calls", "function_call") and isinstance(value, (list, dict)) and value:
            sizes["tool_calls"] += _bytes(text, first, last)
        elif field in _REASONING_FIELDS and isinstance(value, (str, list, dict)) and value:
            sizes["reasoning"] += _bytes(text, first, last)
        elif field == "content" and isinstance(value, list):
            for _, block, begin, finish in _members(text, first):
                if kind := _block_kind(block):
                    sizes[kind] += _bytes(text, begin, finish)


def measure_wire_size(data, message_field):
    """Measure value spans in a complete, already validated request body."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeError:
        return None
    if "\x00" in text:
        return None
    fields, history, items_by_role = Counter(), Counter(), {}
    input_framing = 0
    for field, value, first, last in _members(text, _skip(text, 0)):
        size = _bytes(text, first, last)
        fields[field if field in _INPUT_FIELDS else "options"] += size
        if field != message_field:
            continue
        if isinstance(value, str):
            items_by_role["text_input"] = {"count": 1, "bytes": size}
            continue
        input_framing = size
        for _, item, start, end in _members(text, first):
            size = _bytes(text, start, end)
            row = items_by_role.setdefault(_message_label(item), {"count": 0, "bytes": 0})
            row["count"] += 1
            row["bytes"] += size
            input_framing -= size
            _history_sizes(text, item, start, end, history)
    return {
        "total_bytes": len(data), "value_bytes": dict(fields), "json_framing_bytes": len(data) - sum(fields.values()),
        "input_item_bytes": items_by_role, "input_framing_bytes": input_framing, "history_bytes": dict(history),
    }


def wire_size_delta(before, after):
    def diff(left, right):
        return {key: delta for key in sorted(left.keys() | right.keys())
                if (delta := right.get(key, 0) - left.get(key, 0))}

    roles = [{role: row["bytes"] for role, row in side["input_item_bytes"].items()} for side in (before, after)]
    return {
        "value_bytes": diff(before["value_bytes"], after["value_bytes"]),
        "json_framing_bytes": after["json_framing_bytes"] - before["json_framing_bytes"],
        "input_item_bytes": diff(*roles),
        "input_framing_bytes": after["input_framing_bytes"] - before["input_framing_bytes"],
        "history_bytes": diff(before["history_bytes"], after["history_bytes"]),
    }


def inspect_wire_size(path, selector):
    attempt, exchange = _selector(selector, WIRE_SIZE_USAGE)
    receipt, data = _load_http_body(path, attempt, exchange, "request", require_transport=True)
    report = {"schema": "wairu.trace.wire-size.v1", **{
        key: receipt[key] for key in ("attempt", "exchange", "state", "expires_at")
    }}
    if receipt.get("writer_active"):
        report["writer_active"] = True
    if receipt["state"] != "complete":
        return report
    try:
        parsed = _request(data)
        sizes = measure_wire_size(data, parsed[1]) if parsed is not None else None
    except (ValueError, RecursionError, InvalidOperation):
        sizes = None
    if time.time() >= receipt["expires_at"]:
        return {**report, "state": "expired"}
    if sizes is None:
        return {**report, "state": "unrecognized_format"}
    return {**report, "state": "measured", "message_field": parsed[1], **sizes}


def format_wire_size(report):
    heading = f"Retained request size · attempt {report['attempt']} · exchange {report['exchange']}"
    if report["state"] != "measured":
        status = f"{heading}\nRequest evidence · {report['state'].replace('_', ' ')}"
        return f"{status}\nBody writer active" if report.get("writer_active") else status
    lines = [heading, f"Total · {report['total_bytes']:,} bytes"]
    lines.extend(f"  {field} · {size:,} bytes" for field, size in report["value_bytes"].items())
    lines.append(f"  JSON framing · {report['json_framing_bytes']:,} bytes")
    for role, row in report["input_item_bytes"].items():
        count = row["count"]
        lines.append(f"{role.replace('_', ' ').capitalize()} input · {row['bytes']:,} bytes · "
                     f"{count:,} {'item' if count == 1 else 'items'}")
    if framing := report["input_framing_bytes"]:
        lines.append(f"Input array framing · {framing:,} bytes")
    lines.extend(f"Within input · {kind.replace('_', ' ')} · {size:,} bytes"
                 for kind, size in report["history_bytes"].items())
    return "\n".join(lines)
