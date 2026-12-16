"""Project bounded text from an explicitly retained provider request."""

from __future__ import annotations

import json
import time
from decimal import InvalidOperation

from wairu.sessions.trace_bodies import _load_http_body


_ROLES = ("system", "developer", "user", "assistant", "tool")
_TEXT_KINDS = ("text", "input_text", "output_text")
_EDGE_MESSAGES = 12
_EDGE_CHARS = 320


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part["text"] for part in content if isinstance(part, dict)
                         and part.get("type") in _TEXT_KINDS and isinstance(part.get("text"), str))
    return ""


def _messages(body):
    if "messages" in body:
        messages = body["messages"]
        if not isinstance(messages, list):
            return None
    elif not isinstance(messages := body.get("input"), (list, str)):
        return None
    rows = []
    for field, role in (("system", "system"), ("instructions", "developer")):
        if text := _text(body.get(field)):
            rows.append((role, text))
    if isinstance(messages, str):
        rows.append(("user", messages))
    elif isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and (role := message.get("role")) in _ROLES:
                if text := _text(message.get("content")):
                    rows.append((role, text))
    return rows


def summarize_retained_request(data):
    """Measure complete wire input without returning prompt text or wire identifiers."""
    from wairu.sessions.trace_wire_diff import _native_tool_sites, _request
    from wairu.sessions.trace_wire_size import measure_wire_size

    try:
        parsed = _request(data)
        if parsed is None:
            return {"state": "unrecognized_format"}
        body, field, messages = parsed
        size = measure_wire_size(data, field)
        roles = {}
        for role, content in _messages(body):
            entry = roles.setdefault(role, {"text_messages": 0, "text_utf8_bytes": 0})
            entry["text_messages"] += 1
            entry["text_utf8_bytes"] += len(content.encode("utf-8"))
    except (ValueError, InvalidOperation, RecursionError):
        return {"state": "unrecognized_format"}
    tools = body.get("tools", [])
    history = _native_tool_sites(messages)
    return {"state": "measured", "message_field": field, "message_count": len(messages), "text_by_role": roles,
            **({"wire_size": size} if size is not None else {}),
            "advertised_tools": len(tools) if isinstance(tools, list) else None,
            "tool_history": {key: history[key] for key in ("state", "counts", "unidentified") if key in history}}


def _printable(text):
    return "".join(char if char.isprintable() or char in "\n\t" else f"\\u{ord(char):04x}" for char in text)


def _excerpt(text):
    if len(text) <= 2 * _EDGE_CHARS:
        return _printable(text)
    return f"{_printable(text[:_EDGE_CHARS])}\n… text excerpt …\n{_printable(text[-_EDGE_CHARS:])}"


def inspect_retained_prompt(path, selector, exchange, *, expected_run=None):
    receipt, data = _load_http_body(path, selector, exchange, "request", expected_run=expected_run)
    if receipt["state"] != "complete":
        return receipt
    try:
        body = json.loads(data)
    except (ValueError, RecursionError):
        body = None
    messages = _messages(body) if isinstance(body, dict) else None
    if messages is None:
        return {**receipt, "state": "unrecognized_format"}
    if not messages:
        return {**receipt, "state": "no_text_messages"}
    count = len(messages)
    omitted = max(0, count - 2 * _EDGE_MESSAGES)
    rows = [{"number": number, "role": role, "text": _excerpt(text)}
            for number, (role, text) in enumerate(messages, 1)
            if number <= _EDGE_MESSAGES or number > count - _EDGE_MESSAGES]
    if time.time() >= receipt["expires_at"]:
        return {**receipt, "state": "expired"}
    return {**receipt, "state": "readable", "messages": rows, "omitted_messages": omitted}


def format_retained_prompt(report):
    header = f"Private request text · attempt {report['attempt']} · exchange {report['exchange']}"
    if report["state"] != "readable":
        status = f"{header}\nText unavailable · {report['state'].replace('_', ' ')}"
        return f"{status}\nBody writer active" if report.get("writer_active") else status
    lines = [header]
    for index, row in enumerate(report["messages"]):
        if index == _EDGE_MESSAGES and (omitted := report["omitted_messages"]):
            lines.append(f"… {omitted:,} text messages omitted …")
        lines.append(f"Message {row['number']} · {row['role']}\n{row['text']}")
    return "\n\n".join(lines)
