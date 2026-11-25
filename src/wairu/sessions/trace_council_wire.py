"""Compare admitted council passages with a bounded outgoing model request."""

from __future__ import annotations

import hmac
import json

from wairu.sessions.trace_council_inputs import MAX_PASSAGES

WIRE_PASSAGES = "council_wire_passages"
MAX_WIRE_REQUEST = 1024 * 1024
_UNAVAILABLE = ("unsupported_request", "unrecognized_brief", "incomplete_body")
_POSITIONED = ("matched", "changed")
_TEXT_BLOCK = {"chat_completions": "text", "messages": "text", "responses": "input_text"}


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _brief_identity(brief):
    if (not isinstance(brief, dict) or not isinstance(brief.get("question"), str)
            or not isinstance(brief.get("options"), list)):
        raise ValueError("Missing council brief identity")
    return {key: brief[key] for key in ("question", "options", "source_round") if key in brief}


def _entry_id(row):
    if not isinstance(row, dict) or not isinstance(value := row.get("entry_id"), str) or not value:
        raise ValueError("Missing council passage identity")
    return value


def _request_user_text(request, endpoint):
    if not isinstance(request, dict) or ("messages" in request and "input" in request):
        raise ValueError("Unknown HTTP request layout")
    if endpoint == "responses":
        messages = request["input"]
        if isinstance(messages, str):
            return messages
    elif endpoint in (None, "chat_completions", "messages"):
        messages = request["messages"]
    else:
        raise ValueError("Unknown HTTP endpoint")
    if not isinstance(messages, list) or not all(isinstance(row, dict) for row in messages):
        raise ValueError("Unknown HTTP message layout")
    [user] = [row for row in messages if row.get("role") == "user"]
    if endpoint == "responses" and user.get("type", "message") != "message":
        raise ValueError("The user slot is not a Responses message")
    content = user["content"]
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) == 1:
        [block] = content
        if (endpoint is not None and isinstance(block, dict) and block.get("type") == _TEXT_BLOCK[endpoint]
                and isinstance(text := block.get("text"), str)):
            return text
    raise ValueError("Council briefs require one user text slot")


def make_wire_probe(key, brief, admitted_count):
    """Keep only the scoped brief and passage expectations needed for an exact match."""
    def digest(value):
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hmac.digest(key, encoded, "sha256")

    material = json.loads(brief, object_pairs_hook=_unique_object)
    passages = material["source_passages"]
    if not isinstance(passages, list) or len(passages) != admitted_count:
        raise ValueError("The wire probe does not match its admitted passages")
    scope = digest(_brief_identity(material))
    expected = [(_entry_id(row), digest(row)) for row in passages[:MAX_PASSAGES]]
    if len({entry for entry, _ in expected}) != len(expected):
        raise ValueError("Duplicate admitted passage")

    def compare(body, *, endpoint=None):
        try:
            request = json.loads(body, object_pairs_hook=_unique_object)
            actual = json.loads(_request_user_text(request, endpoint), object_pairs_hook=_unique_object)
            if not hmac.compare_digest(digest(_brief_identity(actual)), scope):
                return {"state": "unrecognized_brief"}
            observed = actual.get("source_passages", [])
            if not isinstance(observed, list):
                raise ValueError("Unknown passage layout")
            positions = {}
            for index, row in enumerate(observed, 1):
                positions.setdefault(_entry_id(row), []).append((index, row))
            results = []
            for entry, pin in expected:
                found = positions.get(entry, ())
                if len(found) == 1:
                    position, row = found[0]
                    matches = hmac.compare_digest(digest(row), pin)
                    results.append({"status": "matched" if matches else "changed", "position": position})
                else:
                    results.append({"status": "ambiguous" if found else "absent"})
            return {"state": "observed", "wire_count": len(observed), "passages": results}
        except (KeyError, TypeError, ValueError, RecursionError):
            return {"state": "unsupported_request"}

    return compare


def validate_wire_passages(value):
    if not isinstance(value, dict):
        raise ValueError("Invalid council HTTP passage observation")
    if value.get("state") in _UNAVAILABLE and set(value) == {"state"}:
        return value
    if (
        set(value) != {"state", "wire_count", "passages"} or value["state"] != "observed"
        or type(value["wire_count"]) is not int or not 0 <= value["wire_count"] <= MAX_WIRE_REQUEST
        or not isinstance(value["passages"], list) or not 1 <= len(value["passages"]) <= MAX_PASSAGES
    ):
        raise ValueError("Invalid council HTTP passage coverage")
    positions = set()
    duplicates = 0
    for row in value["passages"]:
        if not isinstance(row, dict):
            raise ValueError("Invalid council HTTP passage")
        if row.get("status") in _POSITIONED:
            position = row.get("position")
            if (
                row.keys() != {"status", "position"} or type(position) is not int
                or not 1 <= position <= value["wire_count"] or position in positions
            ):
                raise ValueError("Invalid council HTTP passage position")
            positions.add(position)
        elif row.keys() != {"status"} or row["status"] not in ("absent", "ambiguous"):
            raise ValueError("Invalid council HTTP passage outcome")
        elif row["status"] == "ambiguous":
            duplicates += 1
    if len(positions) + 2 * duplicates > value["wire_count"]:
        raise ValueError("HTTP passage outcomes exceed the wire passage count")
    return value
