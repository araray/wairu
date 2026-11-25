"""Compare admitted council passages with a bounded outgoing model request."""

from __future__ import annotations

import hmac
import json

from wairu.sessions.trace_council_inputs import MAX_PASSAGES

WIRE_PASSAGES = "council_wire_passages"
WIRE_GRANT_SCOPE = "council_wire_grant_scope"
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
    passages = material.get("source_passages", [])
    if not isinstance(passages, list) or len(passages) != admitted_count:
        raise ValueError("The wire probe does not match its admitted passages")
    scope = digest(_brief_identity(material))
    admitted = [digest(_entry_id(row)) for row in passages]
    admitted_set = set(admitted)
    if len(admitted_set) != len(admitted):
        raise ValueError("Duplicate admitted passage")
    expected = dict(zip(admitted[:MAX_PASSAGES], (digest(row) for row in passages[:MAX_PASSAGES]), strict=True))

    def compare(body, *, endpoint=None):
        try:
            request = json.loads(body, object_pairs_hook=_unique_object)
            actual = json.loads(_request_user_text(request, endpoint), object_pairs_hook=_unique_object)
            if not hmac.compare_digest(digest(_brief_identity(actual)), scope):
                return {"state": "unrecognized_brief"}, None
            observed = actual.get("source_passages", [])
            if not isinstance(observed, list):
                raise ValueError("Unknown passage layout")
            positions = {}
            unadmitted = []
            unadmitted_count = 0
            for index, row in enumerate(observed, 1):
                identity = digest(_entry_id(row))
                if identity in expected:
                    positions.setdefault(identity, []).append((index, row))
                elif identity not in admitted_set:
                    unadmitted_count += 1
                    if len(unadmitted) < MAX_PASSAGES:
                        unadmitted.append(index)
            results = []
            for entry, pin in expected.items():
                found = positions.get(entry, ())
                if len(found) == 1:
                    position, row = found[0]
                    matches = hmac.compare_digest(digest(row), pin)
                    results.append({"status": "matched" if matches else "changed", "position": position})
                else:
                    results.append({"status": "ambiguous" if found else "absent"})
            return (
                {"state": "observed", "wire_count": len(observed), "passages": results},
                {"wire_count": len(observed), "unadmitted_count": unadmitted_count, "positions": unadmitted},
            )
        except (KeyError, TypeError, ValueError, RecursionError):
            return {"state": "unsupported_request"}, None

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


def validate_wire_grant_scope(scope, passages):
    if not isinstance(scope, dict) or scope.keys() != {"wire_count", "unadmitted_count", "positions"}:
        raise ValueError("Invalid council HTTP grant coverage")
    total, count, positions = scope["wire_count"], scope["unadmitted_count"], scope["positions"]
    if (type(total) is not int or type(count) is not int or not 0 <= count <= total <= MAX_WIRE_REQUEST
            or not isinstance(positions, list) or len(positions) != min(count, MAX_PASSAGES)
            or any(type(pos) is not int or not 1 <= pos <= total for pos in positions)
            or positions != sorted(set(positions))):
        raise ValueError("Invalid council HTTP unadmitted passage positions")
    if passages is None:
        if count != total:
            raise ValueError("A request without admitted passages has unmatched wire coverage")
    else:
        known = {row["position"] for row in passages.get("passages", ()) if "position" in row}
        ambiguous = sum(row["status"] == "ambiguous" for row in passages.get("passages", ()))
        if (passages["state"] != "observed" or passages["wire_count"] != total
                or len(known) + 2 * ambiguous + count > total or known.intersection(positions)):
            raise ValueError("Council HTTP grant coverage differs from passage observations")
    return scope
