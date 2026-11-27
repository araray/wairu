"""Compare admitted council evidence with a bounded outgoing model request."""

from __future__ import annotations

import hmac
import json

from wairu.sessions.trace_council_inputs import MAX_FINDINGS, MAX_PASSAGES

WIRE_PASSAGES = "council_wire_passages"
WIRE_GRANT_SCOPE = "council_wire_grant_scope"
WIRE_FINDINGS = "council_wire_blind_findings"
WIRE_FIELDS = frozenset({WIRE_PASSAGES, WIRE_GRANT_SCOPE, WIRE_FINDINGS})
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


def _entry_id(row, field):
    if not isinstance(row, dict) or not isinstance(value := row.get(field), str) or not value:
        raise ValueError("Missing council evidence identity")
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


def _evidence_probe(digest, rows, count, field, sample_limit):
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("The wire probe does not match its admitted evidence")
    admitted = [digest(_entry_id(row, field)) for row in rows]
    admitted_set = set(admitted)
    if len(admitted_set) != len(admitted):
        raise ValueError("Duplicate admitted evidence")
    expected = dict(zip(admitted[:sample_limit], map(digest, rows[:sample_limit]), strict=True))

    def compare(observed):
        if not isinstance(observed, list):
            raise ValueError("Unknown wire evidence layout")
        positions = {}
        outside = []
        outside_count = 0
        for position, row in enumerate(observed, 1):
            identity = digest(_entry_id(row, field))
            if identity in expected:
                positions.setdefault(identity, []).append((position, row))
            elif identity not in admitted_set:
                outside_count += 1
                if len(outside) < sample_limit:
                    outside.append(position)
        results = []
        for entry, pin in expected.items():
            found = positions.get(entry, ())
            if len(found) == 1:
                position, row = found[0]
                matches = hmac.compare_digest(digest(row), pin)
                results.append({"status": "matched" if matches else "changed", "position": position})
            else:
                results.append({"status": "ambiguous" if found else "absent"})
        return results, {"wire_count": len(observed), "unadmitted_count": outside_count, "positions": outside}

    return compare


def _findings(brief):
    if "review_evidence" not in brief:
        return []
    return brief["review_evidence"]["findings"]


def make_wire_probe(key, brief, admitted_count, *, finding_count=None):
    """Retain keyed expectations instead of admitted IDs or text."""
    def digest(value):
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hmac.digest(key, encoded, "sha256")

    material = json.loads(brief, object_pairs_hook=_unique_object)
    scope = digest(_brief_identity(material))
    passages = _evidence_probe(digest, material.get("source_passages", []), admitted_count, "entry_id", MAX_PASSAGES)
    findings = None
    if finding_count is not None:
        findings = _evidence_probe(digest, _findings(material), finding_count, "id", MAX_FINDINGS)

    def unavailable(state):
        return {field: {"state": state} for field in (WIRE_PASSAGES, WIRE_FINDINGS)
                if field == WIRE_PASSAGES or findings is not None}

    def compare(body, *, endpoint=None):
        try:
            request = json.loads(body, object_pairs_hook=_unique_object)
            actual = json.loads(_request_user_text(request, endpoint), object_pairs_hook=_unique_object)
            if not hmac.compare_digest(digest(_brief_identity(actual)), scope):
                return unavailable("unrecognized_brief")
        except (KeyError, TypeError, ValueError, RecursionError):
            return unavailable("unsupported_request")
        fields = {}
        try:
            results, grant_scope = passages(actual.get("source_passages", []))
            # Earlier readers require at least one observed passage row.
            if results:
                fields[WIRE_PASSAGES] = {"state": "observed", "wire_count": grant_scope["wire_count"], "passages": results}
            fields[WIRE_GRANT_SCOPE] = grant_scope
        except (KeyError, TypeError, ValueError, RecursionError):
            fields[WIRE_PASSAGES] = {"state": "unsupported_request"}
        if findings is not None:
            try:
                results, finding_scope = findings(_findings(actual))
                fields[WIRE_FINDINGS] = {"state": "observed", **finding_scope, "findings": results}
            except (KeyError, TypeError, ValueError, RecursionError):
                fields[WIRE_FINDINGS] = {"state": "unsupported_request"}
        return fields

    return compare


def validate_wire_passages(value):
    return _validate_wire_sample(value, "passages", MAX_PASSAGES)


def _validate_wire_sample(value, field, limit):
    if not isinstance(value, dict):
        raise ValueError("Invalid council HTTP evidence observation")
    if value.get("state") in _UNAVAILABLE and set(value) == {"state"}:
        return value
    if (
        set(value) != {"state", "wire_count", field} or value["state"] != "observed"
        or type(value["wire_count"]) is not int or not 0 <= value["wire_count"] <= MAX_WIRE_REQUEST
        or not isinstance(value[field], list) or not 1 <= len(value[field]) <= limit
    ):
        raise ValueError("Invalid council HTTP evidence coverage")
    positions = set()
    duplicates = 0
    for row in value[field]:
        if not isinstance(row, dict):
            raise ValueError("Invalid council HTTP evidence row")
        if row.get("status") in _POSITIONED:
            position = row.get("position")
            if (
                row.keys() != {"status", "position"} or type(position) is not int
                or not 1 <= position <= value["wire_count"] or position in positions
            ):
                raise ValueError("Invalid council HTTP evidence position")
            positions.add(position)
        elif row.keys() != {"status"} or row["status"] not in ("absent", "ambiguous"):
            raise ValueError("Invalid council HTTP evidence outcome")
        elif row["status"] == "ambiguous":
            duplicates += 1
    if len(positions) + 2 * duplicates > value["wire_count"]:
        raise ValueError("HTTP evidence outcomes exceed the wire count")
    return value


def validate_wire_grant_scope(scope, passages):
    return _validate_wire_scope(scope, passages, "passages", MAX_PASSAGES)


def validate_wire_findings(value):
    if isinstance(value, dict) and value.get("state") in _UNAVAILABLE and value.keys() == {"state"}:
        return value
    if not isinstance(value, dict) or value.keys() != {
        "state", "wire_count", "findings", "unadmitted_count", "positions",
    }:
        raise ValueError("Invalid council HTTP blind finding observation")
    sample = _validate_wire_sample({key: value[key] for key in ("state", "wire_count", "findings")},
                                   "findings", MAX_FINDINGS)
    scope = {key: value[key] for key in ("wire_count", "unadmitted_count", "positions")}
    _validate_wire_scope(scope, sample, "findings", MAX_FINDINGS)
    return value


def _validate_wire_scope(scope, sample, field, limit):
    if not isinstance(scope, dict) or scope.keys() != {"wire_count", "unadmitted_count", "positions"}:
        raise ValueError("Invalid council HTTP grant coverage")
    total, count, positions = scope["wire_count"], scope["unadmitted_count"], scope["positions"]
    if (type(total) is not int or type(count) is not int or not 0 <= count <= total <= MAX_WIRE_REQUEST
            or not isinstance(positions, list) or len(positions) != min(count, limit)
            or any(type(pos) is not int or not 1 <= pos <= total for pos in positions)
            or positions != sorted(set(positions))):
        raise ValueError("Invalid council HTTP unadmitted passage positions")
    if sample is None:
        if count != total:
            raise ValueError("A request without admitted passages has unmatched wire coverage")
    else:
        known = {row["position"] for row in sample.get(field, ()) if "position" in row}
        ambiguous = sum(row["status"] == "ambiguous" for row in sample.get(field, ()))
        if (sample["state"] != "observed" or sample["wire_count"] != total
                or len(known) + 2 * ambiguous + count > total or known.intersection(positions)):
            raise ValueError("Council HTTP scope differs from observed evidence")
    return scope
