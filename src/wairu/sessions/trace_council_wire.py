"""Compare admitted council evidence with a bounded outgoing model request."""

from __future__ import annotations

import hmac
import json
from functools import partial

from wairu.sessions.evidence_probe import evidence_probe, unique_json_object
from wairu.sessions.trace_council_inputs import MAX_BALLOTS, MAX_FINDINGS, MAX_PASSAGES
from wairu.sessions.trace_private_memory import MAX_MEMORY_ROWS

WIRE_PASSAGES = "council_wire_passages"
WIRE_GRANT_SCOPE = "council_wire_grant_scope"
WIRE_FINDINGS = "council_wire_blind_findings"
WIRE_BALLOTS = "council_wire_ballots"
WIRE_VOTER_BALLOTS = "council_wire_voter_ballots"
PREPARED_PASSAGES = "council_prepared_passages"
PREPARED_FINDINGS = "council_prepared_findings"
PREPARED_BALLOTS = "council_prepared_ballots"
PREPARED_VOTER_BALLOTS = "council_prepared_voter_ballots"
PREPARED_MEMORY = "council_prepared_memory"
WIRE_FIELDS = frozenset({WIRE_PASSAGES, WIRE_GRANT_SCOPE, WIRE_FINDINGS, WIRE_BALLOTS, WIRE_VOTER_BALLOTS})
MAX_WIRE_REQUEST = 1024 * 1024
_UNAVAILABLE = ("unsupported_request", "unrecognized_brief", "incomplete_body")
_POSITIONED = ("matched", "changed")
_TEXT_BLOCK = {"chat_completions": "text", "messages": "text", "responses": "input_text"}


def _brief_identity(brief):
    if not isinstance(brief, dict) or not isinstance(brief.get("question"), str):
        raise ValueError("Missing council brief identity")
    if isinstance(brief.get("options"), list) and "consultation" not in brief:
        scope = "options"
    elif isinstance(consultation := brief.get("consultation"), dict) and "options" not in brief:
        if not isinstance(consultation.get("deliverables"), list):
            raise ValueError("Missing council consultation deliverables")
        scope = "consultation"
    else:
        raise ValueError("Missing council brief identity")
    return {key: brief[key] for key in ("question", scope, "source_round") if key in brief}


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
    probe = evidence_probe(digest, rows, lambda row: _entry_id(row, field), sample_limit)

    def compare(observed):
        results, coverage = probe(observed)
        wire_count = coverage.pop("count")
        return results, {"wire_count": wire_count, **coverage}

    return compare


def _findings(brief):
    if "review_evidence" not in brief:
        return []
    return brief["review_evidence"]["findings"]


def unavailable_evidence(state, *, finding_count=None, ballot_count=None):
    fields = {WIRE_PASSAGES: {"state": state}}
    if finding_count is not None:
        fields[WIRE_FINDINGS] = {"state": state}
    if ballot_count is not None:
        fields[WIRE_BALLOTS] = {"state": state}
    return fields


def _brief_digest(key, value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hmac.digest(key, encoded, "sha256")


def make_brief_probe(key, brief, admitted_count, *, finding_count=None, ballot_count=None):
    """Retain keyed expectations instead of admitted IDs or text."""
    digest = partial(_brief_digest, key)
    material = json.loads(brief, object_pairs_hook=unique_json_object)
    scope = digest(_brief_identity(material))
    passages = _evidence_probe(digest, material.get("source_passages", []), admitted_count, "entry_id", MAX_PASSAGES)
    findings = None
    if finding_count is not None:
        findings = _evidence_probe(digest, _findings(material), finding_count, "id", MAX_FINDINGS)
    ballots = None
    if ballot_count is not None:
        ballots = _evidence_probe(digest, material["previous_round"], ballot_count, "seat", MAX_BALLOTS)

    def unavailable(state):
        return unavailable_evidence(state, finding_count=finding_count, ballot_count=ballot_count)

    def compare(text):
        try:
            actual = json.loads(text, object_pairs_hook=unique_json_object)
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
        if ballots is not None:
            try:
                results, ballot_scope = ballots(actual.get("previous_round", []))
                fields[WIRE_BALLOTS] = {"state": "observed", **ballot_scope, "ballots": results}
            except (TypeError, ValueError, RecursionError):
                fields[WIRE_BALLOTS] = {"state": "unsupported_request"}
        return fields

    return compare


def make_prepared_memory_probe(key, brief, selected_count):
    """Observe only private lesson delivery at adapter entry, keeping keyed expectations in memory."""
    digest = partial(_brief_digest, key)
    material = json.loads(brief, object_pairs_hook=unique_json_object)
    scope = digest(_brief_identity(material))
    field = "private_owner_taught_lessons"
    lessons = _evidence_probe(digest, material.get(field, []), selected_count, "id", MAX_MEMORY_ROWS)

    def compare(text):
        try:
            actual = json.loads(text, object_pairs_hook=unique_json_object)
            if not hmac.compare_digest(digest(_brief_identity(actual)), scope):
                return {"state": "unrecognized_brief"}
            rows, coverage = lessons(actual.get(field, []))
        except (KeyError, TypeError, ValueError, RecursionError):
            return {"state": "unsupported_brief"}
        return prepared_evidence({"state": "observed", "lessons": rows, **coverage})

    return compare


def make_wire_probe(brief_probe, *, finding_count=None, ballot_count=None):
    def compare(body, *, endpoint=None):
        try:
            request = json.loads(body, object_pairs_hook=unique_json_object)
            text = _request_user_text(request, endpoint)
        except (KeyError, TypeError, ValueError, RecursionError):
            return unavailable_evidence("unsupported_request", finding_count=finding_count, ballot_count=ballot_count)
        return brief_probe(text)

    return compare


def prepared_passages(result):
    evidence = result.get(WIRE_PASSAGES)
    if evidence and evidence["state"] != "observed":
        state = "unsupported_brief" if evidence["state"] == "unsupported_request" else evidence["state"]
        return {"state": state}
    grant_scope = result[WIRE_GRANT_SCOPE]
    return {
        "state": "observed", "prepared_count": grant_scope["wire_count"],
        "passages": evidence["passages"] if evidence else [],
        "unadmitted_count": grant_scope["unadmitted_count"], "positions": grant_scope["positions"],
    }


def prepared_evidence(evidence):
    if evidence["state"] == "unsupported_request":
        return {"state": "unsupported_brief"}
    if evidence["state"] != "observed":
        return evidence
    return {
        "prepared_count": evidence["wire_count"],
        **{key: value for key, value in evidence.items() if key != "wire_count"},
    }


def validate_prepared_ballots(value):
    return _validate_prepared_scope(value, "ballots", MAX_BALLOTS)


def validate_prepared_findings(value):
    return _validate_prepared_scope(value, "findings", MAX_FINDINGS)


def validate_prepared_memory(value):
    if value == {"state": "unrecognized_query"}:
        return value
    return _validate_prepared_scope(value, "lessons", MAX_MEMORY_ROWS, allow_empty=True)


def _validate_prepared_scope(value, field, limit, *, allow_empty=False):
    if isinstance(value, dict) and value.keys() == {"state"} and value["state"] in (
        "unsupported_brief", "unrecognized_brief",
    ):
        return value
    if not isinstance(value, dict) or value.keys() != {
        "state", "prepared_count", field, "unadmitted_count", "positions",
    }:
        raise ValueError(f"Invalid prepared Council {field} observation")
    sample = {
        "wire_count": value["prepared_count"],
        **{key: item for key, item in value.items() if key != "prepared_count"},
    }
    if allow_empty and value[field] == [] and value["state"] == "observed":
        scope = {key: sample[key] for key in ("wire_count", "unadmitted_count", "positions")}
        _validate_wire_scope(scope, None, field, limit)
    else:
        _validate_scoped_sample(sample, field, limit)
    return value


def validate_prepared_passages(value):
    if not isinstance(value, dict):
        raise ValueError("Invalid prepared council passage observation")
    if value.keys() == {"state"} and value["state"] in ("unrecognized_brief", "unsupported_brief"):
        return value
    if (value.keys() != {"state", "prepared_count", "passages", "unadmitted_count", "positions"}
            or value["state"] != "observed" or not isinstance(value["passages"], list)):
        raise ValueError("Invalid prepared council passage coverage")
    scope = {"wire_count": value["prepared_count"], "unadmitted_count": value["unadmitted_count"],
             "positions": value["positions"]}
    sample = {"state": "observed", "wire_count": value["prepared_count"], "passages": value["passages"]}
    if value["passages"]:
        validate_wire_passages(sample)
    validate_wire_grant_scope(scope, sample if value["passages"] else None)
    return value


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
    return _validate_scoped_sample(value, "findings", MAX_FINDINGS)


def validate_wire_ballots(value):
    return _validate_scoped_sample(value, "ballots", MAX_BALLOTS)


def _validate_scoped_sample(value, field, limit):
    if isinstance(value, dict) and value.get("state") in _UNAVAILABLE and value.keys() == {"state"}:
        return value
    if not isinstance(value, dict) or value.keys() != {
        "state", "wire_count", field, "unadmitted_count", "positions",
    }:
        raise ValueError(f"Invalid council HTTP {field} observation")
    sample = _validate_wire_sample({key: value[key] for key in ("state", "wire_count", field)}, field, limit)
    scope = {key: value[key] for key in ("wire_count", "unadmitted_count", "positions")}
    _validate_wire_scope(scope, sample, field, limit)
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
