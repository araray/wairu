"""Private HTTP exchange evidence, independent of provider and host outcomes."""

from __future__ import annotations

import re

from wairu.sessions.trace_context import _select_attempt
from wairu.sessions.trace_council_wire import (
    MAX_WIRE_REQUEST,
    WIRE_BALLOTS,
    WIRE_FIELDS,
    WIRE_FINDINGS,
    WIRE_GRANT_SCOPE,
    WIRE_PASSAGES,
    WIRE_VOTER_BALLOTS,
    validate_wire_ballots,
    validate_wire_findings,
    validate_wire_grant_scope,
    validate_wire_passages,
)
from wairu.sessions.trace_http_contract import END_STATES as END_STATES
from wairu.sessions.trace_http_contract import MAX_EXCHANGES as MAX_EXCHANGES
from wairu.sessions.trace_provider import validate_scope
from wairu.sessions.trace_tool_catalog import (
    WIRE_TOOL_CATALOG,
    format_tool_catalog,
    validate_tool_catalog,
)

HTTP_KIND = "provider.transport"
PHASES = ("request", "headers", "progress", "end", "exchange_limit")
_MODE = ("raw_stream", "buffered", "unavailable")
_ENCODINGS = ("identity", "gzip", "deflate", "br", "zstd", "other")
_ENDPOINTS = {"chat_completions": "Chat Completions", "responses": "Responses", "messages": "Messages"}
_IDENTITY = re.compile(r"[0-9a-f]{32}")
_MAX_PROGRESS = 24
_NAMES = {
    "provider_request": "request_id", "provider_attempt": "attempt_id", "http_sequence": "sequence",
    "http_dropped_before": "dropped_before", "http_elapsed_ns": "elapsed_ns",
    "http_phase": "phase", **{name: name for name in (
        "exchange", "byte_count", "fragments", "fingerprint", "status_code", "response_mode", "outcome",
        "content_encoding", "reservation_id", "endpoint",
    )},
}
_BASE = frozenset({"provider_request", "provider_attempt", "http_sequence", "http_dropped_before",
                   "http_elapsed_ns", "exchange", "http_phase", "reservation_id"})
_OPTIONAL = {
    "request": {"byte_count", "fragments", "fingerprint", "endpoint"},
    "headers": {"status_code", "response_mode", "content_encoding"},
    "end": {"byte_count", "fragments", "fingerprint", "outcome"}, "progress": {"byte_count", "fragments"},
    "exchange_limit": set(),
}
_ALLOWED = {phase: _BASE | fields for phase, fields in _OPTIONAL.items()}


def _integer(value, start=0):
    return type(value) is int and start <= value <= 2**63 - 1


def _identity(value):
    return isinstance(value, str) and _IDENTITY.fullmatch(value) is not None


def http_fields(observation):
    fields = {
        field: value for field, name in _NAMES.items() if (value := getattr(observation, name, None)) is not None
    }
    _validate_http_fields(fields)
    return fields


def validate_http_fields(row):
    fields = {key: value for key, value in row.items() if key in _NAMES}
    _validate_http_fields(fields)
    return fields


def _validate_http_fields(row):
    phase = row.get("http_phase")
    if (
        phase not in PHASES or not _identity(row.get("provider_request"))
        or not _identity(row.get("provider_attempt"))
        or not _integer(row.get("http_sequence"), 1) or not _integer(row.get("http_dropped_before"))
        or row["http_dropped_before"] >= row["http_sequence"] or not _integer(row.get("http_elapsed_ns"))
        or not _integer(row.get("exchange"), 1) or row["exchange"] > MAX_EXCHANGES + 1
        or (phase == "exchange_limit") != (row["exchange"] == MAX_EXCHANGES + 1)
        or not row.keys() <= _ALLOWED[phase]
    ):
        raise ValueError("Invalid HTTP observation boundary")
    count, fragments = row.get("byte_count"), row.get("fragments")
    if (count is not None or fragments is not None) and (not _integer(count) or not _integer(fragments)):
        raise ValueError("Invalid HTTP body measurement")
    if "fingerprint" in row and (count is None or not _identity(row["fingerprint"])):
        raise ValueError("Invalid HTTP body fingerprint")
    if phase == "request" and count is not None and fragments != 1:
        raise ValueError("Invalid buffered HTTP request")
    if "endpoint" in row and (not isinstance(row["endpoint"], str) or row["endpoint"] not in _ENDPOINTS):
        raise ValueError("Invalid HTTP endpoint category")
    if phase == "headers" and (row.get("response_mode") not in _MODE
                              or not _integer(row.get("status_code"), 100) or row["status_code"] > 599):
        raise ValueError("Invalid HTTP response metadata")
    if "content_encoding" in row and row["content_encoding"] not in _ENCODINGS:
        raise ValueError("Invalid HTTP content encoding category")
    if "reservation_id" in row and not _identity(row["reservation_id"]):
        raise ValueError("Invalid HTTP reservation identity")
    if phase == "progress" and (not _integer(fragments, 1) or fragments > _MAX_PROGRESS):
        raise ValueError("Invalid HTTP response fragment sample")
    if phase == "end" and (row.get("outcome") not in END_STATES or (count is None) != (row["outcome"] == "unavailable")):
        raise ValueError("Invalid HTTP response terminal state")


class HttpProjection:
    def __init__(self, *, include_context=False):
        self.attempts = {}
        self.include_context = include_context

    def accept(self, row, scope):
        event = validate_http_fields(row)
        attempt = self.attempts.setdefault(event["provider_attempt"], {
            "request": event["provider_request"], "scope": scope, "sequence": 0, "elapsed_ns": 0,
            "dropped": 0, "missing_observations": 0, "exchanges": {}, "exchange_limit": False,
        })
        sequence, elapsed, dropped = (event[key] for key in ("http_sequence", "http_elapsed_ns", "http_dropped_before"))
        gap = sequence - attempt["sequence"] - 1
        if (attempt["request"] != event["provider_request"] or attempt["scope"] != scope or gap < 0
            or elapsed < attempt["elapsed_ns"] or not 0 <= dropped - attempt["dropped"] <= gap):
            raise ValueError("Inconsistent HTTP attempt observation")
        if (reservation := event.get("reservation_id")) is not None:
            if attempt.setdefault("reservation_id", reservation) != reservation:
                raise ValueError("HTTP reservation changed during an attempt")
        attempt.update(sequence=sequence, elapsed_ns=elapsed, dropped=dropped,
                       missing_observations=attempt["missing_observations"] + gap)
        number, phase = event["exchange"], event["http_phase"]
        if WIRE_FIELDS & row.keys() and (
            phase != "request" or scope.get("participant") not in ("seat", "facilitator")
        ):
            raise ValueError("Invalid council HTTP evidence boundary")
        if WIRE_BALLOTS in row and scope.get("participant") != "facilitator":
            raise ValueError("HTTP ballots require a facilitator attempt")
        if WIRE_VOTER_BALLOTS in row and scope.get("participant") != "seat":
            raise ValueError("HTTP voter ballots require a seat attempt")
        if attempt["exchange_limit"] or (attempt["exchanges"] and number < max(attempt["exchanges"])):
            raise ValueError("Inconsistent HTTP exchange ordering")
        if phase == "exchange_limit":
            attempt["exchange_limit"] = True
            return
        exchange = attempt["exchanges"].setdefault(number, {"exchange": number, "response_samples": []})
        if phase in exchange or "end" in exchange or (phase in ("request", "headers") and exchange["response_samples"]):
            raise ValueError("Invalid HTTP exchange phase order")
        if phase == "request" and "headers" in exchange:
            raise ValueError("HTTP request observation followed response headers")
        fields = {key: event[key] for key in _OPTIONAL[phase] if key in event}
        if WIRE_TOOL_CATALOG in row:
            if phase != "request":
                raise ValueError("HTTP tool catalog evidence requires a request")
            catalog = validate_tool_catalog(row[WIRE_TOOL_CATALOG])
            if catalog["state"] == "observed" and not 0 < event.get("byte_count", 0) <= MAX_WIRE_REQUEST:
                raise ValueError("Tool catalog matches require a buffered HTTP request")
            fields[WIRE_TOOL_CATALOG] = catalog
        evidence = None
        if WIRE_PASSAGES in row:
            evidence = validate_wire_passages(row[WIRE_PASSAGES])
            if evidence["state"] == "observed" and not 0 < event.get("byte_count", 0) <= MAX_WIRE_REQUEST:
                raise ValueError("Passage matches require a buffered HTTP request")
            if self.include_context:
                fields[WIRE_PASSAGES] = evidence
        if WIRE_GRANT_SCOPE in row:
            if not 0 < event.get("byte_count", 0) <= MAX_WIRE_REQUEST:
                raise ValueError("Grant coverage requires a buffered HTTP request")
            grant_scope = validate_wire_grant_scope(row[WIRE_GRANT_SCOPE], evidence)
            if self.include_context:
                fields[WIRE_GRANT_SCOPE] = grant_scope
        for key, validate in (
            (WIRE_FINDINGS, validate_wire_findings), (WIRE_BALLOTS, validate_wire_ballots),
            (WIRE_VOTER_BALLOTS, validate_wire_ballots),
        ):
            if key not in row:
                continue
            sample = validate(row[key])
            if sample["state"] == "observed" and not 0 < event.get("byte_count", 0) <= MAX_WIRE_REQUEST:
                raise ValueError("Council evidence matches require a buffered HTTP request")
            if self.include_context:
                fields[key] = sample
        fields["elapsed_ns"] = elapsed
        samples = exchange["response_samples"]
        if phase in ("progress", "end") and samples:
            previous = samples[-1]
            if (fields.get("byte_count", -1) < previous["byte_count"]
                or fields.get("fragments", -1) < previous["fragments"] + int(phase == "progress")):
                raise ValueError("Nonmonotonic HTTP response observations")
        if phase == "progress":
            samples.append(fields)
        else:
            exchange[phase] = fields

    def attach(self, provider_attempts):
        linked = set()
        for provider in provider_attempts:
            identifier = provider["provider_attempt"]
            attempt = self.attempts.get(identifier)
            if attempt is not None:
                linked.add(identifier)
            scope = validate_scope(provider)
            if attempt and (provider["provider_request"] != attempt["request"] or scope != attempt["scope"]
                            or provider.get("http_observation") == "unsupported"):
                raise ValueError("HTTP exchange differs from its provider attempt")
            if attempt and (reservation := attempt.get("reservation_id")) is not None:
                if provider.setdefault("reservation_id", reservation) != reservation:
                    raise ValueError("HTTP reservation differs from its provider attempt")
            status = "observed" if attempt else {
                "enabled": "exchange_unobserved", "unsupported": "unsupported",
            }.get(provider.get("http_observation"), "unavailable")
            http = _exchange_summary(attempt)
            estimates = {estimate["exchange"]: estimate for estimate in provider.get("native_inputs", ())}
            for exchange in http["exchanges"]:
                if native := estimates.get(exchange["exchange"]):
                    exchange["native_input"] = native
            provider["http"] = {"status": status, **http}
        return [{"provider_attempt": identifier, **_exchange_summary(attempt)}
                for identifier, attempt in self.attempts.items() if identifier not in linked]


def _exchange_summary(attempt):
    if attempt is None:
        return {"missing_observations": 0, "exchange_limit": False, "exchanges": []}
    rows = []
    for exchange in attempt["exchanges"].values():
        request = exchange.get("request", {})
        samples = exchange["response_samples"]
        terminal = exchange.get("end", {})
        headers = {"headers_elapsed_ns" if key == "elapsed_ns" else key: value
                   for key, value in exchange.get("headers", {}).items()}
        response = terminal or (samples[-1] if samples else {})
        rows.append({
            "exchange": exchange["exchange"],
            "request": {**request, "state": "buffered" if "byte_count" in request else "unavailable"},
            "response": {**headers, **response, "state": terminal.get("outcome", "unconfirmed")},
            "samples": list(samples),
        })
    return {"missing_observations": attempt["missing_observations"], "exchange_limit": attempt["exchange_limit"],
            "exchanges": rows}


def inspect_http(report, selector):
    number, attempt = _select_attempt(report.get("provider_attempts", ()), selector)
    if "http" not in attempt:
        raise ValueError("This trace does not contain opt-in HTTP observations")
    return {"provider_attempt_number": number, **attempt["http"]}


def format_http(report):
    from wairu.sessions.recorded_provider import format_native_input

    state = report["status"].replace("_", " ")
    lines = [f"HTTP exchanges · attempt {report['provider_attempt_number']} · {state}"]
    for row in report["exchanges"]:
        response = row["response"]
        status = f" · HTTP {response['status_code']}" if "status_code" in response else ""
        endpoint = _ENDPOINTS.get(row["request"].get("endpoint"))
        route = f" · {endpoint}" if endpoint else ""
        coding = response.get("content_encoding")
        encoding = f" · {coding} content encoding" if coding not in (None, "identity") else ""
        lines.append(f"Exchange {row['exchange']}{status}{encoding}{route}")
        for direction in ("request", "response"):
            part = row[direction]
            size = f" · {part['byte_count']} bytes" if "byte_count" in part else ""
            boundary = ""
            if (direction == "response" and "status_code" not in part
                    and part["state"] in ("failed", "cancelled", "unavailable")):
                boundary = " · no response headers observed"
            lines.append(f"  {direction.capitalize()} · {part['state']}{size}{boundary}")
        if catalog := row["request"].get(WIRE_TOOL_CATALOG):
            lines.extend(format_tool_catalog(catalog))
        if native := format_native_input(row.get("native_input")):
            lines.append(f"  Prepared wire input · {native}")
    if report["missing_observations"]:
        lines.append(f"{report['missing_observations']} missing HTTP observations")
    if report["exchange_limit"]:
        lines.append("HTTP exchange capture limit reached")
    return "\n".join(lines)
