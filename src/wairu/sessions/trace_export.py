"""Publish and inspect an allowlisted, portable trace without private join keys."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from io import BufferedReader
from itertools import pairwise
from pathlib import Path

from wairu.sessions.provider_failure import format_provider_status, valid_stream_error_status
from wairu.sessions.trace import (
    _ATTEMPT_SCHEMAS,
    _COUNCIL_KINDS,
    _COUNCIL_SCHEMA,
    _COUNCIL_STATUSES,
    _HTTP_SCHEMA,
    _KINDS,
    _PROVIDER_KINDS,
    _RECEIPT_KINDS,
    _SCHEMA,
    _TURN_SCHEMA,
    TracePrefix,
    format_trace,
    inspect_trace,
)
from wairu.sessions.trace_accounting import (
    ACCOUNTING_LOOKUP, ACCOUNTING_PENDING, LOOKUP_FIELDS, AccountingProjection, format_accounting, format_accounting_handoffs,
)
from wairu.sessions.trace_http import END_STATES, HTTP_KIND, MAX_EXCHANGES, PHASES
from wairu.sessions.trace_darwin import (
    DARWIN_STOP, DARWIN_UPDATE, OPTIONAL_UPDATE_FIELDS, STOP_FIELDS, UPDATE_FIELDS, DarwinTimeline, format_darwin_timeline,
)
from wairu.sessions.trace_provider import NATIVE_INPUT_PHASE, _OUTCOMES, _PHASE_ORDER

SHAREABLE_SCHEMA = "wairu.trace.shareable.v1"
SHAREABLE_HTTP_SCHEMA = "wairu.trace.shareable.v2"
_PREFIXES = tuple(f'{{"schema":"{schema}",'.encode("ascii") for schema in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA))
_DIGEST = re.compile(r"[a-f0-9]{64}")
_MAX_REPORT = 16 * 1024 * 1024
_MAX_EVENTS = 50_000
_MAX_NUMBER = 2**53 - 1
_COUNCIL_FIELDS = ("round", "brief_revision", "attempt", "ordinal")
_HOST_FIELDS = frozenset({"kind", "round", "brief_revision", "attempt", "ordinal"})


def _valid(condition):
    if not condition:
        raise ValueError("Invalid shareable trace evidence")


def _number(value, minimum=0):
    return type(value) is int and minimum <= value <= _MAX_NUMBER


def _exact(obj, keys):
    _valid(isinstance(obj, dict) and obj.keys() == set(keys))


def _member(value, options):
    return isinstance(value, str) and value in options


def _event_keys(kind):
    if kind == DARWIN_UPDATE:
        return (*UPDATE_FIELDS, *OPTIONAL_UPDATE_FIELDS)
    if kind == DARWIN_STOP:
        return STOP_FIELDS
    if kind == "provider.observation":
        return ("provider_attempt", "phase")
    if kind == "provider.unavailable":
        return ("host",)
    if kind == HTTP_KIND:
        return ("provider_attempt", "exchange", "http_phase", "status_code", "outcome")
    if kind == ACCOUNTING_LOOKUP:
        return ("accounting_attempt", *LOOKUP_FIELDS)
    if kind in _COUNCIL_KINDS:
        return (*_COUNCIL_FIELDS, "status")
    if kind.startswith(("call.", "approval.", "effect.")) and kind in _KINDS:
        return ("attempt", "call")
    if kind.startswith("attempt.") or kind == "round.rejected":
        return ("attempt",)
    return ()


def _host(scope):
    if role := scope.get("participant"):
        return {
            "kind": role, "round": scope["round"], "brief_revision": scope["brief_revision"],
            "attempt": scope["attempt"], **({"ordinal": scope["seat"]} if role == "seat" else {}),
        }
    return {"kind": "step", "attempt": scope["attempt"]}


def _validate_host(host, kind):
    _valid(isinstance(host, dict))
    role = host.get("kind")
    if kind == "council":
        _valid(_member(role, ("seat", "facilitator")))
        expected = _HOST_FIELDS if role == "seat" else _HOST_FIELDS - {"ordinal"}
    else:
        _valid(role == "step")
        expected = {"kind", "attempt"}
    _exact(host, expected)
    _valid(all(_number(host[key], 1) for key in expected - {"kind"}))


def _directions(phases, outcome, status, streaming):
    def direction(boundary, observed):
        return {
            "boundary": boundary, "representation": "semantic_metadata",
            "completeness": "partial" if observed else "missing", "payload": "withheld",
        }

    request = direction("normalized_adapter_input", "adapter_entered" in phases)
    response_boundary = "adapter_stream" if streaming else "adapter_response"
    response_observed = outcome == "returned" or (
        "stream_consumed" in phases if streaming else bool({"sdk_returned", "schedule_releasing"}.intersection(phases))
    )
    if not response_observed and status is not None:
        response_boundary, response_observed = "provider_error_status", True
    return {"request": request, "response": direction(response_boundary, response_observed)}


def _project(source):
    events, attempt_ids = [], {}
    accounting_ids = {}
    transport = []

    def on_record(row):
        if len(events) >= _MAX_EVENTS:
            raise ValueError(f"Shareable traces support up to {_MAX_EVENTS:,} observed events")
        kind = row["kind"]
        event = {"sequence": row["seq"], "kind": kind}
        if kind == "provider.observation":
            identifier = row["provider_attempt"]
            number = attempt_ids.setdefault(identifier, len(attempt_ids) + 1)
            event.update(provider_attempt=number, phase=row["phase"])
        elif kind == "provider.unavailable":
            event["host"] = _host(row)
        elif kind == HTTP_KIND:
            transport.append((event, row["provider_attempt"]))
            event.update({key: row[key] for key in _event_keys(kind) if key in row and key != "provider_attempt"})
        elif kind == ACCOUNTING_LOOKUP:
            event["accounting_attempt"] = accounting_ids.setdefault(row["journal_seq"], len(accounting_ids) + 1)
            event.update({key: row[key] for key in LOOKUP_FIELDS if key in row})
        else:
            event.update({key: row[key] for key in _event_keys(kind) if key in row})
        events.append(event)

    summary = inspect_trace(source, on_record=on_record)
    for event, identifier in transport:
        if identifier in attempt_ids:
            event["provider_attempt"] = attempt_ids[identifier]
    capture = summary.get("provider_capture")
    attempts, request_ids = [], {}
    for item in summary.get("provider_attempts", ()):
        request = request_ids.setdefault(item["provider_request"], len(request_ids) + 1)
        phases, outcome, status = item["phases"], item["outcome"], item.get("status_code")
        attempts.append({
            "number": attempt_ids[item["provider_attempt"]],
            "request": request, "route_ordinal": item["route_ordinal"], "host": _host(item),
            "phases": phases, "outcome": outcome, "status_code": status, "streaming": item["streaming"],
            "finished": item["finished"], "reservation_observed": "reservation_id" in item,
            "directions": _directions(phases, outcome, status, item["streaming"]),
            **({"status_source": item["status_source"]} if "status_source" in item else {}),
        })
    payload = {
        "source_schema": summary["schema"],
        "kind": "council" if "council_id" in summary else "darwin" if "darwin_timeline" in summary else "lite",
        "closed": summary["closed"],
        "capture": {
            "missing_file_events": summary["missing_events"],
            "missing_provider_observations": capture["missing_observations"] if capture is not None else None,
            "provider_unavailable_calls": len(capture["unavailable_calls"]) if capture is not None else None,
        },
        "attempts": attempts,
        "events": events,
    }
    _validate_payload(payload)
    return payload


def _validate_attempt(item, number, phases, kind):
    _valid(isinstance(item, dict))
    _exact({key: value for key, value in item.items() if key != "status_source"}, (
        "number", "request", "route_ordinal", "host", "phases", "outcome", "status_code", "streaming",
        "finished", "reservation_observed", "directions",
    ))
    _valid(all(_number(item[key], 1) for key in ("number", "request", "route_ordinal")))
    _valid(item["number"] == number and phases and item["phases"] == phases)
    _valid(all(_PHASE_ORDER[a] < _PHASE_ORDER[b] for a, b in pairwise(phases)))
    _validate_host(item["host"], kind)
    _valid(all(type(item[key]) is bool for key in ("streaming", "finished", "reservation_observed")))
    if item["streaming"]:
        if any(phase in phases for phase in ("budget_denied", "sdk_entered", "sdk_returned")):
            _valid(item["reservation_observed"])
    else:
        _valid(not any(phase in phases for phase in ("stream_opened", "stream_consumed")))
    _valid(item["finished"] == ("finished" in phases) and _member(item["outcome"], _OUTCOMES))
    _valid(item["finished"] or item["outcome"] == "unconfirmed")
    status = item["status_code"]
    _valid(status is None or (_number(status, 100) and status <= 599))
    if "status_source" in item:
        _valid(item["finished"] and item["streaming"] and item["outcome"] == "unconfirmed"
               and valid_stream_error_status(item))
    _valid(item["directions"] == _directions(phases, item["outcome"], status, item["streaming"]))


def _validate_payload(payload, *, accounting=None):
    _exact(payload, ("source_schema", "kind", "closed", "capture", "attempts", "events"))
    source, kind = payload["source_schema"], payload["kind"]
    _valid(_member(source, (_SCHEMA, _TURN_SCHEMA, _COUNCIL_SCHEMA, *_ATTEMPT_SCHEMAS)))
    _valid(_member(kind, ("lite", "council", "darwin")) and type(payload["closed"]) is bool)
    _valid(source in _ATTEMPT_SCHEMAS or (kind == "council") == (source == _COUNCIL_SCHEMA))
    capture, attempts, events = (payload[key] for key in ("capture", "attempts", "events"))
    _exact(capture, ("missing_file_events", "missing_provider_observations", "provider_unavailable_calls"))
    _valid(_number(capture["missing_file_events"]))
    _valid(isinstance(attempts, list) and isinstance(events, list) and 0 < len(events) <= _MAX_EVENTS)
    observed_provider = source in _ATTEMPT_SCHEMAS
    allowed = (_COUNCIL_KINDS | {"run.started", "run.closed", ACCOUNTING_LOOKUP}) if kind == "council" else _KINDS
    if source == _TURN_SCHEMA or (observed_provider and kind == "lite"):
        allowed |= _RECEIPT_KINDS | {ACCOUNTING_LOOKUP, ACCOUNTING_PENDING}
    if observed_provider:
        allowed |= _PROVIDER_KINDS
        _valid(all(_number(capture[key]) for key in ("missing_provider_observations", "provider_unavailable_calls")))
    else:
        _valid(not attempts and capture["missing_provider_observations"] is None
               and capture["provider_unavailable_calls"] is None)
    if source == _HTTP_SCHEMA:
        allowed |= {HTTP_KIND}
    darwin = None
    if kind == "darwin":
        _valid(observed_provider)
        allowed |= {DARWIN_UPDATE, DARWIN_STOP}
        darwin = DarwinTimeline()
    seq, unavailable = 0, 0
    phases = {}
    if accounting is None:
        accounting = AccountingProjection()
    for index, event in enumerate(events):
        _valid(isinstance(event, dict))
        name, number = event.get("kind"), event.get("sequence")
        _valid(_member(name, allowed) and _number(number, seq + 1))
        _valid((name == "run.started") == (index == 0) and (index != 0 or number == 1))
        _valid((name == "run.closed") == (payload["closed"] and index == len(events) - 1))
        seq = number
        _valid(event.keys() <= {"kind", "sequence", *_event_keys(name)})
        if darwin is not None:
            darwin.accept(event, number)
        if name == "provider.observation":
            attempt, phase = event.get("provider_attempt"), event.get("phase")
            _valid(_number(attempt, 1) and attempt <= len(attempts)
                   and _member(phase, (*_PHASE_ORDER, NATIVE_INPUT_PHASE)))
            _valid(attempt in phases or attempt == len(phases) + 1)
            lifecycle = phases.setdefault(attempt, [])
            if phase == NATIVE_INPUT_PHASE:
                _valid("finished" not in lifecycle)
            else:
                lifecycle.append(phase)
        elif name == "provider.unavailable":
            _validate_host(event.get("host"), kind)
            unavailable += 1
        elif name == HTTP_KIND:
            _validate_transport_marker(event, len(attempts))
        elif name == ACCOUNTING_LOOKUP:
            accounting.accept(event, portable=True)
        elif name == ACCOUNTING_PENDING:
            _valid(_number(event.get("attempt"), 1))
        elif name not in (DARWIN_UPDATE, DARWIN_STOP):
            for key in event.keys() - {"kind", "sequence", "status"}:
                _valid(_number(event[key], 0 if key == "attempt" and kind != "council" else 1))
            _valid("status" not in event or _member(event["status"], _COUNCIL_STATUSES))
    _valid(seq - len(events) == capture["missing_file_events"] and len(phases) == len(attempts))
    _valid(not observed_provider or unavailable == capture["provider_unavailable_calls"])
    requests = {}
    for number, item in enumerate(attempts, 1):
        _validate_attempt(item, number, phases[number], kind)
        request, route, host = (item[key] for key in ("request", "route_ordinal", "host"))
        old_route, old_host = requests.get(request, (0, host))
        _valid((request in requests or request == len(requests) + 1) and route > old_route and old_host == host)
        requests[request] = (route, host)
    return darwin.snapshot() if darwin is not None else None


def _validate_transport_marker(event, attempt_count):
    phase, exchange = event.get("http_phase"), event.get("exchange")
    attempt = event.get("provider_attempt")
    _valid(_member(phase, PHASES) and _number(exchange, 1) and exchange <= MAX_EXCHANGES + 1)
    _valid((phase == "exchange_limit") == (exchange == MAX_EXCHANGES + 1))
    _valid("provider_attempt" not in event or (_number(attempt, 1) and attempt <= attempt_count))
    if phase == "headers":
        status = event.get("status_code")
        _valid(_number(status, 100) and status <= 599 and "outcome" not in event)
    elif phase == "end":
        _valid(_member(event.get("outcome"), END_STATES) and "status_code" not in event)
    else:
        _valid("outcome" not in event and "status_code" not in event)


def _json(data, *, sort_keys=False):
    return json.dumps(data, sort_keys=sort_keys, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n"


def export_shareable_trace(source: Path, destination: Path) -> dict:
    """Validate and exclusively publish a local portable report."""
    payload = _project(source)
    data = _json(payload, sort_keys=True)
    if len(data) > _MAX_REPORT:
        raise ValueError("Shareable trace report exceeds 16 MiB")
    checksum = hashlib.sha256(data).hexdigest()
    header = {"schema": SHAREABLE_HTTP_SCHEMA if payload["source_schema"] == _HTTP_SCHEMA else SHAREABLE_SCHEMA,
              "sha256": checksum}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".wairu-trace-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(_json(header))
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {**header, **payload}


def _unique_fields(pairs):
    result = dict(pairs)
    _valid(len(result) == len(pairs))
    return result


def _load(data):
    try:
        return json.loads(data, object_pairs_hook=_unique_fields)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid shareable trace JSON") from exc


def _read_shareable(stream, extent=None):
    header_line = stream.readline(256 if extent is None else min(256, extent))
    header = _load(header_line)
    _exact(header, ("schema", "sha256"))
    checksum = header["sha256"]
    _valid(header["schema"] in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA)
           and isinstance(checksum, str) and _DIGEST.fullmatch(checksum))
    limit = _MAX_REPORT + 1 if extent is None else min(_MAX_REPORT + 1, extent - len(header_line))
    data = stream.read(limit)
    if (len(data) > _MAX_REPORT or not data.endswith(b"\n") or b"\n" in data[:-1]
            or (extent is not None and len(data) + len(header_line) != extent)):
        raise ValueError("Invalid shareable trace length")
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("Shareable trace checksum mismatch")
    payload = _load(data)
    accounting = AccountingProjection()
    darwin = _validate_payload(payload, accounting=accounting)
    _valid((header["schema"] == SHAREABLE_HTTP_SCHEMA) == (payload["source_schema"] == _HTTP_SCHEMA))
    return {
        **header, **payload, **({"darwin_timeline": darwin} if darwin is not None else {}),
        **({"accounting": lookups} if (lookups := accounting.snapshot()) else {}),
    }


def read_trace_report(
    path: Path | BufferedReader, *, include_context: bool = False, on_record: Callable[[dict], None] | None = None,
    extent: int | None = None, prefix: TracePrefix | None = None, local_replies: bool = False,
) -> dict:
    """Open a native trace or an exported report from the same entry point."""
    if extent is not None and extent < 0:
        raise ValueError("Invalid trace read extent")
    with (path.open("rb") if isinstance(path, Path) else nullcontext(path)) as stream:
        if stream.peek(max(map(len, _PREFIXES))).startswith(_PREFIXES):
            return _read_shareable(stream, extent)
        return inspect_trace(stream, include_context=include_context, on_record=on_record, extent=extent, prefix=prefix,
                             local_replies=local_replies)


def format_trace_report(report: dict) -> str:
    if report["schema"] not in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA):
        return format_trace(report)
    state = "closed" if report["closed"] else "open or interrupted"
    capture = report["capture"]
    lines = [f"Shareable trace · {report['kind']} · {state} · {capture['missing_file_events']} missing file events"]
    if timeline := report.get("darwin_timeline"):
        lines.append(format_darwin_timeline(timeline))
    if count := sum(event["kind"] == ACCOUNTING_PENDING for event in report["events"]):
        lines.append(format_accounting_handoffs(count))
    if accounting := report.get("accounting"):
        lines.append(format_accounting(accounting))
    provider_loss = capture["missing_provider_observations"]
    if provider_loss is None:
        lines.append("Provider observation unavailable in source trace")
    else:
        lines.append(f"{provider_loss} missing provider observations · "
                     f"{capture['provider_unavailable_calls']} calls without provider observation")
    for item in report["attempts"]:
        host = item["host"]
        if host["kind"] == "step":
            position = f"Model call {host['attempt']}"
        else:
            seat = f" {host['ordinal']}" if host["kind"] == "seat" else ""
            position = f"Round {host['round']} · {host['kind']}{seat} · attempt {host['attempt']}"
        status = format_provider_status(item)
        label = f"{position} · request {item['request']} · route {item['route_ordinal']} · {item['outcome']}"
        lines.append(f"{label} · {status}" if status else label)
        request, response = (item["directions"][direction]["completeness"] for direction in ("request", "response"))
        reservation = " · reservation observed" if item["reservation_observed"] else ""
        lines.append(f"  Semantic evidence · request {request} · response {response}{reservation}")
    counts = Counter(event["kind"] for event in report["events"])
    if counts[HTTP_KIND]:
        lines.append(f"{counts[HTTP_KIND]} HTTP boundary observations · bytes withheld")
    for kind, label in (
        ("approval.denied", "denied approvals"), ("effect.succeeded", "completed tool effects"),
        ("effect.failed", "failed tool effects"), ("effect.detached", "detached jobs"),
        ("effect.unconfirmed", "unconfirmed tool effects"), ("effect.reconciled", "reconciled effects"),
    ):
        if counts[kind]:
            lines.append(f"{counts[kind]} {label}")
    return "\n".join(lines)
