"""Search allowlisted trace metadata and reuse workspace predicates."""

from __future__ import annotations

import argparse
import operator
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from uuid import uuid4

from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.trace import TracePrefix
from wairu.sessions.trace_catalog import RecordedTrace, recorded_traces
from wairu.sessions.trace_export import SHAREABLE_HTTP_SCHEMA, SHAREABLE_SCHEMA, read_trace_report
from wairu.sessions.trace_follow import TraceSourceChanged, open_capture
from wairu.sessions.trace_http import HTTP_KIND
from wairu.sessions.trace_provider import _OUTCOMES, _PHASE_ORDER

_BUILTINS = {
    "context-refusals": ("required-input-tokens>0",),
    "failures": ("outcome=failed",),
    "fallbacks": ("route>1",),
    "rate-limits": ("http-status=429",),
    "http-rate-limits": ("exchange-status=429",),
    "unconfirmed": ("outcome=unconfirmed",),
}
_DIRECT = {
    "outcome": "outcome", "http-status": "status_code", "route": "route_ordinal",
    "provider": "provider", "instance": "configured_instance", "model": "model",
    "input-tokens": "prompt_tokens", "output-tokens": "completion_tokens", "cache-tokens": "cached_prompt_tokens",
    "tools": "tools", "required-input-tokens": "required_input_tokens",
}
_CONTEXT_BUDGET = {"estimated-input-tokens": "final_token_count", "estimated-capacity-tokens": "available_context_tokens"}
_HEADROOM = "estimated-headroom-tokens"
_WIRE = {"exchange-status", "request-bytes"}
_PRIVATE = (frozenset(_DIRECT) - {"outcome", "http-status", "route"}) | _CONTEXT_BUDGET.keys() | {
    "duration-ms", _HEADROOM, "request-bytes",
}
_NUMERIC = (_PRIVATE - {"provider", "instance", "model"}) | {"route", "http-status", "exchange-status"}
_FIELDS = frozenset(_DIRECT) | _CONTEXT_BUDGET.keys() | _WIRE | {"duration-ms", "phase", _HEADROOM}
_STATES = frozenset({"observed", "reconstructed", "unavailable", "redacted"})
_OPS = {"=": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_CLAUSE = re.compile(r"([a-z][a-z-]*)(<=|>=|!=|=|<|>)([^\s]+)")
_NAME = re.compile(r"[a-z][a-z0-9-]{0,47}")
_VALUE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/@+#-]{0,199}")
_CATEGORY = "trace-query"
_MAX_CAPTURES = 16
_MAX_BYTES = 64 * 1024 * 1024
_MAX_CLAUSES = 8
_MAX_RESULTS = 500


@dataclass(frozen=True)
class TraceSearch:
    report: dict
    snapshots: dict[int, dict]
    sources: dict[int, tuple[Path, tuple[int, str]]] = dataclass_field(default_factory=dict)


@dataclass(frozen=True)
class _Condition:
    field: str
    operation: str
    value: str | int
    state: bool = False

    def text(self):
        return f"{self.field}{self.operation}{'@' if self.state else ''}{self.value}"

    def evaluate(self, observed):
        state, value = observed
        if self.state:
            return state == self.value
        if state in {"redacted", "unavailable"}:
            return None
        if self.field == "phase":
            return self.value in value
        return _OPS[self.operation](value, self.value)


def _condition(text):
    match = _CLAUSE.fullmatch(text) if len(text) <= 256 else None
    if match is None or match[1] not in _FIELDS:
        raise ValueError("Use FIELD=VALUE, FIELD=@STATE or a known preset. See trace queries for fields.")
    field, operation, value = match.groups()
    if operation == "=" and value.startswith("@") and value[1:] in _STATES:
        return _Condition(field, operation, value[1:], state=True)
    if field in _NUMERIC:
        digits = value.removeprefix("-") if field == _HEADROOM else value
        if not (digits.isascii() and digits.isdecimal() and len(digits) <= 19 and abs(int(value)) <= 2**63 - 1):
            raise ValueError(f"{field} requires {'an integer' if field == _HEADROOM else 'a nonnegative integer'}")
        if field in _WIRE and operation == "!=":
            raise ValueError(f"Use equality or an ordered comparison for {field} on a recorded exchange")
        return _Condition(field, operation, int(value))
    if not _VALUE.fullmatch(value) or "://" in value:
        raise ValueError(f"Use a literal value for {field}")
    choices = _OUTCOMES if field == "outcome" else _PHASE_ORDER if field == "phase" else None
    if choices is not None and value not in choices:
        raise ValueError(f"Choose {field} from {', '.join(sorted(choices))}")
    allowed = {"="} if field == "phase" else {"=", "!="}
    if operation not in allowed:
        raise ValueError(f"Use {' or '.join(sorted(allowed))} with {field}")
    return _Condition(field, operation, value)


def _scope(workspace):
    root = str((Path.cwd() if workspace is None else Path(workspace)).resolve())
    return root, "trace-queries:" + contract_digest({"workspace": root})


def _replay_queries(journal, db, workspace, stream):
    header = db.execute("SELECT tail FROM streams WHERE id=? AND workspace=? AND category=?",
                        (stream, workspace, _CATEGORY)).fetchone()
    if header is None:
        return 0, {}
    queries = {}
    for event in journal.replay_in(db, workspace, _CATEGORY, stream):
        body, kind = event["body"], event["kind"]
        if body.get("version") != 1 or kind not in {"query.saved", "query.forgotten"}:
            raise ValueError("Unsupported trace query history")
        name = body["name"]
        if kind == "query.saved":
            clauses = [_condition(clause).text() for clause in body["where"]]
            queries[name] = {"name": name, "where": clauses, "revision": event["seq"]}
        else:
            queries.pop(name, None)
    return header["tail"], queries


def list_trace_queries(*, journal=None, workspace=None):
    journal = journal or default_journal()
    root, stream = _scope(workspace)
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            _, saved = _replay_queries(journal, db, root, stream)
    except (FileNotFoundError, UninitializedJournal):
        saved = {}
    return {
        "schema": "wairu.trace.queries.v1", "fields": sorted(_FIELDS),
        "states": sorted(_STATES), "builtins": {name: list(clauses) for name, clauses in _BUILTINS.items()},
        "queries": [saved[name] for name in sorted(saved)],
    }


def _resolve(where, saved):
    if len(where) > _MAX_CLAUSES:
        raise ValueError(f"Use at most {_MAX_CLAUSES} trace conditions")
    clauses = []
    for condition in where:
        if condition in _BUILTINS:
            clauses.extend(_BUILTINS[condition])
        elif condition.startswith("@"):
            if condition[1:] not in saved:
                raise ValueError("Unknown workspace trace query. Use trace queries to list saved names.")
            clauses.extend(saved[condition[1:]]["where"])
        else:
            clauses.append(condition)
    unique = list(dict.fromkeys(_condition(clause) for clause in clauses))
    if len(unique) > _MAX_CLAUSES:
        raise ValueError(f"A trace query can contain at most {_MAX_CLAUSES} distinct conditions")
    return unique


def save_trace_query(name, where, *, journal=None, workspace=None):
    return _change_query(name, where, journal=journal, workspace=workspace)


def forget_trace_query(name, *, journal=None, workspace=None):
    return _change_query(name, None, journal=journal, workspace=workspace)


def _change_query(name, where, *, journal, workspace):
    if not _NAME.fullmatch(name) or name in _BUILTINS:
        raise ValueError("Choose a workspace query name with lowercase letters, digits or hyphens")
    if where is not None and not where:
        raise ValueError("Supply at least one --where condition to save a query")
    journal = journal or default_journal()
    root, stream = _scope(workspace)
    if where is None and not any(row["name"] == name for row in list_trace_queries(journal=journal, workspace=root)["queries"]):
        raise ValueError("Unknown workspace trace query")
    with journal.transaction(write=True) as db:
        tail, saved = _replay_queries(journal, db, root, stream)
        if where is None and name not in saved:
            raise ValueError("Unknown workspace trace query")
        body = {"version": 1, "name": name}
        if where is not None:
            body["where"] = clauses = [condition.text() for condition in _resolve(where, saved)]
            if name in saved and clauses == saved[name]["where"]:
                return {"name": name, "where": clauses, "revision": saved[name]["revision"]}
        kind = "query.forgotten" if where is None else "query.saved"
        revision = journal.append_in_transaction(
            db, stream=stream, workspace=root, parent="trace-queries", category=_CATEGORY,
            expected_tail=tail, command=uuid4().hex, kind=kind, body=body,
        )
    return {key: value for key, value in body.items() if key != "version"} | {"revision": revision}


def _observe(item, field, portable, exchanges):
    if portable and field in _PRIVATE:
        return "redacted", None
    if field in _WIRE:
        values = [{"exchange": number, "value": row[field]} for number, row in exchanges.items() if field in row]
        return ("observed", values) if values else ("unavailable", None)
    if field == "phase":
        return "observed", item["phases"]
    if field == "duration-ms":
        elapsed = item.get("duration_ns")
        return ("reconstructed", elapsed // 1_000_000) if elapsed is not None else ("unavailable", None)
    if field in _CONTEXT_BUDGET or field == _HEADROOM:
        budget = item.get("context", {}).get("estimated_budget", {})
        if field == _HEADROOM:
            if all(key in budget for key in _CONTEXT_BUDGET.values()):
                return "reconstructed", budget["available_context_tokens"] - budget["final_token_count"]
            return "unavailable", None
        value = budget.get(_CONTEXT_BUDGET[field])
    else:
        value = item.get(_DIRECT[field])
    if field == "tools" and value is None:
        value = item.get("context", {}).get("tools", {}).get("total")
    if value is None:
        return "unavailable", None
    return ("reconstructed" if field == "outcome" and not item["finished"] else "observed"), value


def _portable_headers(report):
    attempts = defaultdict(dict)
    for event in report.get("events", ()):
        if (event["kind"] == HTTP_KIND and event["http_phase"] == "headers"
                and (attempt := event.get("provider_attempt")) is not None):
            rows = attempts[attempt]
            exchange = event["exchange"]
            rows[exchange] = {} if exchange in rows else {"exchange-status": event["status_code"]}
    return attempts


def _native_exchanges(item, file_gaps):
    transport = item.get("http", {})
    rows = {}
    for exchange in transport.get("exchanges", ()):
        values = {
            "exchange-status": exchange["response"].get("status_code"),
            "request-bytes": exchange["request"].get("byte_count"),
        }
        rows[exchange["exchange"]] = {key: value for key, value in values.items() if value is not None}
    partial = (not rows or not item["finished"] or file_gaps
               or transport.get("exchange_limit") or transport.get("missing_observations")
               or any(row["response"]["state"] == "unconfirmed" for row in transport.get("exchanges", ())))
    return rows, bool(partial)


def _match_exchanges(exchanges, conditions, partial):
    matching, undecided = [], partial
    for number, row in exchanges.items():
        results = [condition.evaluate(("observed", row[condition.field])) if condition.field in row else None
                   for condition in conditions]
        if False not in results:
            if None in results:
                undecided = True
            else:
                matching.append(number)
    return matching, (True if matching else None if undecided else False)


def find_trace_attempts(paths, where=(), *, offset=0, limit=50, journal=None, workspace=None,
                        recent=False, snapshots=None, sources=None):
    minimum = 0 if recent else 1
    if not minimum <= len(paths) <= _MAX_CAPTURES or offset < 0 or not 1 <= limit <= _MAX_RESULTS:
        raise ValueError(f"Choose 1 to {_MAX_CAPTURES} captures, a nonnegative offset and a limit of 1 to {_MAX_RESULTS}")
    saved = {}
    if any(clause.startswith("@") for clause in where):
        saved = {row["name"]: row for row in list_trace_queries(journal=journal, workspace=workspace)["queries"]}
    conditions = _resolve(where, saved)
    wire_conditions = [condition for condition in conditions if condition.field in _WIRE and not condition.state]
    attempt_conditions = [condition for condition in conditions if condition not in wire_conditions]
    fields = {condition.field for condition in conditions} | {"outcome", "http-status", "route", "model", "instance"}
    if recent:
        fields.add("duration-ms")
    fields = sorted(fields)
    inspect_wire = bool(_WIRE.intersection(fields))
    coverage = {field: Counter() for field in fields}
    rows, captures = [], []
    matched = undetermined = 0
    remaining_bytes = _MAX_BYTES
    for source, requested in enumerate(paths, 1):
        saved_trace = requested if isinstance(requested, RecordedTrace) else None
        path = saved_trace.path if saved_trace else Path(requested)
        capture = {"number": source, "file": path.name}
        binding = saved_trace.binding if saved_trace else None
        if saved_trace:
            capture.update(run=binding.run_id, turn=binding.turn_id, at=saved_trace.at)
        captures.append(capture)
        try:
            with open_capture(path.expanduser(), binding=binding) as (stream, info):
                if info.st_size > remaining_bytes:
                    capture["state"] = "byte_limit"
                    continue
                remaining_bytes -= info.st_size
                prefix = TracePrefix() if sources is not None else None
                report = read_trace_report(stream, extent=info.st_size, include_context=snapshots is not None, prefix=prefix)
        except TraceSourceChanged:
            capture["state"] = "binding_changed"
            continue
        except (ValueError, RecursionError):
            capture["state"] = "invalid"
            continue
        except (OSError, RuntimeError):
            capture["state"] = "unreadable"
            continue
        portable = report["schema"] in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA)
        if not portable and report.get("run") is None:
            capture["state"] = "invalid"
            continue
        attempts = report["attempts"] if portable else report.get("provider_attempts", ())
        health = report.get("capture", {}) if portable else report.get("provider_capture", {})
        file_gaps = health["missing_file_events"] if portable else report["missing_events"]
        provider_gaps = health.get("missing_provider_observations" if portable else "missing_observations")
        unavailable_calls = health.get("provider_unavailable_calls") if portable else (
            len(health["unavailable_calls"]) if "unavailable_calls" in health else None
        )
        capture.update(state="read", kind="shareable" if portable else "native", attempts=len(attempts),
                       closed=report["closed"], missing_file_events=file_gaps, missing_provider_observations=provider_gaps,
                       provider_unavailable_calls=unavailable_calls)
        public_exchanges = _portable_headers(report) if portable and "exchange-status" in fields else {}
        for number, item in enumerate(attempts, 1):
            exchanges, partial = {}, True
            if inspect_wire:
                if portable:
                    # The portable export withholds transport lane sequence/gap evidence.
                    exchanges = public_exchanges.get(number, {})
                else:
                    exchanges, partial = _native_exchanges(item, file_gaps)
            values = {field: _observe(item, field, portable, exchanges) for field in fields}
            for field, (state, _) in values.items():
                coverage[field][state] += 1
            results = [condition.evaluate(values[condition.field]) for condition in attempt_conditions]
            matching_exchanges = []
            if wire_conditions:
                matching_exchanges, wire_result = _match_exchanges(exchanges, wire_conditions, partial)
                results.append(wire_result)
            if False in results:
                continue
            if None in results:
                undetermined += 1
                continue
            matched += 1
            if matched > offset and len(rows) < limit:
                if snapshots is not None:
                    snapshots[source] = report
                if sources is not None:
                    sources[source] = path, prefix.checkpoint()
                rows.append({"capture": source, "attempt": number, "fields": {
                    field: {"state": state, "value": value} for field, (state, value) in values.items()
                }, **({"matching_exchanges": matching_exchanges} if matching_exchanges else {})})
    remaining = max(0, matched - offset - len(rows))
    result = {
        "schema": "wairu.trace.find.v1", "where": [condition.text() for condition in conditions],
        "captures": captures, "coverage": {key: dict(value) for key, value in coverage.items()},
        "matched": matched, "undetermined": undetermined, "matches": rows,
        "offset": offset, "next_offset": offset + len(rows) if remaining else None,
    }
    if recent:
        result["scope"] = "recent conversation captures"
    return result


def run_trace_query(action, paths=(), *, where=(), save=None, forget=None, offset=None, limit=None):
    if action == "queries":
        if paths or where or save is not None or offset is not None or limit is not None:
            raise ValueError("Use trace queries [--forget NAME]")
        if forget is not None:
            return {"forgotten": forget_trace_query(forget)}
        return list_trace_queries()
    if forget is not None:
        raise ValueError("Use trace queries --forget NAME")
    if save is not None:
        if paths or offset is not None or limit is not None:
            raise ValueError("Use trace find --save NAME --where CONDITION without capture paths or a result range")
        return {"saved": save_trace_query(save, where)}
    return find_trace_attempts(paths, where, offset=0 if offset is None else offset, limit=50 if limit is None else limit)


def _printable(text):
    return "".join(char if char.isprintable() else "?" for char in text)


def format_trace_query(report, *, include_matches=True):
    if saved := report.get("saved"):
        return f"Saved trace query @{saved['name']} · revision {saved['revision']}\n" + " and ".join(saved["where"])
    if forgotten := report.get("forgotten"):
        return f"Forgot trace query @{forgotten['name']}"
    if report["schema"] == "wairu.trace.queries.v1":
        lines = ["Trace queries", "", "Built-in predicates"]
        lines.extend(f"  {name} · {' and '.join(clauses)}" for name, clauses in report["builtins"].items())
        lines.extend(["", "Workspace predicates"])
        if report["queries"]:
            lines.extend(f"  @{query['name']} · {' and '.join(query['where'])}" for query in report["queries"])
        else:
            lines.append("  No saved queries")
        lines.extend(["", "Fields · " + ", ".join(report["fields"])])
        return "\n".join(lines)
    lines = [f"Trace search · {report['matched']} matches · {report['undetermined']} undetermined"]
    if "scope" in report:
        lines.append(f"Scope · {report['scope']} · {len(report['captures'])} captures")
    if report["where"]:
        lines.append("Where · " + " and ".join(report["where"]))
    for capture in report["captures"]:
        title = f"Capture {capture['number']} · {_printable(capture['file'])}"
        if "run" in capture:
            title = f"Capture {capture['number']} · {capture['at']} · /trace open {capture['run']}"
        if capture["state"] != "read":
            lines.append(f"{title} · {capture['state'].replace('_', ' ')}")
            continue
        state = "closed" if capture["closed"] else "open or interrupted"
        missing = capture["missing_provider_observations"]
        observed = "provider capture unavailable" if missing is None else f"{missing} missing provider observations"
        if unavailable := capture["provider_unavailable_calls"]:
            observed += f" · {unavailable} calls without provider capture"
        lines.append(f"{title} · {state} · {capture['attempts']} attempts · "
                     f"{capture['missing_file_events']} missing records · {observed}")
    for row in report["matches"] if include_matches else ():
        fields = []
        for name, evidence in row["fields"].items():
            value, state = evidence["value"], evidence["state"]
            if name in _WIRE and value:
                value = ", ".join(f"#{item['exchange']}={item['value']}" for item in value)
            elif isinstance(value, list):
                value = ", ".join(value)
            detail = state if value is None else f"{value} ({state})" if state != "observed" else str(value)
            fields.append(f"{name} {detail}")
        if exchanges := row.get("matching_exchanges"):
            fields.insert(0, "Matched exchanges " + ", ".join(map(str, exchanges)))
        lines.append(f"  {row['capture']}/{row['attempt']} · " + " · ".join(fields))
    if report["next_offset"] is not None:
        lines.append(f"Next results · --offset {report['next_offset']}")
    for field, counts in report["coverage"].items():
        if counts:
            lines.append(f"Coverage · {field} · " + ", ".join(f"{n} {state}" for state, n in sorted(counts.items())))
    return "\n".join(lines)


def trace_find_command(parts, *, conversation=None, interactive_recent=False):
    action, *args = parts
    parser = argparse.ArgumentParser(prog=f"/trace {action}", add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--where", action="append", default=[])
    parser.add_argument("--save")
    parser.add_argument("--forget")
    parser.add_argument("--offset", type=int)
    parser.add_argument("--limit", type=int)
    if action == "find":
        parser.add_argument("--recent", action="store_true")
    try:
        parsed, unknown = parser.parse_known_intermixed_args(args)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    if unknown:
        raise ValueError("Use /help trace for query options")
    if vars(parsed).pop("recent", False):
        if parsed.paths or parsed.save is not None or parsed.forget is not None:
            raise ValueError("Use /trace find --recent with predicates and an optional result range")
        captures = recorded_traces(conversation, limit=_MAX_CAPTURES)
        snapshots = {} if interactive_recent else None
        sources = {} if interactive_recent else None
        report = find_trace_attempts(
            captures, parsed.where, offset=0 if parsed.offset is None else parsed.offset,
            limit=50 if parsed.limit is None else parsed.limit, recent=True, snapshots=snapshots, sources=sources,
        )
        return TraceSearch(report, snapshots, sources) if snapshots is not None else format_trace_query(report)
    return format_trace_query(run_trace_query(action, **vars(parsed)))
