"""Summarize measured trace intervals and provider outcomes across captures."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from wairu.sessions.spending import format_usd
from wairu.sessions.trace_catalog import RecordedTrace, recorded_traces
from wairu.sessions.trace_export import SHAREABLE_HTTP_SCHEMA, SHAREABLE_SCHEMA, read_trace_report
from wairu.sessions.trace_follow import TraceSourceChanged, open_capture
from wairu.sessions.trace_timing import _LABELS, TraceTiming

_MAX_CAPTURES = 16
_MAX_BYTES = 64 * 1024 * 1024
_ROUTE_KEYS = ("provider", "configured_instance", "model", "destination_revision")
_ADOPTED_ROUTE_KEYS = (*_ROUTE_KEYS, "reasoning_effort")
_TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")
_SETTLED_KEYS = ("prompt_tokens", "completion_tokens")
_USAGE = "Use /trace metrics FILE [FILE ...] or /trace metrics --recent [--limit N]."


def _distribution(values):
    samples = sorted(value for value in values if value is not None)
    count = len(samples)
    stats = {"measured": count, "unmeasured": len(values) - count}
    if count:
        stats.update(
            min_ns=samples[0], p50_ns=samples[(50 * count - 1) // 100],
            p95_ns=samples[(95 * count - 1) // 100], max_ns=samples[-1], sum_ns=sum(samples),
        )
    return stats


class _AttemptMetrics:
    def __init__(self):
        self.outcomes, self.statuses = Counter(), Counter()
        self.fallbacks = 0
        self.durations = []
        self.tokens, self.token_reports = Counter(), Counter()
        self.first_text, self.first_text_pending = [], 0

    def observe(self, row, *, route=False):
        self.outcomes[row["outcome"]] += 1
        if (code := row.get("status_code")) is not None:
            self.statuses[str(code)] += 1
        self.fallbacks += row["route_ordinal"] > 1
        if route:
            self.durations.append(row.get("duration_ns"))
            for key in _TOKEN_KEYS:
                if key in row:
                    self.tokens[key] += row[key]
                    self.token_reports[key] += 1

    def observe_first_text(self, samples, *, pending=0):
        self.first_text.extend(samples)
        self.first_text_pending += pending

    def report(self):
        return {"attempts": sum(self.outcomes.values()), "outcomes": dict(sorted(self.outcomes.items())),
                "statuses": dict(sorted(self.statuses.items())), "fallback_attempts": self.fallbacks}

    def route(self, identity):
        row = {
            **dict(zip(_ROUTE_KEYS, identity, strict=True)), **self.report(),
            "resolution_to_finish": _distribution(self.durations),
            "tokens": {key: {"reported": self.token_reports[key], "total": self.tokens.get(key)} for key in _TOKEN_KEYS},
        }
        if self.first_text or self.first_text_pending:
            row["first_stream_text"] = _distribution([*self.first_text, *(None,) * self.first_text_pending])
        return row


def _route_first_stream_text(timing, observations, coverage):
    """Split native host first streamed text samples across the exact routes.

    Every native streaming observation enters its route's measured or unmeasured
    denominator exactly once per capture-local host attempt. A sample is passed
    through only when one ordinal-1 returned streaming route with observed
    resolved and finished phases, complete provider coverage and no matching
    unavailable observer shares that attempt with a valid host clock and first
    text interval. Buffered observations can only add ambiguity, council
    participant rows never inherit timing and the global host summary remains
    independent.
    """
    delivered = {} if timing.clock_invalid else timing.first_stream_text_samples()
    unavailable = {row["attempt"] for row in coverage.get("unavailable_calls", ())}
    clean = coverage.get("missing_observations") == 0
    counts = Counter(item["attempt"] for item in observations)
    measured, unmeasured = defaultdict(list), Counter()
    for item in observations:
        # A buffered attempt owns a host sample that belongs to no route.
        if not item.get("streaming"):
            continue
        identity = tuple(item.get(key) for key in _ROUTE_KEYS)
        sample = delivered.get(item["attempt"]) if (
            clean and item["attempt"] not in unavailable
            and counts[item["attempt"]] == 1
            and item.get("streaming") and "participant" not in item
            and item.get("route_ordinal") == 1
            and item.get("outcome") == "returned"
            and "resolved" in item.get("phases", ()) and item.get("finished")
        ) else None
        if sample is not None:
            measured[identity].append(sample)
        else:
            unmeasured[identity] += 1
    return measured, unmeasured


def _adopted_totals(replies):
    return {
        "requests": len(replies),
        "with_provider_observation": sum(observed for _, observed in replies),
        "usage": {key: sum(reply["usage"][key] for reply, _ in replies) for key in _SETTLED_KEYS},
        "settled_nano_usd": sum(reply["settled_nano_usd"] for reply, _ in replies),
    }


def _provider_observation_key(run, attempt):
    return run, attempt["attempt"], attempt["provider_attempt"]


class _AdoptedReplyMetrics:
    def __init__(self):
        self.requests = {}
        self.conflicts = set()
        self.unconfirmed = defaultdict(set)

    def observe(self, report):
        for attempt in report.get("provider_attempts", ()):
            if adoption := attempt.get("reply_adoption"):
                self._observe(report["turn_id"], adoption, observed=True)
                if attempt["outcome"] == "unconfirmed":
                    key = report["turn_id"], adoption["request_sequence"]
                    self.unconfirmed[key].add(_provider_observation_key(report["run"], attempt))
        for adoption in report.get("earlier_reply_adoptions", ()):
            self._observe(report["turn_id"], adoption, observed=False)

    def _observe(self, turn, adoption, *, observed):
        key = turn, adoption["request_sequence"]
        if key in self.conflicts:
            return
        previous, prior_observed = self.requests.get(key, (adoption, False))
        if previous != adoption:
            del self.requests[key]
            self.conflicts.add(key)
        else:
            self.requests[key] = adoption, observed or prior_observed

    def report(self):
        if not (self.requests or self.conflicts):
            return None
        grouped = defaultdict(list)
        replies = list(self.requests.values())
        for adoption, observed in replies:
            grouped[tuple(adoption["route"][key] for key in _ADOPTED_ROUTE_KEYS)].append((adoption, observed))
        routes = [
            {**dict(zip(_ADOPTED_ROUTE_KEYS, identity, strict=True)), **_adopted_totals(rows)}
            for identity, rows in grouped.items()
        ]
        routes.sort(key=lambda row: (-row["requests"], *(row[key] or "" for key in _ADOPTED_ROUTE_KEYS)))
        return {
            **_adopted_totals(replies),
            "conflicting_requests": len(self.conflicts),
            "routes": routes,
        }

    def resolved_unconfirmed(self, observations):
        resolved = {row for key in self.requests for row in self.unconfirmed.get(key, ())}
        return len(observations & resolved)


class _AccountingMetrics:
    def __init__(self):
        self.lookups = 0
        self.statuses, self.sources = Counter(), Counter()

    def observe(self, rows):
        for row in rows:
            self.lookups += row["lookups"]
            self.statuses.update(row["http_status"])
            self.sources.update(row["sources"])

    def report(self):
        return {"lookups": self.lookups, "sources": dict(sorted(self.sources.items())),
                "http_status": dict(sorted(self.statuses.items()))}


def inspect_trace_metrics(paths=(), *, conversation=None, limit=None):
    """Read bounded extents and preserve unavailable, interrupted and redacted evidence."""
    if conversation is None:
        if not 1 <= len(paths) <= _MAX_CAPTURES or limit is not None:
            raise ValueError(f"Choose 1 to {_MAX_CAPTURES} captures. A limit applies only to saved conversations.")
        scope = "explicit files"
    else:
        if paths or (limit is not None and not 1 <= limit <= _MAX_CAPTURES):
            raise ValueError(f"Choose a conversation and a limit from 1 to {_MAX_CAPTURES}, or explicit files.")
        paths = recorded_traces(conversation, limit=limit or _MAX_CAPTURES)
        scope = "recent conversation captures"
    captures = []
    attempts = {kind: _AttemptMetrics() for kind in ("native", "shareable")}
    accounting = defaultdict(_AccountingMetrics)
    adopted = _AdoptedReplyMetrics()
    phases, routes = defaultdict(list), defaultdict(_AttemptMetrics)
    unconfirmed = set()
    runs, files = set(), set()
    remaining = _MAX_BYTES
    for source in paths:
        saved = source if isinstance(source, RecordedTrace) else None
        path = saved.path if saved else Path(source).expanduser()
        capture = {"file": path.name}
        if saved:
            capture["run"] = saved.binding.run_id
        captures.append(capture)
        timing = TraceTiming()
        try:
            with open_capture(path, binding=saved.binding if saved else None) as (stream, info):
                identity = info.st_dev, info.st_ino
                if identity in files:
                    capture["state"] = "duplicate"
                    continue
                if info.st_size > remaining:
                    capture["state"] = "byte_limit"
                    continue
                remaining -= info.st_size
                report = read_trace_report(stream, on_record=timing.observe, extent=info.st_size, local_replies=True)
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
        if not portable:
            run = report["run"]
            if run is None:
                capture["state"] = "invalid"
                continue
            # A registered capture can verify settlement even if a copy
            # has already supplied the same run's wire observations.
            adopted.observe(report)
            if run in runs:
                capture["state"] = "duplicate"
                continue
            runs.add(run)
        files.add(identity)
        kind = "shareable" if portable else "native"
        if rows := report.get("accounting"):
            accounting[kind].observe(rows)
        observations = report["attempts"] if portable else report.get("provider_attempts", ())
        coverage = report["capture"] if portable else report.get("provider_capture", {})
        missing = coverage.get("missing_provider_observations" if portable else "missing_observations")
        unavailable = coverage.get("provider_unavailable_calls") if portable else (
            len(coverage["unavailable_calls"]) if "unavailable_calls" in coverage else None
        )
        for item in observations:
            attempts[kind].observe(item)
            if not portable:
                routes[tuple(item.get(key) for key in _ROUTE_KEYS)].observe(item, route=True)
                if item["outcome"] == "unconfirmed":
                    unconfirmed.add(_provider_observation_key(run, item))
        capture.update(state="read", kind=kind, closed=report["closed"], attempts=len(observations),
                       missing_file_events=coverage["missing_file_events"] if portable else report["missing_events"],
                       missing_provider_observations=missing, provider_unavailable_calls=unavailable)
        if portable:
            capture["timing"] = "redacted"
            continue
        measured, unmeasured = _route_first_stream_text(timing, observations, coverage)
        for identity, samples in measured.items():
            routes[identity].observe_first_text(samples)
        for identity, count in unmeasured.items():
            routes[identity].observe_first_text((), pending=count)
        if timing.clock_invalid:
            capture["timing"] = "invalid_clock"
            continue
        capture["timing"] = "observed"
        for key, windows in timing.windows().items():
            phases[key].extend(span[1] - span[0] if span else None for _, span in windows)
    route_rows = [stats.route(identity) for identity, stats in routes.items()]
    route_rows.sort(key=lambda row: (-row["attempts"], *(row[key] or "" for key in _ROUTE_KEYS)))
    settlements = adopted.report()
    verified = adopted.resolved_unconfirmed(unconfirmed)
    return {
        "schema": "wairu.trace.metrics.v1", "scope": scope, "captures": captures,
        "provider_attempts": {kind: stats.report() for kind, stats in attempts.items()},
        **({"accounting": {kind: stats.report() for kind, stats in sorted(accounting.items())}} if accounting else {}),
        **({"adopted_replies": settlements} if settlements is not None else {}),
        **({"native_unconfirmed": {"observations": len(unconfirmed), "verified_saved_replies": verified,
                                   "without_verified_reply": len(unconfirmed) - verified}} if unconfirmed else {}),
        "timing": {key: _distribution(phases[key]) for key in _LABELS if phases[key]},
        "routes": route_rows,
    }


def _timing_text(values):
    coverage = f"{values['measured']:,} measured · {values['unmeasured']:,} unmeasured"
    if not values["measured"]:
        return coverage
    return " · ".join(f"{label} {values[key] / 1_000_000:,.1f} ms" for label, key in (
        ("p50", "p50_ns"), ("p95", "p95_ns"), ("max", "max_ns"),
    )) + f" · {coverage}"


def _outcome_text(stats):
    detail = " · ".join(f"{count:,} {name.replace('_', ' ')}" for name, count in stats["outcomes"].items())
    return f"{stats['attempts']:,} attempts" + (f" · {detail}" if detail else "")


def _route_label(row):
    route = f"{row['configured_instance'] or row['provider'] or 'unknown'}:{row['model'] or 'unknown'}"
    if row["destination_revision"]:
        route += f" · destination {row['destination_revision'][:8]}"
    if effort := row.get("reasoning_effort"):
        route += f" · effort {effort}"
    return route


def _adopted_text(row):
    usage = row["usage"]
    label = "reply" if row["requests"] == 1 else "replies"
    return (f"{row['requests']:,} {label} · {usage['prompt_tokens']:,} input · "
            f"{usage['completion_tokens']:,} output · {format_usd(row['settled_nano_usd'])} settled")


def format_trace_metrics(report):
    captures = report["captures"]
    read = [row for row in captures if row["state"] == "read"]
    lines = [f"Trace metrics · {report['scope']} · {len(read)} of {len(captures)} captures read"]
    for row in captures:
        name = "".join(char if char.isprintable() else "?" for char in row["file"])
        if row["state"] != "read":
            lines.append(f"  {name} · {row['state'].replace('_', ' ')}")
        elif not row["closed"] or row["missing_file_events"] or row["missing_provider_observations"] != 0 or (
            row["provider_unavailable_calls"] or row["timing"] == "invalid_clock"
        ):
            state = "closed" if row["closed"] else "open or interrupted"
            provider = row["missing_provider_observations"]
            missing = f"{provider} missing provider observations" if provider is not None else "provider observations unavailable"
            lines.append(f"  {name} · {state} · {row['missing_file_events']} missing file events · {missing}")
            if row["provider_unavailable_calls"]:
                lines.append(f"    {row['provider_unavailable_calls']} calls without provider observations")
            if row["timing"] == "invalid_clock":
                lines.append("    Timing unavailable · elapsed clock moved backwards")
    for kind, stats in report["provider_attempts"].items():
        if any(row["kind"] == kind for row in read):
            redaction = " · timing and route identities redacted" if kind == "shareable" else ""
            lines.append(f"{kind.capitalize()} provider observations · {_outcome_text(stats)}"
                         f" · {stats['fallback_attempts']:,} fallback attempts{redaction}")
            if stats["statuses"]:
                lines.append("  " + " · ".join(f"HTTP {status} ({count:,})" for status, count in stats["statuses"].items()))
            if kind == "native" and (pending := report.get("native_unconfirmed")):
                lines.append(f"  Unconfirmed observations · {pending['verified_saved_replies']:,} with verified saved replies"
                             f" · {pending['without_verified_reply']:,} without verified replies in this report")
    for kind, stats in report.get("accounting", {}).items():
        sources = " · ".join(f"{count:,} {name}" for name, count in stats["sources"].items())
        lines.append(f"{kind.capitalize()} OpenRouter accounting · {stats['lookups']:,} lookups · {sources}")
        if stats["http_status"]:
            lines.append("  " + " · ".join(f"HTTP {status} ({count:,})" for status, count in stats["http_status"].items()))
    if settlements := report.get("adopted_replies"):
        lines.append(f"Verified saved replies · {_adopted_text(settlements)}")
        if earlier_only := settlements["requests"] - settlements["with_provider_observation"]:
            lines.append(f"  {earlier_only:,} linked to requests outside the selected captures")
        if conflicts := settlements["conflicting_requests"]:
            lines.append(f"  {conflicts:,} conflicting requests omitted")
        if len(settlements["routes"]) == 1:
            lines.append(f"  {_route_label(settlements['routes'][0])}")
        else:
            lines.extend(f"  {_route_label(row)} · {_adopted_text(row)}" for row in settlements["routes"])
    if report["timing"]:
        lines.append("Observed timing distributions")
        lines.extend(f"  {_LABELS[key]} · {_timing_text(stats)}" for key, stats in report["timing"].items())
    if report["routes"]:
        lines.append("Native routes · resolution to finish")
        for row in report["routes"]:
            lines.append(f"  {_route_label(row)} · {_outcome_text(row)} · {_timing_text(row['resolution_to_finish'])}")
            tokens = [
                f"{values['total']:,} {label} ({values['reported']}/{row['attempts']} reported)"
                for key, label in zip(_TOKEN_KEYS, ("input", "output", "cached input"), strict=True)
                if (values := row["tokens"][key])["reported"]
            ]
            if tokens:
                lines.append("    Tokens · " + " · ".join(tokens))
            if first := row.get("first_stream_text"):
                lines.append(f"    {_LABELS['first_stream_text']} · {_timing_text(first)}")
    return "\n".join(lines)


def trace_metrics_command(parts, *, conversation):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--recent", action="store_true")
    parser.add_argument("--limit", type=int)
    try:
        args, unknown = parser.parse_known_intermixed_args(parts)
    except argparse.ArgumentError as exc:
        raise ValueError(_USAGE) from exc
    if unknown or (args.recent and not conversation):
        raise ValueError(_USAGE)
    report = inspect_trace_metrics(args.paths, conversation=conversation if args.recent else None, limit=args.limit)
    return format_trace_metrics(report)
