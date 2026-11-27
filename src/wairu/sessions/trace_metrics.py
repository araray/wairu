"""Summarize measured trace intervals and provider outcomes across captures."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from wairu.sessions.trace_catalog import RecordedTrace, recorded_traces
from wairu.sessions.trace_export import SHAREABLE_HTTP_SCHEMA, SHAREABLE_SCHEMA, read_trace_report
from wairu.sessions.trace_follow import TraceSourceChanged, open_capture
from wairu.sessions.trace_timing import _LABELS, TraceTiming

_MAX_CAPTURES = 16
_MAX_BYTES = 64 * 1024 * 1024
_ROUTE_KEYS = ("provider", "configured_instance", "model", "destination_revision")
_TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")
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

    def report(self):
        return {"attempts": sum(self.outcomes.values()), "outcomes": dict(sorted(self.outcomes.items())),
                "statuses": dict(sorted(self.statuses.items())), "fallback_attempts": self.fallbacks}

    def route(self, identity):
        return {
            **dict(zip(_ROUTE_KEYS, identity, strict=True)), **self.report(),
            "resolution_to_finish": _distribution(self.durations),
            "tokens": {key: {"reported": self.token_reports[key], "total": self.tokens.get(key)} for key in _TOKEN_KEYS},
        }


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
    phases, routes = defaultdict(list), defaultdict(_AttemptMetrics)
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
                report = read_trace_report(stream, on_record=timing.observe, extent=info.st_size)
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
            if run in runs:
                capture["state"] = "duplicate"
                continue
            runs.add(run)
        files.add(identity)
        kind = "shareable" if portable else "native"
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
        capture.update(state="read", kind=kind, closed=report["closed"], attempts=len(observations),
                       missing_file_events=coverage["missing_file_events"] if portable else report["missing_events"],
                       missing_provider_observations=missing, provider_unavailable_calls=unavailable)
        if portable:
            capture["timing"] = "redacted"
            continue
        if timing.clock_invalid:
            capture["timing"] = "invalid_clock"
            continue
        capture["timing"] = "observed"
        for key, windows in timing.windows().items():
            phases[key].extend(span[1] - span[0] if span else None for _, span in windows)
    route_rows = [stats.route(identity) for identity, stats in routes.items()]
    route_rows.sort(key=lambda row: (-row["attempts"], *(row[key] or "" for key in _ROUTE_KEYS)))
    return {
        "schema": "wairu.trace.metrics.v1", "scope": scope, "captures": captures,
        "provider_attempts": {kind: stats.report() for kind, stats in attempts.items()},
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
    if report["timing"]:
        lines.append("Observed timing distributions")
        lines.extend(f"  {_LABELS[key]} · {_timing_text(stats)}" for key, stats in report["timing"].items())
    if report["routes"]:
        lines.append("Native routes · resolution to finish")
        for row in report["routes"]:
            route = f"{row['configured_instance'] or row['provider'] or 'unknown'}:{row['model'] or 'unknown'}"
            if row["destination_revision"]:
                route += f" · destination {row['destination_revision'][:8]}"
            lines.append(f"  {route} · {_outcome_text(row)} · {_timing_text(row['resolution_to_finish'])}")
            tokens = [
                f"{values['total']:,} {label} ({values['reported']}/{row['attempts']} reported)"
                for key, label in zip(_TOKEN_KEYS, ("input", "output", "cached input"), strict=True)
                if (values := row["tokens"][key])["reported"]
            ]
            if tokens:
                lines.append("    Tokens · " + " · ".join(tokens))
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
