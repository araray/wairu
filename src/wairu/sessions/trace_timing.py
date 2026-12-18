"""Account for paired observations on one private trace's monotonic clock."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

from wairu.sessions.trace_accounting import ACCOUNTING_LOOKUP, ACCOUNTING_PENDING
from wairu.sessions.trace_export import SHAREABLE_HTTP_SCHEMA, SHAREABLE_SCHEMA, read_trace_report
from wairu.sessions.trace_settlement import SETTLEMENT_EVENT, SETTLEMENT_LABELS
from wairu.sessions.trace_tool_calls import TraceBoundary, ToolTraceCall, observed_call, observed_interval

_HOST_ENDINGS = ("attempt.returned", "attempt.failed", ACCOUNTING_PENDING)
_HOST_ATTEMPT = {"attempt.started", *_HOST_ENDINGS}
_LABELS = {
    "model_request": "Host model requests",
    "first_stream_text": "First streamed text",
    "reply_to_tool_proposal": "Model return to first tool proposal",
    "reply_before_receipt": "Model return to receipt preparation",
    **SETTLEMENT_LABELS,
    "provider_adapter": "Provider attempts from adapter entry",
    "scheduled_adapter": "Scheduled buffered adapter windows",
    "schedule_release": "Provider schedule releases",
    "approval_wait": "Approval waits",
    "tool_invocation": "Tool invocations",
    "accounting_lookup": "OpenRouter accounting lookups",
    "accounting_recovery": "OpenRouter accounting recovery within a capture",
}


def _wall_time(intervals):
    total = until = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(until, start))
        until = max(until, end)
    return total


def _record_once(group, kind, boundary):
    group[kind] = boundary if kind not in group else None


def _closed_window(group, start, ending):
    ends = [group[kind] for kind in ending if kind in group]
    return observed_interval(group.get(start), ends[0]) if len(ends) == 1 else None


class TraceTiming:
    def __init__(self):
        self.last = self.gaps = 0
        self.last_elapsed = None
        self.clock_invalid = False
        self.opening = self.closing = None
        self.host, self.provider, self.tools = {}, {}, {}
        self.first_tool_proposals = {}
        self.accounting_lookups, self.accounting_recoveries = [], {}
        self.settlements = {}

    def observe(self, row):
        if self.clock_invalid:
            return
        sequence, kind = row["seq"], row["kind"]
        self.gaps += sequence - self.last - 1
        self.last = sequence
        boundary = TraceBoundary.read(row, self.gaps)
        if boundary is not None:
            if self.last_elapsed is not None and boundary.elapsed_ns < self.last_elapsed:
                self.clock_invalid = True
                return
            self.last_elapsed = boundary.elapsed_ns
        if kind == "run.started" and sequence == 1:
            self.opening = boundary
        elif kind == "run.closed":
            self.closing = boundary
        elif kind == "provider.observation":
            phases = self.provider.setdefault(row["provider_attempt"], {})
            _record_once(phases, row["phase"], boundary)
        elif kind == ACCOUNTING_LOOKUP:
            self._accounting_lookup(row, boundary)
        elif kind == SETTLEMENT_EVENT:
            reference = f"Step {row['step']} · receipt #{row['journal_seq']}"
            if row["recovered"]:
                reference += " · recovered"
            for phase, span in row["windows"].items():
                self.settlements.setdefault(phase, []).append((reference, span))
            if "attempt" in row:
                host = self.host.get(row["attempt"], {})
                start = host.get("attempt.returned") if _closed_window(host, "attempt.started", _HOST_ENDINGS) else None
                end = replace(boundary, elapsed_ns=row["windows"]["model_receipt"][0]) if boundary else None
                self.settlements.setdefault("reply_before_receipt", []).append((reference, observed_interval(start, end)))
        elif kind in _HOST_ATTEMPT and type(attempt := row.get("attempt")) is int and attempt > 0:
            group = self.host.setdefault(attempt, {})
            _record_once(group, kind, boundary)
            if kind != "attempt.started" and "first_stream_text_at_ns" in row:
                at = row["first_stream_text_at_ns"]
                sample = (
                    replace(boundary, elapsed_ns=at)
                    if boundary and type(at) is int and 0 <= at <= boundary.elapsed_ns else None
                )
                _record_once(group, "first_stream_text", sample)
        elif (call := observed_call(row)) is not None:
            self.tools.setdefault(call, ToolTraceCall(call)).observe(row, self.gaps)
            if kind == "call.proposed" and type(attempt := row.get("attempt")) is int and attempt > 0:
                self.first_tool_proposals.setdefault(attempt, boundary)

    def _accounting_lookup(self, row, boundary):
        request, elapsed = row["journal_seq"], row["lookup_ns"]
        span = None
        if boundary is not None and elapsed <= boundary.elapsed_ns:
            span = boundary.elapsed_ns - elapsed, boundary.elapsed_ns
        self.accounting_lookups.append((f"Request #{request} · {row['source']} lookup", span))
        if row["source"] == "dispatch":
            if row.get("status_code") in {404, 429} or row["outcome"] == "timed_out":
                _record_once(self.accounting_recoveries.setdefault(request, {}), "pending", boundary)
        else:
            recovery = self.accounting_recoveries.setdefault(request, {})
            if row["outcome"] == "received":
                _record_once(recovery, "received", boundary)

    def _host_windows(self):
        if self.clock_invalid:
            raise ValueError("The capture's elapsed clock moved backwards.")
        for attempt, row in self.host.items():
            interval = _closed_window(row, "attempt.started", _HOST_ENDINGS)
            sample = observed_interval(row.get("attempt.started"), row.get("first_stream_text")) if interval else None
            yield attempt, interval, sample

    def first_stream_text_samples(self):
        return {attempt: sample[1] - sample[0] for attempt, _, sample in self._host_windows() if sample is not None}

    def windows(self):
        groups = {key: [] for key in _LABELS}
        for attempt, interval, text in self._host_windows():
            groups["model_request"].append((f"Host attempt {attempt}", interval))
            if "first_stream_text" in self.host[attempt]:
                groups["first_stream_text"].append((f"Host attempt {attempt}", text))
        if not groups["first_stream_text"]:
            del groups["first_stream_text"]
        for attempt, proposal in self.first_tool_proposals.items():
            if attempt in self.host:
                group = self.host[attempt]
                span = (observed_interval(group.get("attempt.returned"), proposal)
                        if _closed_window(group, "attempt.started", _HOST_ENDINGS) else None)
                groups["reply_to_tool_proposal"].append((f"Host attempt {attempt}", span))
        if not groups["reply_to_tool_proposal"]:
            del groups["reply_to_tool_proposal"]
        for phase in ("reply_before_receipt", *SETTLEMENT_LABELS):
            if phase in self.settlements:
                groups[phase] = self.settlements[phase]
            else:
                del groups[phase]
        for number, row in enumerate(self.provider.values(), 1):
            reference = f"Provider attempt {number}"
            interval = _closed_window(row, "adapter_entered", ("finished",))
            groups["provider_adapter"].append((reference, interval))
            if "schedule_releasing" in row:
                adapter = _closed_window(row, "adapter_entered", ("schedule_releasing",))
                release = _closed_window(row, "schedule_releasing", ("finished",))
                groups["scheduled_adapter"].append((reference, adapter))
                groups["schedule_release"].append((reference, release))
        if not groups["schedule_release"]:
            del groups["scheduled_adapter"]
            del groups["schedule_release"]
        for call in self.tools.values():
            windows = call.intervals()
            reference = f"Tool call {call.call} · {call.tool}"
            if any(kind.startswith("approval.") for kind in call.boundaries):
                groups["approval_wait"].append((reference, windows["approval_wait_ns"]))
            if any(kind.startswith("effect.") for kind in call.boundaries):
                groups["tool_invocation"].append((reference, windows["invocation_ns"]))
        if self.accounting_lookups:
            groups["accounting_lookup"] = list(self.accounting_lookups)
        else:
            del groups["accounting_lookup"]
        if self.accounting_recoveries:
            groups["accounting_recovery"] = [
                (f"Request #{at}", observed_interval(row.get("pending"), row.get("received")))
                for at, row in self.accounting_recoveries.items()
            ]
        else:
            del groups["accounting_recovery"]
        return groups

    def report(self, trace):
        groups = self.windows()
        all_intervals = []
        categories = {}
        for key, candidates in groups.items():
            measured = [(label, span) for label, span in candidates if span is not None]
            spans = [span for _, span in measured]
            all_intervals.extend(spans)
            longest = sorted(measured, key=lambda row: row[1][0] - row[1][1])[:3]
            categories[key] = {
                "measured": len(measured), "unmeasured": len(candidates) - len(measured),
                "wall_ns": _wall_time(spans) if spans else None,
                "sum_ns": sum(end - start for start, end in spans) if spans else None,
                "longest": [{"reference": label, "start_ns": start, "end_ns": end, "duration_ns": end - start}
                            for label, (start, end) in longest],
            }

        observed_wall = _wall_time(all_intervals) if all_intervals else None
        capture_span = outside = None
        if self.opening and self.closing and self.opening.elapsed_ns <= self.closing.elapsed_ns:
            start, end = self.opening.elapsed_ns, self.closing.elapsed_ns
            capture_span = end - start
            if observed_wall is not None and all(start <= left <= right <= end for left, right in all_intervals):
                outside = capture_span - observed_wall
        observations = trace.get("provider_capture", {})
        return {
            "schema": "wairu.trace.timing.v1", "capture_closed": trace["closed"],
            "missing_events": trace["missing_events"],
            "missing_provider_observations": observations.get("missing_observations", 0),
            "unavailable_provider_calls": len(observations.get("unavailable_calls", ())),
            "capture_span_ns": capture_span,
            "observed_wall_ns": observed_wall,
            "outside_measured_windows_ns": outside,
            "categories": categories,
        }

    def augment(self, snapshot):
        """Attach timing to one browser snapshot without invalidating other observations."""
        if snapshot["schema"] not in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA):
            try:
                snapshot["timing"] = self.report(snapshot)
            except ValueError as exc:
                snapshot["timing_error"] = str(exc)
        return snapshot


def inspect_trace_timing(path: Path | BinaryIO, *, extent: int | None = None) -> dict:
    windows = TraceTiming()
    trace = read_trace_report(path, on_record=windows.observe, extent=extent)
    if trace["schema"] in (SHAREABLE_SCHEMA, SHAREABLE_HTTP_SCHEMA):
        raise ValueError("Timing breakdown requires the original private capture.")
    return windows.report(trace)


def format_trace_timing(report: dict) -> str:
    def time_label(value):
        return "unavailable" if value is None else f"{value / 1_000_000:,.1f} ms"

    lines = ["Trace timing", f"Capture span · {time_label(report['capture_span_ns'])}",
             f"Measured wall time · {time_label(report['observed_wall_ns'])}"]
    if report["outside_measured_windows_ns"] is not None:
        lines.append(f"Outside measured windows · {time_label(report['outside_measured_windows_ns'])}")
    if not report["capture_closed"]:
        lines.append("Capture open or interrupted")
    if report["missing_events"] or report["missing_provider_observations"]:
        lines.append(f"Missing observations · {report['missing_events']} capture events · "
                     f"{report['missing_provider_observations']} provider events")
    if report["unavailable_provider_calls"]:
        lines.append(f"Calls without provider observations · {report['unavailable_provider_calls']}")
    for key, data in report["categories"].items():
        lines.append(f"{_LABELS[key]} · {time_label(data['wall_ns'])} wall · {time_label(data['sum_ns'])} combined"
                     f" · {data['measured']} measured, {data['unmeasured']} unmeasured")
        lines.extend(f"  {row['reference']} · {time_label(row['duration_ns'])}" for row in data["longest"])
    return "\n".join(lines)
