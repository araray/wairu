"""Profile the independent clocks of recorded provider requests."""

from collections import Counter, defaultdict
from math import ceil

from wairu.sessions.journal import format_elapsed_us

_STAGES = {
    "dispatch_to_first_resolution": ("Dispatch to first observed route resolution", "requests"),
    "resolution_to_adapter": ("Route resolution to adapter entry", "observed_routes"),
    "adapter_to_finish": ("Adapter entry to route finish", "observed_routes"),
    "route_queue_to_admission": ("Observed route wait to slot grant", "observed_routes"),
    "route_queue_to_exit": ("Observed route wait to exit before grant", "observed_routes"),
    "budget_admission": ("Shared budget admission", "observed_routes"),
    "adapter_to_first_payload": ("Adapter entry to first observed model payload", "observed_routes"),
    "adapter_to_stream_drain": ("Adapter entry to verified stream drain", "observed_routes"),
    "stream_drain_to_finish": ("Verified stream drain to route observation end", "observed_routes"),
    "http_to_headers": ("HTTP request to headers", "observed_http_exchanges"),
    "headers_to_body_sample": ("HTTP headers to first observed body sample", "observed_http_exchanges"),
    "body_sample_to_end": ("HTTP first observed body sample to end", "observed_http_exchanges"),
    "http_to_end": ("HTTP request to end", "observed_http_exchanges"),
}
_OPTIONAL_STAGES = {
    "route_queue_to_admission", "route_queue_to_exit", "adapter_to_first_payload",
    "adapter_to_stream_drain", "stream_drain_to_finish", "budget_admission",
}
_COORDINATION_TEXT_STAGES = (
    "route_queue_to_admission", "route_queue_to_exit", "budget_admission",
    "http_to_headers", "adapter_to_first_payload", "adapter_to_finish",
    "adapter_to_stream_drain", "stream_drain_to_finish",
)


def _interval(start, end):
    return end - start if start is not None and end is not None and start <= end else None


def _observe_http(route, coordinate, samples, coverage):
    wire = route.get("http")
    if not wire or wire["state"] != "observed":
        return
    coverage["routes_with_http_observations"] += 1
    coverage["http_observation_gaps"] += wire["missing"]
    coverage["routes_with_http_limit"] += wire["limited"]
    transfers = {row["exchange"]: row for row in route.get("http_transfers", ())}
    for row in wire["exchanges"]:
        coverage["observed_http_exchanges"] += 1
        exchange = row["exchange"]
        transfer = transfers.get(exchange, {})
        headers = transfer.get("headers_after_request_ns")
        first = transfer.get("body_sample_after_request_ns")
        end = row.get("duration_ns")
        reference = {**coordinate, "exchange": exchange, "http_outcome": row["outcome"]}
        if "status_code" in row:
            reference["status_code"] = row["status_code"]
        for name, value in (
            ("http_to_headers", headers), ("headers_to_body_sample", _interval(headers, first)),
            ("body_sample_to_end", _interval(first, end)), ("http_to_end", end),
        ):
            if value is not None:
                samples[name].append({**reference, "elapsed_ns": value})


class _LatencyProfile:
    def __init__(self):
        self.coverage = dict(requests=0, requests_with_routes=0, observed_routes=0, retained_routes=0,
                             routes_with_http_observations=0, observed_http_exchanges=0, http_observation_gaps=0,
                             routes_with_http_limit=0)
        self.samples = {name: [] for name in _STAGES}
        self.route_outcomes = Counter()
        self.queue_outcomes = Counter()

    def request(self, routes, observed):
        self.coverage["requests"] += 1
        self.coverage["requests_with_routes"] += bool(routes)
        self.coverage["observed_routes"] += observed
        self.coverage["retained_routes"] += routes

    def route(self, route, coordinate, *, first=False):
        self.route_outcomes[coordinate["route_outcome"]] += 1
        samples = self.samples
        timing = route.get("dispatch_timing", {})
        if first and "resolved_ns" in timing:
            samples["dispatch_to_first_resolution"].append({**coordinate, "elapsed_ns": timing["resolved_ns"]})
        phases = {row["phase"]: row["elapsed_ns"] for row in route.get("phases", ())}
        if (entry := phases.get("adapter_entered")) is not None:
            samples["resolution_to_adapter"].append({**coordinate, "elapsed_ns": entry})
            if (tail := _interval(entry, phases.get("finished"))) is not None:
                samples["adapter_to_finish"].append({**coordinate, "elapsed_ns": tail})
        client = route.get("client_timing", {})
        if wait := client.get("queue_wait"):
            self.queue_outcomes[wait["state"]] += 1
            if "end_ns" in wait:
                name = "route_queue_to_admission" if wait["state"] == "admitted" else "route_queue_to_exit"
                samples[name].append({**coordinate, "elapsed_ns": wait["end_ns"] - wait["queued_ns"]})
        if budget := route.get("budget_admission"):
            samples["budget_admission"].append({
                **coordinate, "elapsed_ns": budget["elapsed_ns"], "admission": budget["state"],
            })
        if payload := client.get("first_payload"):
            samples["adapter_to_first_payload"].append({
                **coordinate, "elapsed_ns": payload["at_ns"] - timing["adapter_entered_ns"],
                "payload_kinds": payload["kinds"],
            })
        if drain := route.get("stream_drain"):
            samples["adapter_to_stream_drain"].append({
                **coordinate, "elapsed_ns": drain["at_ns"] - timing["adapter_entered_ns"],
            })
            if "finish_ns" in drain:
                samples["stream_drain_to_finish"].append({
                    **coordinate, "elapsed_ns": drain["finish_ns"] - drain["at_ns"],
                })
        _observe_http(route, coordinate, samples, self.coverage)

    def report(self, *, coordination=False, grouped=False):
        stages = {}
        for name, (_, population) in _STAGES.items():
            if grouped and name == "dispatch_to_first_resolution":
                continue
            rows = self.samples[name]
            durations = sorted(row["elapsed_ns"] for row in rows)
            measured = len(rows)
            stages[name] = {
                "measured": measured, "possible": self.coverage[population],
                "p50_ns": durations[ceil(measured * .50) - 1] if measured else None,
                "p95_ns": durations[ceil(measured * .95) - 1] if measured else None,
                "longest": max(rows, key=lambda row: row["elapsed_ns"], default=None),
            }
        report = {"coverage": self.coverage, "stages": stages}
        if coordination:
            report.update(route_outcomes=dict(self.route_outcomes), queue_outcomes=dict(self.queue_outcomes))
        return report


def _profile(observations, *, coordination):
    total = _LatencyProfile()
    groups = defaultdict(_LatencyProfile)
    for request, checkpoint in observations:
        if checkpoint is None:
            total.request(0, 0)
            continue
        routes, observed = checkpoint["routes"], checkpoint["observed_routes"]
        total.request(len(routes), observed)
        route_counts = Counter()
        for position, route in enumerate(routes, 1):
            key = route["instance"], route["model"]
            outcome = "schedule_denied" if checkpoint.get("dispatch_refusal") else route["outcome"]
            coordinate = {**request, "route_position": position, "instance": key[0], "model": key[1], "route_outcome": outcome}
            total.route(route, coordinate, first=position == 1 and len(routes) == observed)
            if coordination:
                groups[key].route(route, coordinate)
                route_counts[key] += 1
        for key, count in route_counts.items():
            groups[key].request(count, count)
    report = total.report(coordination=coordination)
    if coordination:
        report["by_route"] = [
            {"instance": instance, "model": model, **group.report(coordination=True, grouped=True)}
            for (instance, model), group in sorted(groups.items())
        ]
    return report


def provider_latency_profile(requests, checkpoints):
    """Aggregate only validated observations from the turn's own journal snapshot."""
    def observations():
        for request in requests:
            sequence, step = request["request_sequence"], request["step"]
            checkpoint = checkpoints.get(sequence)
            yield {"request_sequence": sequence, "step": step}, (
                checkpoint if checkpoint is not None and checkpoint["step"] == step else None
            )

    return _profile(observations(), coordination=False)


def coordination_provider_latency(observations):
    """Profile scoped starts and their observations, preserving journal coordinates."""
    return _profile(observations, coordination=True)


def provider_latency_rows(profile, *, stages=_STAGES):
    coverage = profile["coverage"]
    if not coverage["requests"]:
        return []
    retained, observed = coverage["retained_routes"], coverage["observed_routes"]
    detail = (f"{coverage['requests_with_routes']:,}/{coverage['requests']:,} requests with routes · "
              f"{retained:,}/{observed:,} observed routes retained · "
              f"{coverage['observed_http_exchanges']:,} observed HTTP exchanges")
    if missing := coverage["http_observation_gaps"]:
        detail += f" · {missing:,} missing HTTP observations"
    if limited := coverage["routes_with_http_limit"]:
        detail += f" · {limited:,} routes reached the HTTP exchange limit"
    rows = [("Provider timing coverage", detail)]
    for name in stages:
        label, _ = _STAGES[name]
        timing = profile["stages"].get(name)
        if not timing or not timing["possible"] or (name in _OPTIONAL_STAGES and not timing["measured"]):
            continue
        detail = f"{timing['measured']:,}/{timing['possible']:,} measured"
        if longest := timing["longest"]:
            p50, p95 = (format_elapsed_us(timing[key] // 1_000) for key in ("p50_ns", "p95_ns"))
            selector = f"request #{longest['request_sequence']} route {longest['route_position']}"
            if "member" in longest:
                selector = f"member {longest['member']} g{longest['generation']} turn {longest['turn_id']} · {selector}"
                if "batch_id" in longest:
                    selector = f"batch {longest['batch_id'][:8]} · {selector}"
            elif "round" in longest:
                selector = f"round {longest['round']} {longest['participant']} · {selector}"
            if "exchange" in longest:
                selector += f" exchange #{longest['exchange']}"
            duration = format_elapsed_us(longest["elapsed_ns"] // 1_000)
            detail += f" · p50 {p50} · p95 {p95} · longest {duration} at {selector}"
        rows.append((label, detail))
    return rows


def coordination_latency_lines(profile, *, route_limit=None):
    lines = [f"{label} · {detail}" for label, detail in provider_latency_rows(profile, stages=())]
    if queued := profile["queue_outcomes"].get("queued", 0):
        lines.append(f"Route waits without a recorded end · {queued:,}")
    routes = profile["by_route"]
    for route in routes[:route_limit]:
        lines.append(f"Timing · {route['instance']}:{route['model']}")
        lines.extend(f"  {label} · {detail}" for label, detail in provider_latency_rows(
            route, stages=_COORDINATION_TEXT_STAGES,
        ))
    if route_limit is not None and len(routes) > route_limit:
        lines.append(f"{len(routes) - route_limit:,} more timing routes")
    return lines
