"""Profile the independent clocks of recorded provider requests."""

from math import ceil

from wairu.sessions.journal import format_elapsed_us

_STAGES = {
    "dispatch_to_first_resolution": ("Dispatch to first observed route resolution", "requests"),
    "resolution_to_adapter": ("Route resolution to adapter entry", "observed_routes"),
    "adapter_to_finish": ("Adapter entry to route finish", "observed_routes"),
    "route_queue_to_admission": ("Observed route wait to slot grant", "observed_routes"),
    "route_queue_to_exit": ("Observed route wait to exit before grant", "observed_routes"),
    "adapter_to_first_payload": ("Adapter entry to first observed model payload", "observed_routes"),
    "http_to_headers": ("HTTP request to headers", "observed_http_exchanges"),
    "headers_to_body_sample": ("HTTP headers to first observed body sample", "observed_http_exchanges"),
    "body_sample_to_end": ("HTTP first observed body sample to end", "observed_http_exchanges"),
    "http_to_end": ("HTTP request to end", "observed_http_exchanges"),
}
_OPTIONAL_STAGES = {"route_queue_to_admission", "route_queue_to_exit", "adapter_to_first_payload"}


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


def provider_latency_profile(requests, checkpoints):
    """Aggregate only validated observations from the turn's own journal snapshot."""
    coverage = dict(requests=len(requests), requests_with_routes=0, observed_routes=0, retained_routes=0,
                    routes_with_http_observations=0, observed_http_exchanges=0, http_observation_gaps=0,
                    routes_with_http_limit=0)
    samples = {name: [] for name in _STAGES}
    for request in requests:
        sequence, step = request["request_sequence"], request["step"]
        checkpoint = checkpoints.get(sequence)
        if checkpoint is None or checkpoint["step"] != step:
            continue
        routes = checkpoint["routes"]
        observed = checkpoint["observed_routes"]
        coverage["requests_with_routes"] += bool(routes)
        coverage["observed_routes"] += observed
        coverage["retained_routes"] += len(routes)
        for position, route in enumerate(routes, 1):
            coordinate = {
                "request_sequence": sequence, "step": step, "route_position": position,
                "instance": route["instance"], "model": route["model"], "route_outcome": route["outcome"],
            }
            timing = route.get("dispatch_timing", {})
            if position == 1 and len(routes) == observed and "resolved_ns" in timing:
                samples["dispatch_to_first_resolution"].append({**coordinate, "elapsed_ns": timing["resolved_ns"]})
            phases = {row["phase"]: row["elapsed_ns"] for row in route.get("phases", ())}
            if (entry := phases.get("adapter_entered")) is not None:
                samples["resolution_to_adapter"].append({**coordinate, "elapsed_ns": entry})
                if (tail := _interval(entry, phases.get("finished"))) is not None:
                    samples["adapter_to_finish"].append({**coordinate, "elapsed_ns": tail})
            client = route.get("client_timing", {})
            if (wait := client.get("queue_wait")) and "end_ns" in wait:
                name = "route_queue_to_admission" if wait["state"] == "admitted" else "route_queue_to_exit"
                samples[name].append({**coordinate, "elapsed_ns": wait["end_ns"] - wait["queued_ns"]})
            if payload := client.get("first_payload"):
                samples["adapter_to_first_payload"].append({
                    **coordinate, "elapsed_ns": payload["at_ns"] - timing["adapter_entered_ns"],
                    "payload_kinds": payload["kinds"],
                })
            _observe_http(route, coordinate, samples, coverage)
    stages = {}
    for name, (_, population) in _STAGES.items():
        rows = samples[name]
        durations = sorted(row["elapsed_ns"] for row in rows)
        measured = len(rows)
        stages[name] = {
            "measured": measured, "possible": coverage[population],
            "p50_ns": durations[ceil(measured * .50) - 1] if measured else None,
            "p95_ns": durations[ceil(measured * .95) - 1] if measured else None,
            "longest": max(rows, key=lambda row: row["elapsed_ns"], default=None),
        }
    return {"coverage": coverage, "stages": stages}


def provider_latency_rows(profile):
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
    for name, (label, _) in _STAGES.items():
        timing = profile["stages"][name]
        if not timing["possible"] or (name in _OPTIONAL_STAGES and not timing["measured"]):
            continue
        detail = f"{timing['measured']:,}/{timing['possible']:,} measured"
        if longest := timing["longest"]:
            p50, p95 = (format_elapsed_us(timing[key] // 1_000) for key in ("p50_ns", "p95_ns"))
            selector = f"request #{longest['request_sequence']} route {longest['route_position']}"
            if "exchange" in longest:
                selector += f" exchange #{longest['exchange']}"
            duration = format_elapsed_us(longest["elapsed_ns"] // 1_000)
            detail += f" · p50 {p50} · p95 {p95} · longest {duration} at {selector}"
        rows.append((label, detail))
    return rows
