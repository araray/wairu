"""Compare measurements for two pinned worker results."""

from __future__ import annotations

from dataclasses import asdict
from math import fsum

from wairu.sessions.journal import format_elapsed_us, journal_elapsed_us
from wairu.sessions.swarm_assignments import recorded_worker_prompt
from wairu.sessions.swarm_timeline import swarm_batch_events, swarm_reader, swarm_timeline_in
from wairu.sessions.swarm_usage import _batch_usage_in, _totals
from wairu.sessions.swarm_view import read_worker_comparison
from wairu.sessions.usage import format_token_sources

_REQUEST_LIMIT = 12
_METRICS = (
    ("provider_input_tokens", "Provider input tokens"),
    ("peak_provider_input_tokens", "Peak provider input tokens"),
    ("provider_output_tokens", "Provider output tokens"),
    ("provider_fees_usd", "Provider fees (USD)"),
    ("estimated_cost_usd", "Estimated cost (USD)"),
    ("request_bytes", "HTTP request bytes"),
    ("peak_request_bytes", "Peak HTTP bytes per model start"),
    ("peak_estimated_input_tokens", "Peak estimated input tokens"),
    ("member_elapsed_us", "Member start to result"),
)


def _sample(values, possible, *, total=sum):
    return {"value": total(values) if values else None, "measured": len(values), "possible": possible}


def _request_bytes(observation):
    routes = observation.get("routes", ())
    if not routes or len(routes) != observation["observed_routes"]:
        return None
    total = 0
    for route in routes:
        http = route.get("http", {})
        if http.get("state") != "observed" or http.get("missing") or http.get("limited"):
            return None
        transfers = {row["exchange"]: row.get("request_bytes") for row in route.get("http_transfers", ())}
        exchanges = http["exchanges"]
        if not exchanges or any(transfers.get(row["exchange"]) is None for row in exchanges):
            return None
        total += sum(transfers[row["exchange"]] for row in exchanges)
    return total


def _request_row(event, observation, provider_usage, cut):
    routes = observation.get("routes", ())
    served = [route for route in routes if route["outcome"] == "returned"]
    estimate = served[0].get("prepared_context", {}) if len(served) == 1 else {}
    return {
        "turn_id": event["turn_id"], "sequence": event["sequence"], "iteration": event["iteration"],
        "step": event["step"], "pressure_sequence": event.get("pressure_sequence"),
        "request_bytes": _request_bytes(observation) if observation else None,
        "estimated_input_tokens": estimate.get("estimated_input_tokens"),
        "serving_route": {key: served[0][key] for key in ("instance", "model")} if len(served) == 1 else None,
        "provider_usage": {key: provider_usage[key] for key in ("prompt_tokens", "completion_tokens", "reported_cost_usd")
                           if key in provider_usage} if provider_usage else None,
        "rolling_cut": {key: cut[key] for key in ("sequence", "before_tokens", "after_tokens", "before_bytes",
                                                 "after_bytes", "watermark_bytes", "research_references") if key in cut} if cut else None,
    }


def _worker_metrics(db, journal, workspace, ref):
    receipt = swarm_reader(journal, db, workspace, ref.batch)
    events, manifest, roster, starts = swarm_batch_events(db, receipt, ref.ordinal)
    result = next((row for row in roster if row["sequence"] == ref.receipt), {})
    start = starts.get((ref.ordinal, ref.generation), {})
    if (result.get("kind") != "member.result"
            or (result.get("member"), result.get("generation"), result.get("start_sequence"))
            != (ref.ordinal, ref.generation, start.get("sequence"))):
        raise ValueError("Worker metrics do not match the selected result receipt.")
    elapsed = (journal_elapsed_us(events[start["sequence"] - 1]["at"], events[ref.receipt - 1]["at"])
               if start else None)
    observations = []
    identity, rows = _batch_usage_in(db, receipt, ref.ordinal, ref.generation, provider_requests=observations)
    selected = [row for row in rows if (row["member"], row["generation"]) == (ref.ordinal, ref.generation)]
    events = swarm_timeline_in(db, receipt, ref.ordinal, {})["worker_events"]
    cuts = {(row["turn_id"], row["sequence"]): row for row in events if row["kind"] == "context.worker_compacted"}
    routes = {(row["turn_id"], row["attempt_sequence"]): row for row in observations
              if row["generation"] == ref.generation}
    usage_by_start = {(row["turn_id"], row["start_sequence"]): row["provider_usage"]
                      for row in selected if row.get("token_source") == "provider"}
    requests = []
    for row in events:
        if row["kind"] == "attempt.started" and row["generation"] == ref.generation:
            key = row["turn_id"], row["sequence"]
            cut = cuts.get((row["turn_id"], row.get("pressure_sequence")))
            requests.append(_request_row(row, routes.get(key, {}), usage_by_start.get(key), cut))
    observed = [row["provider_usage"] for row in selected if row.get("token_source") == "provider"]
    prompt_tokens = [row["prompt_tokens"] for row in observed]
    wire_bytes = [row["request_bytes"] for row in requests if row["request_bytes"] is not None]
    # Buffered usage entries correspond to host starts. Guarded entries can
    # also include failed routes in a pool. Include uncovered starts either way.
    possible = max(len(selected), len(requests))
    totals = _totals(selected, identity["budget_id"] is not None)
    return {
        "worker": asdict(ref), "state": result["outcome"],
        "scope": "dispatch_generation", "origin": start.get("origin"),
        "host_requests": len(requests) if any(row["origin"] == start.get("origin") for row in events) else None,
        "usage": {key: totals[key] for key in ("input_tokens", "output_tokens", "usage_samples", "usage_entries",
                                              "token_sources", "settled", "held", "unconfirmed_hold")},
        "measurements": {
            "provider_input_tokens": _sample(prompt_tokens, possible),
            "peak_provider_input_tokens": _sample(prompt_tokens, possible, total=max),
            "provider_output_tokens": _sample([row["completion_tokens"] for row in observed], possible),
            "provider_fees_usd": _sample([row["reported_cost_usd"] for row in observed if "reported_cost_usd" in row],
                                         possible, total=fsum),
            "estimated_cost_usd": _sample([row["estimated_cost_usd"] for row in selected if "estimated_cost_usd" in row],
                                          possible, total=fsum),
            "request_bytes": _sample(wire_bytes, len(requests)),
            "peak_request_bytes": _sample(wire_bytes, len(requests), total=max),
            "peak_estimated_input_tokens": _sample(
                [row["estimated_input_tokens"] for row in requests if row["estimated_input_tokens"] is not None],
                len(requests), total=max,
            ),
            "member_elapsed_us": _sample([elapsed] if elapsed is not None else [], 1),
        },
        "requests": requests[:_REQUEST_LIMIT], "omitted_requests": max(0, len(requests) - _REQUEST_LIMIT),
    }, recorded_worker_prompt(manifest, manifest["items"][ref.ordinal - 1], ref.ordinal)


def read_swarm_metrics_comparison(journal, workspace, batch, left, right):
    selections = read_worker_comparison(journal, workspace, batch, left, right)
    with journal.transaction() as db:
        db.execute("BEGIN")
        (a, assignment_a), (b, assignment_b) = (
            _worker_metrics(db, journal, workspace, side.page.ref) for side in selections
        )
    deltas = {}
    for key, _ in _METRICS:
        before, after = (row["measurements"][key] for row in (a, b))
        if all(sample["measured"] == sample["possible"] and sample["value"] is not None
               for sample in (before, after)):
            deltas[key] = after["value"] - before["value"]
    return {"schema": "wairu.swarm.comparison.metrics.v1", "same_assignment": assignment_a == assignment_b,
            "left": a, "right": b, "deltas": deltas}


def format_swarm_metrics_comparison(report):
    def value(key, number):
        if number is None:
            return "unavailable"
        if key == "member_elapsed_us":
            return format_elapsed_us(number)
        if key in {"provider_fees_usd", "estimated_cost_usd"}:
            return f"${number:.6f}"
        return f"{number:,}"

    left, right = report["left"], report["right"]
    assignment = "same" if report["same_assignment"] else "different"
    lines = ["Compare swarm worker metrics", f"Recorded assignments · {assignment}",
             "Usage and wire measurements cover requests started in each selected generation."]
    for label, side in (("Left", left), ("Right", right)):
        ref = side["worker"]
        lines.append(f"{label} · {ref['batch']} · member {ref['ordinal']}@{ref['generation']} · "
                     f"result #{ref['receipt']} · {side['state'].replace('_', ' ')}")
        if side["host_requests"] is not None:
            lines.append(f"  {side['host_requests']:,} recorded model starts")
        if side["origin"] is not None and side["origin"] != ref["generation"]:
            lines.append(f"  Continued work from generation {side['origin']}")
        usage = side["usage"]
        if usage["usage_samples"]:
            lines.append(f"  Recorded usage · {usage['input_tokens']:,} in / {usage['output_tokens']:,} out "
                         f"· {format_token_sources(usage['token_sources'])}")
    lines.append("Measurements · left → right · measured/possible")
    for key, label in _METRICS:
        before, after = (side["measurements"][key] for side in (left, right))
        rendered = [f"{value(key, sample['value'])} ({sample['measured']}/{sample['possible']})"
                    for sample in (before, after)]
        delta = report["deltas"].get(key)
        change = f" · {'+' if delta >= 0 else '-'}{value(key, abs(delta))}" if delta is not None else ""
        lines.append(f"{label} · {rendered[0]} → {rendered[1]}{change}")
    for label, side in (("Left", left), ("Right", right)):
        for row in side["requests"]:
            wire = value("request_bytes", row["request_bytes"])
            estimate = value("estimated_input_tokens", row["estimated_input_tokens"])
            route = f" · {served['instance']}:{served['model']}" if (served := row["serving_route"]) else ""
            use = row["provider_usage"]
            observed = (f" · {use['prompt_tokens']:,} in / {use['completion_tokens']:,} out reported" if use else "")
            compacted = f" · rolling cut #{cut['sequence']}" if (cut := row["rolling_cut"]) else ""
            if cut and "before_bytes" in cut:
                compacted += f" ({cut['before_bytes']:,} → {cut['after_bytes']:,} estimated bytes)"
            lines.append(f"{label} · iteration {row['iteration'] + 1} · step {row['step'] + 1} "
                         f"· request #{row['sequence']}{route} · {wire} wire bytes · {estimate} estimated input tokens"
                         f"{observed}{compacted}")
        if side["omitted_requests"]:
            lines.append(f"{label} · {side['omitted_requests']:,} more requests · see swarm usage --attempts")
    return "\n".join(lines)
