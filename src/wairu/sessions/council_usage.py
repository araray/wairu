"""Attribute scoped ledger receipts and observed usage to a council."""

from __future__ import annotations

import inspect
import json
import re
from collections import Counter, defaultdict
from uuid import UUID

from wairu.sessions.council_history import conversation_councils_in
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.provider_latency import coordination_latency_lines, coordination_provider_latency
from wairu.sessions.recorded_provider import provider_outcomes_for_turn_in
from wairu.sessions.spending import BudgetLedger, format_usd
from wairu.sessions.usage import TokenDetails, UsageRoute, format_token_sources

_OWNER = re.compile(
    r"(?:revision/(?P<revision>[1-9][0-9]*)/)?round/(?P<round>[1-9][0-9]*)/"
    r"(?:seat/(?P<seat>[^/]+)|facilitator)(?:/attempt/(?P<attempt>[1-9][0-9]*))?"
    r"(?:/phase/(?P<phase>[1-9][0-9]*)(?:/retry/(?P<phase_attempt>[1-9][0-9]*))?/)?"
)
_HELD = frozenset({"reserved", "started", "unknown"})
_UNCONFIRMED = frozenset({"started", "unknown"})
_POSITION = ("round", "brief_revision", "role", "seat", "request_attempt")
OUTPUT_BUDGET_EXCEEDED = "output_budget_exceeded"


def measured_output_overrun(usage, generation) -> dict | None:
    """Compare the serving provider's counts with the actual request allowances."""
    if not usage or usage.get("token_source") != "provider" or not generation:
        return None
    total, limit = usage.get("completion_tokens"), generation.get("max_output_tokens")
    if type(total) is not int or total < 0 or type(limit) is not int or limit < 1:
        return None
    if total > limit:
        return {"component": "total", "reported_tokens": total, "limit": limit}
    reasoning = usage.get("reasoning_tokens")
    if generation.get("reasoning") == "separate" and type(reasoning) is int and 0 <= reasoning <= total:
        if reasoning > generation["reasoning_tokens"]:
            return {"component": "reasoning", "reported_tokens": reasoning, "limit": generation["reasoning_tokens"]}
        if total - reasoning > generation["answer_token_allowance"]:
            return {"component": "answer", "reported_tokens": total - reasoning,
                    "limit": generation["answer_token_allowance"]}
    return None


class CouncilUsageObservation:
    """Collect the terminal usage observation belonging to one council call."""

    def __init__(self):
        self.terminal = None

    def options(self, method, options):
        prior = options.get("attempt_observer")
        if prior is None:
            try:
                if "attempt_observer" not in inspect.signature(method).parameters:
                    return options
            except (TypeError, ValueError):
                return options

        def observe(event):
            phase = getattr(event, "phase", None)
            if phase == "resolved":
                self.terminal = None
            elif phase == "finished":
                from wairu.sessions.trace_provider import provider_fields

                self.terminal = None
                if getattr(event, "outcome", None) == "returned":
                    try:
                        self.terminal = provider_fields(event)
                    except ValueError:
                        pass
            return prior(event) if prior is not None else None

        return {**options, "attempt_observer": observe}

    def _serving_fields(self, usage, provider):
        fields = self.terminal
        expected = {"provider": provider, "configured_instance": getattr(usage, "configured_instance", None),
                    "model": usage.model}
        if fields is None or any(value is None or fields.get(key) != value for key, value in expected.items()):
            return None
        return fields

    def output_overrun(self, usage, provider, generation):
        fields = self._serving_fields(usage, provider)
        if fields is None:
            return None
        return measured_output_overrun({**fields, "token_source": "provider"}, generation)

    def spend_attempt(self, usage, provider):
        return (self._serving_fields(usage, provider) or {}).get("reservation_id")

    def counts(self, usage, provider, *, guarded):
        fields = self._serving_fields(usage, provider)
        if fields is None:
            return {}
        prompt, completion = fields.get("prompt_tokens"), fields.get("completion_tokens")
        if prompt is None or completion is None:
            return {}
        if guarded and (prompt, completion) != (usage.prompt_tokens, usage.completion_tokens):
            return {}
        counts = {"prompt_tokens": prompt, "completion_tokens": completion,
                  "total_tokens": prompt + completion, "token_source": "provider"}
        if (cached := fields.get("cached_prompt_tokens")) is not None and cached <= prompt:
            counts["cached_tokens"] = cached
        if "reasoning_tokens" in fields:
            counts["reasoning_tokens"] = fields["reasoning_tokens"]
        return counts


def council_owner_prefix(council_id: str) -> str:
    return f"council/{council_id}/"


def council_request_owner(council_id: str, number: int, *, revision: int | None, attempt: int,
                          seat: str | None = None) -> str:
    revision_prefix = f"revision/{revision}/" if revision is not None else ""
    participant = f"seat/{seat}" if seat is not None else "facilitator"
    suffix = f"/attempt/{attempt}" if attempt > 1 else ""
    return f"{council_owner_prefix(council_id)}{revision_prefix}round/{number}/{participant}{suffix}"


def _activity(row: dict, owner_prefix: str) -> dict:
    match = _OWNER.fullmatch(row["owner"].removeprefix(owner_prefix))
    position = {}
    if match:
        seat = match["seat"]
        position = {
            "round": int(match["round"]), "brief_revision": int(match["revision"] or 1),
            "seat": seat, "role": "facilitator" if seat is None else "seat",
            "request_attempt": int(match["attempt"] or 1),
            **({"model_call": int(match["phase"])} if match["phase"] else {}),
            **({"phase_attempt": int(match["phase_attempt"])} if match["phase_attempt"] else {}),
        }
    quote, state = row["quote"], row["state"]
    return {
        **position, "id": row["id"], "state": state,
        "provider": quote["provider"], "model": quote["model"],
        **({"instance": quote["configured_instance"]} if quote.get("configured_instance") else {}),
        "ceiling": row["ceiling"], "settled": row["settled"],
        "held": row["ceiling"] if state in _HELD else 0,
        "unconfirmed_hold": row["ceiling"] if state in _UNCONFIRMED else 0,
        "usage": (row["receipt"] or {}).get("usage"),
    }


def _observations(db, council_id, *, through=None, metered=False):
    events = db.execute(
        "SELECT seq, kind, body FROM events WHERE stream=? AND (? IS NULL OR seq<=?) "
        "AND kind IN ('seat.started', 'seat.returned', 'facilitator.started', 'facilitator.returned') ORDER BY seq",
        (council_id, through, through),
    )
    pending = {}
    observations = []
    for event in events:
        role, phase = event["kind"].split(".")
        body = json.loads(event["body"])
        record = body["record"] if event["kind"] == "seat.returned" else body
        number = body["round"] if role == "seat" else body["for_round"]
        seat, revision = record.get("seat"), body.get("brief_revision", 1)
        attempt = body.get("attempt", record.get("attempt", 1))
        key = (role, seat, number, revision, attempt)
        sequence = event["seq"]
        entry = {
            "round": number, "brief_revision": revision, "seat": seat, "role": role,
            "sequence": sequence, "request_attempt": attempt,
        }
        if isinstance(requested := record.get("requested"), str) and requested:
            entry["requested"] = requested
        if phase == "started":
            pending[key] = {**entry, "state": "unconfirmed", "usage": None, "started_sequence": sequence}
            continue
        if started := pending.pop(key, None):
            entry["started_sequence"] = started["sequence"]
            if "requested" in started:
                entry.setdefault("requested", started["requested"])
        if isinstance(resolved := record.get("resolved"), str):
            provider, _, model = resolved.partition(":")
            if provider and model:
                entry.update(provider=provider, model=model, instance=record.get("configured_instance"))
        if metered:
            if "started_sequence" not in entry:
                continue
            if "spend_attempt" in record:
                entry["spend_attempt"] = record["spend_attempt"]
            else:
                charge = record.get("pool_spend") or record.get("openrouter_spend")
                if isinstance(charge, dict) and "attempt" in charge:
                    entry["spend_attempt"] = charge["attempt"]
        observations.append({**entry, "state": record["status"], "usage": record.get("usage")})
    # A retry or redirect doesn't settle the preceding provider request. Its
    # original start remains visible until a return for that exact attempt.
    return sorted([*observations, *pending.values()], key=lambda row: row["sequence"])


def _total(rows: list[dict], metered: bool) -> dict:
    input_tokens = output_tokens = samples = 0
    details = TokenDetails()
    sources = Counter()
    for row in rows:
        if usage := row["usage"]:
            prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if type(prompt) is int and type(completion) is int and min(prompt, completion) >= 0:
                input_tokens += prompt
                output_tokens += completion
                samples += 1
                source = "ledger" if "id" in row else "provider" if usage.get("token_source") == "provider" else "recorded"
                sources[source] += 1
                if usage.get("token_source") == "provider":
                    details.merge(TokenDetails.observed(usage))
    return {
        "states": dict(Counter(row["state"] for row in rows)),
        "settled": sum(row["settled"] or 0 for row in rows) if metered else None,
        "held": sum(row["held"] for row in rows) if metered else None,
        "unconfirmed_hold": sum(row["unconfirmed_hold"] for row in rows) if metered else None,
        "usage_samples": samples, "input_tokens": input_tokens, "output_tokens": output_tokens,
        "token_sources": dict(sources),
        **({"cached_input_tokens": details.tokens["cached_tokens"], "cached_input_samples": details.samples["cached_tokens"]}
           if details.samples["cached_tokens"] else {}),
        **({"reasoning_tokens": details.tokens["reasoning_tokens"], "reasoning_samples": details.samples["reasoning_tokens"]}
           if details.samples["reasoning_tokens"] else {}),
    }


def council_observations_through(db, council_id, sequence):
    rows = _observations(db, council_id, through=sequence)
    return {"request_count": len(rows), **_total(rows, False)}


def _totals_by_route(rows, *, metered):
    groups = defaultdict(list)
    for row in rows:
        route = UsageRoute.observed(row.get("provider"), row.get("model"), row.get("instance"))
        groups[route].append(row)
    return {route: {"usage_entries": len(group), **_total(group, metered)} for route, group in groups.items()}


def _route_records(routes):
    return [
        {
            "provider": route.provider if route else None,
            "instance": route.instance if route else None,
            "model": route.model if route else None,
            **total,
        }
        for route, total in routes.items()
    ]


def _route_breakdown(rows, *, metered):
    source = "ledger_quote" if metered else "recorded_reply"
    return [{**row, "route_source": source if row["provider"] else "unavailable"}
            for row in _route_records(_totals_by_route(rows, metered=metered))]


def _summarize(rows, budget, *, number=None, details=False) -> dict:
    metered = budget is not None
    selected = [row for row in rows if number is None or row.get("round") == number]
    groups = {}
    keys = ("round", "brief_revision", "role", "seat")
    for row in selected:
        key = tuple(row.get(field) for field in keys)
        groups.setdefault(key, []).append(row)
    return {
        "schema": "wairu.council.usage.v1", "budget_id": budget, "metered": metered,
        "unit": "nanoUSD" if metered else None, **_total(selected, metered),
        "routes": _route_breakdown(selected, metered=metered),
        "participants": [
            {**dict(zip(keys, key, strict=True)), **_total(records, metered),
             "routes": _route_breakdown(records, metered=metered)}
            for key, records in groups.items()
        ],
        **({"attempts" if metered else "observations": selected} if details else {}),
    }


def _metered_activity(db, rows, council_id):
    """Attach provider subsets only when a returned request matches one ledger charge."""
    prefix = council_owner_prefix(council_id)
    attempts = [_activity(row, prefix) for row in rows]
    if not any(row["state"] in {"settled", "overrun"} for row in attempts):
        return attempts
    by_id = {row["id"]: row for row in attempts}
    by_position = defaultdict(list)
    for row in attempts:
        by_position[tuple(row.get(key) for key in _POSITION)].append(row)
    details_by_attempt = defaultdict(list)
    for observation in _observations(db, council_id, metered=True):
        usage = observation["usage"]
        if not isinstance(usage, dict) or usage.get("token_source") != "provider":
            continue
        details = TokenDetails.observed(usage).tokens
        if not details:
            continue
        position = tuple(observation.get(key) for key in _POSITION)
        has_reference = "spend_attempt" in observation
        if has_reference:
            reference = observation["spend_attempt"]
            row = by_id.get(reference) if isinstance(reference, str) else None
        else:
            candidates = by_position.get(position, ())
            row = candidates[0] if len(candidates) == 1 else None
        if row is None or "model_call" in row or row["state"] not in {"settled", "overrun"}:
            continue
        provider, instance, model = (observation.get(key) for key in ("provider", "instance", "model"))
        if (not provider or not instance or row["provider"] not in (provider, instance) or row["model"] != model
                or (row.get("instance") is not None and row["instance"] != instance)
                or (not has_reference and row.get("instance") is None and row["provider"] != instance)
                or tuple(row.get(key) for key in _POSITION) != position):
            continue
        settled = row["usage"]
        if settled and all(type(usage.get(key)) is int and usage[key] == settled.get(key)
                           for key in ("prompt_tokens", "completion_tokens")):
            details_by_attempt[row["id"]].append(details)
    for attempt, claims in details_by_attempt.items():
        if len(claims) == 1:
            row = by_id[attempt]
            row["usage"] = {**row["usage"], **claims[0], "token_source": "provider"}
    return attempts


def _ledger_activity(db, journal, workspace, budget, council_id):
    prefix = council_owner_prefix(council_id)
    attempts = BudgetLedger(journal, workspace).status_in(db, budget, attempts=True, owner_prefix=prefix)["attempts"]
    return _metered_activity(db, attempts, council_id)


def council_budget_snapshot(ledger: BudgetLedger, budget: str, council_id: str) -> dict:
    with ledger.journal.transaction() as db:
        db.execute("BEGIN")
        shared = ledger.status_in(db, budget, attempts=True, owner_prefix=council_owner_prefix(council_id))
        rows = _metered_activity(db, shared.pop("attempts"), council_id)
        return {"budget": shared, "spend": _summarize(rows, budget)}


def _council_timing_in(db, council_id, number):
    starts = db.execute("""
        SELECT seq, kind, COALESCE(json_extract(body,'$.round'), json_extract(body,'$.for_round')) AS round,
               COALESCE(json_extract(body,'$.brief_revision'), 1) AS brief_revision,
               COALESCE(json_extract(body,'$.attempt'), 1) AS attempt, json_extract(body,'$.model_call') AS model_call
        FROM events WHERE stream=? AND kind IN ('seat.started','seat.phase_started','facilitator.started')
        AND (kind<>'seat.started' OR COALESCE(json_extract(body,'$.engine'), 'lite')<>'darwin')
        AND (? IS NULL OR round=?) ORDER BY seq
    """, (council_id, number, number)).fetchall()
    if not starts:
        return None
    checkpoints = provider_outcomes_for_turn_in(db, council_id, council=True)
    return [({
        "request_sequence": row["seq"], "round": row["round"], "brief_revision": row["brief_revision"],
        "participant": "facilitator" if row["kind"] == "facilitator.started" else "seat",
        "request_attempt": row["attempt"],
        **({"model_call": row["model_call"]} if row["model_call"] is not None else {}),
    }, checkpoints.get(row["seq"])) for row in starts]


def read_council_usage(journal, workspace: str, council_id: str, *, number=None, details=False) -> dict:
    council_id = UUID(council_id).hex
    with journal.transaction() as db:
        db.execute("BEGIN")
        council = db.execute(
            "SELECT stream.tail, tip.kind, json_extract(opening.body,'$.budget_id') AS budget, "
            "json_extract(opening.body,'$.decision_method') AS method, "
            "json_extract(opening.body,'$.preset_sources') AS origins, "
            "json_extract(opening.body,'$.preset') AS preset FROM streams AS stream "
            "JOIN events AS opening ON opening.stream=stream.id AND opening.seq=1 AND opening.kind='council.opened' "
            "JOIN events AS tip ON tip.stream=stream.id AND tip.seq=stream.tail "
            "WHERE stream.workspace=? AND stream.category='council' AND stream.id=?",
            (workspace, council_id),
        ).fetchone()
        if council is None:
            raise ValueError("Unknown council in this workspace")
        budget = council["budget"]
        rows = council_attempts_in(db, journal, workspace, council_id, budget)
        usage = _summarize(rows, budget, number=number, details=details)
        timing = _council_timing_in(db, council_id, number)
    origins = None
    if council["origins"] is not None:
        from wairu.sessions.council_presets import validate_preset_sources

        origins = json.loads(council["origins"])
        validate_preset_sources(json.loads(council["preset"]) if council["preset"] else None, origins)
    return {
        "council_id": council_id, "through_seq": council["tail"],
        "closed": council["kind"] == "council.closed", "round": number,
        **({"decision_method": council["method"]} if council["method"] else {}),
        **({"preset_sources": origins} if origins else {}),
        **({"provider_latency": coordination_provider_latency(timing)} if timing else {}),
        **usage,
    }


def read_conversation_council_usage(journal, workspace: str, parent: str) -> dict | None:
    """Project council observations and bills admitted by the conversation."""
    rows = []
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            councils = conversation_councils_in(db, workspace, parent)
            for council in councils:
                rows.extend(council_attempts_in(db, journal, workspace, council["id"], council["budget"]))
    except (FileNotFoundError, UninitializedJournal):
        return None
    if not councils:
        return None
    return {"councils": len(councils), **summarize_council_attempts(rows)}


def darwin_council_usage_in(db, recording):
    from wairu.sessions.private_council import darwin_council_admissions_in

    admissions = dict(darwin_council_admissions_in(db, recording))
    if not admissions:
        return None
    writer = recording.writer
    rows = [row for child, budget in admissions.items()
            for row in council_attempts_in(db, writer.journal, writer.workspace, child, budget)]
    report = summarize_council_attempts(rows)
    return {**report, "councils": len(admissions), "council_ids": list(admissions),
            "routes": _route_records(report["routes"]),
            **({"spending_unit": "nanoUSD"} if report["spending"] is not None else {})}


def council_attempts_in(db, journal, workspace, council_id, budget):
    if budget:
        return _ledger_activity(db, journal, workspace, budget, council_id)
    return _observations(db, council_id)


def summarize_council_attempts(rows):
    billed = [row for row in rows if "id" in row]
    return {
        "usage_entries": len(rows), **_total(rows, False),
        "spending": _total(billed, True) if billed else None,
        "routes": _totals_by_route(rows, metered=False),
    }


def spend_line(row: dict) -> str:
    return (
        f"Local spend · {format_usd(row['settled'])} settled · {format_usd(row['held'])} held "
        f"({format_usd(row['unconfirmed_hold'])} unconfirmed)"
    )


def _tokens(row: dict) -> str:
    if row["usage_samples"]:
        return f"{row['input_tokens']:,} in / {row['output_tokens']:,} out"
    return "tokens unavailable"


def _route_line(row: dict, *, metered: bool) -> str:
    name = "Route unavailable"
    if row["model"]:
        name = f"{row['instance'] or row['provider']}:{row['model']}"
        if row["instance"]:
            name += f" via {row['provider']}"
    states = ", ".join(f"{count} {state.replace('_', ' ')}" for state, count in row["states"].items())
    parts = [name, states, _tokens(row)]
    if metered:
        parts.append(spend_line(row))
    return " · ".join(parts)


def format_council_usage(report: dict) -> str:
    state = "closed" if report["closed"] else "open"
    lines = [f"Council usage · {report['council_id']}", f"Journal #{report['through_seq']} · {state}"]
    if report["round"] is not None:
        lines.append(f"Round {report['round']}")
    if origins := report.get("preset_sources"):
        from wairu.sessions.council_presets import format_preset_sources

        lines.append(format_preset_sources(origins))
    lines.append(spend_line(report) if report["metered"] else "Cost unavailable · no metered budget")
    if report["usage_samples"]:
        lines.append(f"Known tokens · {_tokens(report)}")
    if sources := format_token_sources(report.get("token_sources", {})):
        lines.append(f"Token sources · {sources}")
    if samples := report.get("cached_input_samples"):
        lines.append(f"Provider cache read · {report['cached_input_tokens']:,} tokens · {samples:,} records")
    if samples := report.get("reasoning_samples"):
        lines.append(f"Provider reasoning · {report['reasoning_tokens']:,} output tokens · {samples:,} records")
    if report["states"]:
        lines.append(" · ".join(f"{count} {state.replace('_', ' ')}" for state, count in report["states"].items()))
    if timing := report.get("provider_latency"):
        lines.extend(coordination_latency_lines(timing))
    if routes := report.get("routes"):
        lines.append("Ledger quotes by route" if report["metered"] else "Recorded replies by serving route")
        lines.extend(f"  {_route_line(row, metered=report['metered'])}" for row in routes)
    for row in report["participants"]:
        who = f"Seat {row['seat']}" if row["seat"] else row["role"]
        label = f"Round {row['round']} · brief {row['brief_revision']} · {who}" if who else "Unattributed"
        stats = spend_line(row) if report["metered"] else _tokens(row)
        lines.append(f"{label} · {stats}")
        lines.extend(f"  {_route_line(route, metered=report['metered'])}" for route in row.get("routes", ()))
    for row in report.get("attempts", ()):
        route = f"{row.get('instance', row['provider'])}/{row['model']}"
        who = row.get("seat") or row.get("role")
        position = f"Round {row['round']} · {who} · attempt {row['request_attempt']}" if who else "Unattributed"
        lines.append(f"  {position} · {route} · {row['state']} · {row['id']}")
    for row in report.get("observations", ()):
        who = row["seat"] or row["role"]
        position = f"Round {row['round']} · {who} · attempt {row['request_attempt']}"
        route = ""
        if row.get("provider"):
            route = f" · {row.get('instance') or row['provider']}/{row['model']}"
        elif requested := row.get("requested"):
            route = f" · requested {requested}"
        lines.append(f"  {position}{route} · journal #{row['sequence']} · {row['state']}")
    return "\n".join(lines)
