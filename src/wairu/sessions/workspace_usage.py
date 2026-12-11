"""Read workspace coordination usage from the same snapshot as coding turns."""

import json
from collections import Counter, defaultdict
from math import fsum

from wairu.sessions.council_usage import council_attempts_in, summarize_council_attempts
from wairu.sessions.darwin_attempts import DARWIN_ATTEMPTS, darwin_attempts_in
from wairu.sessions.swarm_usage import summarize_swarm_attempts, swarm_attempts_in
from wairu.sessions.usage import UsageRoute


def coordination_usage_in(db, journal, workspace, start, end, limit):
    """Count each batch, council and observed Darwin turn once by its opening time."""
    assignments = Counter()

    def swarm(row):
        identity, attempts = swarm_attempts_in(db, journal, workspace, row["id"])
        assignments.update(identity["assignments"])
        return attempts

    workloads = (
        ("swarms", "swarm", "batch.opened", swarm, summarize_swarm_attempts),
        ("councils", "council", "council.opened", lambda row: council_attempts_in(
            db, journal, workspace, row["id"], json.loads(row["body"]).get("budget_id"),
        ), summarize_council_attempts),
        ("darwin", DARWIN_ATTEMPTS, "provider.observed", lambda row: darwin_attempts_in(db, row["id"]),
         _summarize_darwin_attempts),
    )
    result = {}
    for label, category, opening_kind, read, summarize in workloads:
        selected = db.execute("""
            SELECT s.id, opening.body, COUNT(*) OVER() AS matching
            FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
            WHERE s.workspace=? AND s.category=? AND opening.kind=? AND opening.at>=? AND opening.at<?
            ORDER BY opening.at DESC, opening.rowid DESC LIMIT ?
        """, (workspace, category, opening_kind, start, end, limit)).fetchall()
        if not selected:
            continue
        rows, unavailable = [], 0
        for row in selected:
            try:
                rows.extend(read(row))
            except (AttributeError, KeyError, OSError, TypeError, ValueError):
                unavailable += 1
        result[label] = {
            "matching": selected[0]["matching"], "inspected": len(selected), "unavailable": unavailable,
            **summarize(rows), **({"assignments": dict(assignments)} if label == "swarms" else {}),
        }
    return result


def _summarize_darwin_attempts(rows):
    groups = defaultdict(list)
    for row in rows:
        route = UsageRoute.observed(row.get("provider"), row.get("model"), row.get("configured_instance"))
        groups[route].append(row)
    return {**_darwin_totals(rows), "spending": None,
            "routes": {route: _darwin_totals(records) for route, records in groups.items()}}


def _darwin_totals(rows):
    samples = [row for row in rows if "prompt_tokens" in row and "completion_tokens" in row]
    costs = [row["cost"] for row in rows if "cost" in row]
    fees = [row["reported_cost_usd"] for row in rows if "reported_cost_usd" in row]
    return {
        "usage_entries": len(rows), "usage_samples": len(samples),
        "token_sources": {"recorded": len(samples)} if samples else {},
        "states": dict(Counter(row.get("outcome", "phase_usage") for row in rows)),
        "input_tokens": sum(row["prompt_tokens"] for row in samples) if samples else None,
        "output_tokens": sum(row["completion_tokens"] for row in samples) if samples else None,
        "estimated_cost_usd": fsum(costs) if costs else None, "priced_attempts": len(costs),
        **({"reported_fees_usd": fsum(fees), "fee_calls": len(fees)} if fees else {}),
    }
