"""Trace joins for the private material admitted to a council voter."""

from __future__ import annotations

from wairu.sessions.council_sources import source_origin
from wairu.sessions.trace_context import _select_attempt

MAX_PASSAGES = 24
MAX_RANKS_PER_PASSAGE = 4
_SLOTS = ("system", "query")
_ORIGINS = ("git", "worker_read", "exact_index", "ranked_index")
_STATUSES = ("matched", "changed", "absent", "unavailable")


def _count(value, minimum=0):
    return type(value) is int and minimum <= value <= 2**63 - 1


def council_input_basis(sequence: int, bound: bool, packet, seat, entries) -> dict:
    passages = []
    if entries:
        searches = packet.get("search_hits", {}).get(seat, {})
        reads = packet.get("worker_reads", {}).get(seat, {})
        for key in entries[:MAX_PASSAGES]:
            row = packet["entries"][key]
            hits = searches.get(key, ())
            if source_origin(row) == "index":
                origin = "ranked_index" if hits else "exact_index"
            else:
                origin = "worker_read" if key in reads else "git"
            passages.append({
                "origin": origin, "start": row["start"], "end": row["end"],
                "rank_count": len(hits), "ranks": [hit["rank"] for hit in hits[:MAX_RANKS_PER_PASSAGE]],
            })
    return validate_council_input_basis({
        "seat_started_sequence": sequence, "system_origin": "bound_role" if bound else "base_role",
        "passage_count": len(entries), "passages": passages,
    })


def validate_council_input_basis(basis):
    if not isinstance(basis, dict) or basis.keys() != {
        "seat_started_sequence", "system_origin", "passage_count", "passages",
    }:
        raise ValueError("Invalid council input basis")
    total, rows = basis["passage_count"], basis["passages"]
    if (
        not _count(basis["seat_started_sequence"], 1)
        or basis["system_origin"] not in ("bound_role", "base_role")
        or not _count(total) or not isinstance(rows, list) or len(rows) != min(total, MAX_PASSAGES)
    ):
        raise ValueError("Invalid council input coverage")
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"origin", "start", "end", "rank_count", "ranks"}:
            raise ValueError("Invalid council passage shape")
        origin, rank_count, ranks = row["origin"], row["rank_count"], row["ranks"]
        if (
            origin not in _ORIGINS or not _count(row["start"]) or not _count(row["end"], 1)
            or row["start"] >= row["end"] or not _count(rank_count)
            or (rank_count > 0) != (origin == "ranked_index")
            or not isinstance(ranks, list) or len(ranks) != min(rank_count, MAX_RANKS_PER_PASSAGE)
            or any(not _count(rank, 1) or rank > 24 for rank in ranks)
        ):
            raise ValueError("Invalid council passage origin")
    return basis


def validate_council_input_matches(matches, message_count):
    if not isinstance(matches, dict) or matches.keys() != set(_SLOTS) or not _count(message_count):
        raise ValueError("Invalid council input match shape")
    seen = set()
    for row in matches.values():
        if not isinstance(row, dict) or row.keys() != {"status", "position"}:
            raise ValueError("Invalid council input slot")
        status, position = row["status"], row["position"]
        if (
            status not in _STATUSES
            or (position is not None and (
                not _count(position, 1) or position > message_count or position in seen
            ))
            or (status in ("matched", "changed") and position is None)
            or (status == "absent" and position is not None)
        ):
            raise ValueError("Invalid council input match")
        if position is not None:
            seen.add(position)
    return matches


def inspect_council_inputs(trace, selector: str) -> dict:
    number, attempt = _select_attempt(trace.get("provider_attempts", ()), selector)
    if attempt.get("participant") != "seat":
        raise ValueError("Choose a voting seat's provider attempt")
    basis, matches = attempt.get("council_input_basis"), attempt.get("council_input_matches")
    if basis is None:
        status = "admission_unavailable"
    elif matches is not None:
        status = "observed"
    elif "required_input_tokens" in attempt:
        status = "refused_before_adapter"
    elif "adapter_entered" not in attempt["phases"]:
        status = "adapter_entry_unobserved"
    else:
        status = "producer_match_unavailable"
    return {
        "provider_attempt_number": number,
        **{key: attempt[key] for key in ("round", "brief_revision", "seat", "attempt", "route_ordinal")},
        "status": status, "basis": basis, "adapter_slots": matches,
    }


def format_council_inputs(report: dict) -> str:
    status = report["status"].replace("_", " ")
    lines = [
        f"Council inputs · attempt {report['provider_attempt_number']} · {status}",
        f"Round {report['round']} · brief revision {report['brief_revision']} · seat {report['seat']} "
        f"· seat attempt {report['attempt']} · route {report['route_ordinal']}",
    ]
    if basis := report["basis"]:
        label = "bound Grimoire role" if basis["system_origin"] == "bound_role" else "base role"
        lines.append(f"Seat start #{basis['seat_started_sequence']} · {label} · {basis['passage_count']} passages")
    if slots := report["adapter_slots"]:
        for slot in _SLOTS:
            row = slots[slot]
            position = f" · message {row['position']}" if row['position'] is not None else ""
            lines.append(f"{slot.capitalize()} at adapter input · {row['status']}{position}")
    if basis:
        for ordinal, row in enumerate(basis["passages"], 1):
            kind = row["origin"].replace("_", " ")
            ranks = ", ".join(str(rank) for rank in row["ranks"])
            lines.append(f"  Grant {ordinal} · {kind} · source bytes [{row['start']}, {row['end']})")
            if ranks:
                omitted = row["rank_count"] - len(row["ranks"])
                rest = f" · {omitted} more" if omitted else ""
                lines.append(f"    Search ranks {ranks}{rest}")
        if omitted := basis["passage_count"] - len(basis["passages"]):
            lines.append(f"  {omitted} more grants")
    return "\n".join(lines)
