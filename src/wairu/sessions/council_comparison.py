"""Compare sealed decisions from separate local council runs."""

import re
from uuid import UUID

from wairu.sessions.council_decision import quorum_explanation
from wairu.sessions.council_round_diff import (
    sealed_council_rounds,
    sealed_round_summary,
    sealed_seat_votes,
    sealed_source_packet,
)
from wairu.sessions.council_usage import council_observations_through, spend_line
from wairu.sessions.journal import contract_digest, format_elapsed_us, journal_elapsed_us

SCHEMA = "wairu.council.comparison.v1"
MAX_COMPARED_COUNCILS = 4
_BASIS = {
    "question": "Question",
    "options": "Options and order",
    "shared_evidence_sha256": "Shared evidence",
    "source_grants_sha256": "Scoped evidence grants",
    "blind_delivery_sha256": "Blind delivery configuration",
}


def _selector(value):
    ident, separator, number = value.partition("@")
    try:
        ident = UUID(ident).hex
    except ValueError:
        raise ValueError("Use COUNCIL_ID or COUNCIL_ID@ROUND for each saved decision.") from None
    if separator and not re.fullmatch(r"[1-9][0-9]{0,8}", number):
        raise ValueError("Use a positive sealed round number.")
    return ident, int(number) if separator else None


def _source_grants(packet):
    if packet is None:
        return None
    # Uniform grants remain comparable when a method uses more seats or
    # different seat names. With scoped grants, retain seat attribution.
    grants = packet["seats"]
    distinct = {tuple(entries) for entries in grants.values()}
    return contract_digest({
        "schema": packet["schema"], "commit": packet["commit"], "index": packet.get("index"),
        "entries": packet["entries"], "grants": sorted(distinct) if len(distinct) <= 1 else grants,
        "worker_reads": packet.get("worker_reads"), "search_hits": packet.get("search_hits"),
        **({"code_receipts": receipts} if (receipts := packet.get("code_receipts")) else {}),
    })


def _sealed_spend(seal, memo):
    spend = seal.get("spend") or (memo or {}).get("spend")
    if spend is None:
        return None
    fields = ("settled", "held", "unconfirmed_hold")
    if not isinstance(spend, dict) or any(type(spend.get(key)) is not int or spend[key] < 0 for key in fields):
        raise ValueError("Invalid spending totals in the sealed council record.")
    return {key: spend[key] for key in fields}


def _earlier_objections(decisions):
    rows = []
    for number, decision in enumerate(decisions, 1):
        if decision is None:
            continue
        votes = sealed_seat_votes(decision)
        split = decision["recommendation"] is None and len({vote["choice"] for vote in votes.values()
                                                         if vote["status"] == "voted"}) > 1
        for seat, vote in votes.items():
            if vote["status"] == "voted" and (vote["dissent"] or split) and vote.get("strongest_objection"):
                rows.append({"round": number, "seat": seat, "choice": vote["choice"], "objection": vote["strongest_objection"]})
    return rows


def _compare_run(journal, db, workspace, ident, number):
    events = list(journal.replay_in(db, workspace, "council", ident))
    seals, decisions = sealed_council_rounds(ident, events)
    number = len(seals) if number is None else number
    if not 1 <= number <= len(seals):
        raise ValueError(f"Council {ident} has no such sealed round.")
    seal, decision = seals[number - 1], decisions[number - 1]
    if decision is None:
        raise ValueError("An older metadata-only seal needs its closed memo before comparison.")
    summary = sealed_round_summary(number, (seal["seq"], seal["body"]), decision,
                                   packet := sealed_source_packet(events, seal["seq"], decision))
    seats = sealed_seat_votes(decision)
    opening = events[0]["body"]
    elapsed = journal_elapsed_us(events[0]["at"], seal["at"])
    memo = events[-1]["body"] if (
        events[-1]["kind"] == "council.closed" and number == len(seals)
        and events[-1]["body"]["status"] in {"advisory", "unresolved"}
    ) else None
    usage = council_observations_through(db, ident, seal["seq"])
    return {
        "council_id": ident, **summary, "method": opening.get("decision_method"),
        "stage": decision.get("decision_stage"),
        "order": opening.get("order", "concurrent"), "knowledge": opening.get("knowledge", "previous-round"),
        "basis": {
            "question": decision["question"], "options": decision["options"],
            "shared_evidence_sha256": contract_digest(opening["review_evidence"]) if "review_evidence" in opening else None,
            "source_grants_sha256": _source_grants(packet),
            "blind_delivery_sha256": contract_digest(opening["blind_swarm"]) if "blind_swarm" in opening else None,
        },
        "elapsed_to_seal_us": elapsed,
        "usage": {key: usage[key] for key in ("request_count", "states", "usage_samples", "input_tokens",
                                             "output_tokens", "token_sources")},
        "spend": _sealed_spend(seal["body"], memo),
        "seats": [{"seat": record["seat"], **seats[record["seat"]],
                   **{field: record[field] for field in ("configured_instance", "reported_model") if record.get(field)}}
                  for record in decision["seats"]],
        "earlier_objections": _earlier_objections(decisions[:number - 1]),
    }


def read_council_comparison(journal, workspace, selections):
    if not 2 <= len(selections) <= MAX_COMPARED_COUNCILS:
        raise ValueError(f"Choose two to {MAX_COMPARED_COUNCILS} saved council rounds to compare.")
    selectors = [_selector(value) for value in selections]
    with journal.transaction() as db:
        db.execute("BEGIN")
        runs = [_compare_run(journal, db, workspace, *selector) for selector in selectors]
    if len({(row["council_id"], row["round"]) for row in runs}) != len(runs):
        raise ValueError("Each selection must name a distinct sealed round.")
    return {
        "schema": SCHEMA, "runs": runs,
        "matching_basis": {field: all(row["basis"][field] == runs[0]["basis"][field] for row in runs[1:])
                           for field in _BASIS},
    }


def format_council_comparison(report):
    from wairu.host.job_access import plain_output

    lines = ["Compare council decisions", "Recorded inputs"]
    for field, label in _BASIS.items():
        values = [row["basis"][field] for row in report["runs"]]
        status = "none" if all(value is None for value in values) else "same" if report["matching_basis"][field] else "different"
        lines.append(f"  {label} · {status}")
    for index, row in enumerate(report["runs"], 1):
        method = row["method"] or "council"
        if stage := row["stage"]:
            method += f" · {stage['state']}"
        tally = ", ".join(f"{vote['option']} {vote['votes']}" for vote in row["tally"])
        outcome = f"Recommends {row['recommendation']}" if row["recommendation"] is not None else row["status"].title()
        use = row["usage"]
        counts = f"{use['request_count']} recorded requests"
        if (elapsed := row["elapsed_to_seal_us"]) is not None:
            counts += f" · {format_elapsed_us(elapsed)} to seal"
        if use["usage_samples"]:
            counts += f" · {use['input_tokens']:,} in / {use['output_tokens']:,} out"
        cost = spend_line(row["spend"]) if row["spend"] is not None else "Sealed cost unavailable"
        lines.extend(("", f"{index}. {method} · {row['council_id']}@{row['round']} · seal #{row['seal_sequence']}",
                      row["question"], f"{outcome} · {tally}", f"{row['order']} · {row['knowledge']}", counts, cost))
        if quorum := row.get("quorum"):
            lines.extend(quorum_explanation(quorum))
        for vote in row["seats"]:
            state = vote["choice"] or vote["status"]
            dissent = " · dissent" if vote["dissent"] else ""
            carry = f" · carried from round {vote['carried_from_round']}" if vote["carried_from_round"] else ""
            route = vote["route"] or "route unavailable"
            if instance := vote.get("configured_instance"):
                route += f" · instance {instance}"
            if model := vote.get("reported_model"):
                route += f" · reported {model}"
            lines.append(f"  {vote['seat']} · {state}{dissent}{carry} · {route}")
            if objection := vote.get("strongest_objection"):
                lines.append(f"    Objection · {objection}")
            if verification := vote.get("verification"):
                lines.append(f"    Verify · {verification}")
        for objection in row["earlier_objections"][:6]:
            lines.append(f"  Earlier objection · round {objection['round']} · {objection['seat']} · "
                         f"{objection['choice']} · {objection['objection']}")
        if len(row["earlier_objections"]) > 6:
            lines.append(f"  {len(row['earlier_objections']) - 6} more earlier objections in JSON")
    return plain_output("\n".join(lines))
