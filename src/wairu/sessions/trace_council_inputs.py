"""Trace joins for the private material admitted to council participants."""

from __future__ import annotations

import re
from pathlib import Path

from wairu.sessions.council_blind import (
    LINKED_BLIND_SWARM_PROTOCOL,
    LINKED_BLIND_SWARM_PROTOCOLS,
    blind_material,
    finding_origins,
    finding_source_links,
    scoped_linked_ballots,
    validate_blind_swarm,
)
from wairu.sessions.council_sources import packet_at, scoped_ballots, source_origin
from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.trace_context import _select_attempt

MAX_PASSAGES = 24
MAX_RANKS_PER_PASSAGE = 4
MAX_BALLOTS = 24
MAX_FINDINGS = 24
CODE_SEARCH_RANKS = "code_search_ranks"
VOTER_PRIOR_BALLOTS = "council_prior_ballots"
COUNCIL_MEMORY_INPUT = "council_memory_input"
_BALLOT_STATES = ("included", "withheld", "no_ballot")
_SLOTS = ("system", "query")
_ORIGINS = ("git", "worker_read", "workspace", "workspace_worker_read", "exact_index", "ranked_index", "research",
            "worker_archive")
_STATUSES = ("matched", "changed", "absent", "unavailable")


def _count(value, minimum=0):
    return type(value) is int and minimum <= value <= 2**63 - 1


def validate_council_memory_input(value):
    if not isinstance(value, dict) or value.keys() != {"selected_count"} or not _count(value["selected_count"]):
        raise ValueError("Invalid private Council memory coverage")
    return value


def council_memory_brief_matches(brief, pins):
    """Check that the assembled lesson order agrees with the pinned revisions."""
    lessons = brief.get("private_owner_taught_lessons", [])
    if not isinstance(lessons, list) or len(lessons) != len(pins):
        return False
    return all(isinstance(lesson, dict) and lesson.get("id") == pin["id"]
               and lesson.get("revision") == pin["revision"] and isinstance(lesson.get("text"), str)
               for lesson, pin in zip(lessons, pins, strict=True))


def blind_finding_basis(material, private):
    if private is None:
        return {}
    members = private["members"]
    ordinals = {row["finding_id"]: ordinal for ordinal, row in enumerate(members, 1)}
    findings = material["review_evidence"]["findings"]
    order = [ordinals[row["id"]] for row in findings]
    if len(order) != len(members) or len(set(order)) != len(members):
        raise ValueError("The participant brief differs from the blind findings packet")
    return {"blind_findings": {"count": len(order), "ordinals": order[:MAX_FINDINGS]}}


def _validate_findings(findings):
    if not isinstance(findings, dict) or findings.keys() != {"count", "ordinals"}:
        raise ValueError("Invalid blind finding coverage")
    count, order = findings["count"], findings["ordinals"]
    if (not _count(count, 1) or not isinstance(order, list) or len(order) != min(count, MAX_FINDINGS)
            or any(not _count(ordinal, 1) or ordinal > count for ordinal in order) or len(set(order)) != len(order)):
        raise ValueError("Invalid blind finding order")


def council_input_basis(sequence: int, bound: bool, packet, seat, entries, *, findings=None) -> dict:
    passages = []
    if entries:
        searches = packet.get("search_hits", {}).get(seat, {})
        reads = packet.get("worker_reads", {}).get(seat, {})
        for key in entries[:MAX_PASSAGES]:
            row = packet["entries"][key]
            hits = searches.get(key, ())
            origin = source_origin(row)
            if origin == "index":
                origin = "ranked_index" if hits else "exact_index"
            elif key in reads:
                origin = "workspace_worker_read" if origin == "workspace" else "worker_read"
            passages.append({
                "origin": origin, "start": row["start"], "end": row["end"],
                "rank_count": len(hits), "ranks": [hit["rank"] for hit in hits[:MAX_RANKS_PER_PASSAGE]],
            })
    return validate_council_input_basis({
        "seat_started_sequence": sequence, "system_origin": "bound_role" if bound else "base_role",
        "passage_count": len(entries), "passages": passages,
        **(findings or {}),
    })


def validate_council_input_basis(basis):
    if not isinstance(basis, dict) or basis.keys() - {"blind_findings"} != {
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
    if "blind_findings" in basis:
        _validate_findings(basis["blind_findings"])
    return basis


def validate_code_search_ranks(selection, passages):
    from wairu.sessions.code_search_receipt import MAX_SEARCH_RECEIPT_HITS

    if not isinstance(selection, list) or not 1 <= len(selection) <= len(passages):
        raise ValueError("Invalid Council code search rank coverage")
    previous = 0
    for row in selection:
        if not isinstance(row, dict) or row.keys() != {"ordinal", "rank_count", "ranks"}:
            raise ValueError("Invalid Council code search rank entry")
        ordinal, count, ranks = row["ordinal"], row["rank_count"], row["ranks"]
        if (
            not _count(ordinal, previous + 1) or ordinal > len(passages)
            or passages[ordinal - 1]["origin"] not in ("workspace", "workspace_worker_read")
            or not _count(count, 1) or not isinstance(ranks, list)
            or len(ranks) != min(count, MAX_RANKS_PER_PASSAGE)
            or any(not _count(rank, 1) or rank > MAX_SEARCH_RECEIPT_HITS for rank in ranks)
        ):
            raise ValueError("Invalid Council code search rank or grant")
        previous = ordinal
    return selection


def council_code_search_ranks(packet, seat, entries, passages):
    """Project only the ranked workspace receipts granted to one seat."""
    origins = (packet or {}).get("code_receipts", {}).get(seat, {})
    rows = [
        {"ordinal": ordinal, "rank_count": len(hits), "ranks": [row["rank"] for row in hits[:MAX_RANKS_PER_PASSAGE]]}
        for ordinal, entry in enumerate(entries[:MAX_PASSAGES], 1) if (hits := origins.get(entry))
    ]
    return validate_code_search_ranks(rows, passages) if rows else []


def _ballot_basis(prior, ordinals):
    ballots = []
    for row in prior[:MAX_BALLOTS]:
        status = row["status"]
        if status in ("voted", "abstained"):
            state = "included"
        elif status == "withheld":
            state = "withheld"
        else:
            state = "no_ballot"
        ballots.append({"seat": ordinals[row["seat"]], "state": state})
    return ballots


def voter_prior_ballot_basis(start, source_seal, number, prior, ordinals):
    return validate_voter_prior_ballots({
        "source_seal_sequence": source_seal, "source_round": number - 1,
        "ballot_count": len(prior), "ballots": _ballot_basis(prior, ordinals),
    }, start, number)


def validate_voter_prior_ballots(value, start, number):
    if not isinstance(value, dict) or value.keys() != {
        "source_seal_sequence", "source_round", "ballot_count", "ballots",
    }:
        raise ValueError("Invalid voter prior ballot admission")
    seal, source_round, count, rows = (
        value[key] for key in ("source_seal_sequence", "source_round", "ballot_count", "ballots")
    )
    if (
        not _count(seal, 1) or seal >= start or not _count(source_round, 1) or source_round + 1 != number
        or not _count(count, 1) or not isinstance(rows, list) or len(rows) != min(count, MAX_BALLOTS)
    ):
        raise ValueError("Invalid voter prior ballot coverage")
    seats = set()
    for row in rows:
        if (
            not isinstance(row, dict) or row.keys() != {"seat", "state"} or not _count(row["seat"], 1)
            or row["seat"] in seats or row["state"] not in _BALLOT_STATES
        ):
            raise ValueError("Invalid voter prior ballot state")
        seats.add(row["seat"])
    return value


def facilitator_input_basis(sequence, source_seal, source_round, material, ordinals, *, blind_swarm=None):
    prior = material["previous_round"]
    passages = material.get("source_passages", ())
    return validate_facilitator_input_basis({
        "facilitator_started_sequence": sequence,
        "source_round": source_round,
        "source_seal_sequence": source_seal,
        "system_origin": "facilitator_role",
        "ballot_count": len(prior),
        "ballots": _ballot_basis(prior, ordinals),
        "passage_count": len(passages),
        "passages": [
            {"origin": source_origin(row), "start": row["start"], "end": row["end"]}
            for row in passages[:MAX_PASSAGES]
        ],
        **blind_finding_basis(material, blind_swarm),
    })


def validate_facilitator_input_basis(basis):
    if not isinstance(basis, dict) or basis.keys() - {"blind_findings"} != {
        "facilitator_started_sequence", "source_round", "source_seal_sequence", "system_origin",
        "ballot_count", "ballots", "passage_count", "passages",
    }:
        raise ValueError("Invalid facilitator input basis")
    start, seal = basis["facilitator_started_sequence"], basis["source_seal_sequence"]
    ballot_count, ballots = basis["ballot_count"], basis["ballots"]
    passage_count, passages = basis["passage_count"], basis["passages"]
    if (
        not _count(start, 1) or not _count(seal, 1) or seal >= start or not _count(basis["source_round"], 1)
        or basis["system_origin"] != "facilitator_role"
        or not _count(ballot_count, 2) or not isinstance(ballots, list) or len(ballots) != min(ballot_count, MAX_BALLOTS)
        or not _count(passage_count) or not isinstance(passages, list) or len(passages) != min(passage_count, MAX_PASSAGES)
    ):
        raise ValueError("Invalid facilitator input coverage")
    for seat, row in enumerate(ballots, 1):
        if (
            not isinstance(row, dict) or row.keys() != {"seat", "state"}
            or not _count(row["seat"], 1) or row["seat"] != seat
            or row["state"] not in _BALLOT_STATES
        ):
            raise ValueError("Invalid facilitator ballot state")
    if ballot_count == len(ballots) and not any(row["state"] == "included" for row in ballots):
        raise ValueError("Facilitator basis has no admitted ballot")
    for row in passages:
        if (
            not isinstance(row, dict) or row.keys() != {"origin", "start", "end"}
            or row["origin"] not in ("git", "workspace", "index", "research") or not _count(row["start"])
            or not _count(row["end"], 1) or row["start"] >= row["end"]
        ):
            raise ValueError("Invalid facilitator common passage")
    if "blind_findings" in basis:
        _validate_findings(basis["blind_findings"])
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


def _ballot_observation(observation, basis, *, adapter_matches=None):
    if observation["state"] != "observed":
        return observation
    if basis is None:
        return {"state": "admission_unavailable"}
    rows, admitted = observation["ballots"], basis["ballots"]
    if len(rows) != len(admitted):
        raise ValueError("Ballot observations differ from the recorded Council admission")
    count = observation["prepared_count"] if adapter_matches is not None else observation["wire_count"]
    outside = observation["unadmitted_count"]
    if (len(rows) == basis["ballot_count"] and all(row["status"] != "ambiguous" for row in rows)
            and sum("position" in row for row in rows) + outside != count):
        raise ValueError("Ballot observations leave unaccounted records")
    if adapter_matches is not None and adapter_matches["query"]["status"] == "matched" and (
        count != basis["ballot_count"] or outside
        or any(row != {"status": "matched", "position": pos} for pos, row in enumerate(rows, 1))
    ):
        raise ValueError("Prepared ballots conflict with the verified brief")
    return {**observation, "ballots": [
        {**admission, **row} for admission, row in zip(admitted, rows, strict=True)
    ]}


def _finding_observation(observation, admission, *, adapter_matches=None):
    if observation["state"] != "observed":
        return observation
    if admission is None:
        return {"state": "admission_unavailable"}
    order, rows = admission["ordinals"], observation["findings"]
    if len(rows) != len(order):
        raise ValueError("Blind finding observations differ from the recorded Council admission")
    count = observation["prepared_count"] if adapter_matches is not None else observation["wire_count"]
    outside = observation["unadmitted_count"]
    if (len(rows) == admission["count"] and all(row["status"] != "ambiguous" for row in rows)
            and sum("position" in row for row in rows) + outside != count):
        raise ValueError("Blind finding observations leave unaccounted records")
    if adapter_matches is not None and adapter_matches["query"]["status"] == "matched" and (
        count != admission["count"] or outside
        or any(row != {"status": "matched", "position": pos} for pos, row in enumerate(rows, 1))
    ):
        raise ValueError("Prepared blind findings conflict with the verified brief")
    return {**observation, "findings": [
        {"ordinal": ordinal, **row} for ordinal, row in zip(order, rows, strict=True)
    ]}


def _memory_report(memory, prepared, matches):
    from wairu.sessions.trace_council_wire import MAX_MEMORY_ROWS, validate_prepared_memory

    count = validate_council_memory_input(memory)["selected_count"]
    whole_query_matched = bool(matches and matches["query"]["status"] == "matched")
    state = "none_selected" if not count else "confirmed" if whole_query_matched else "unconfirmed"
    if prepared is not None and validate_prepared_memory(prepared)["state"] == "observed":
        rows = prepared["lessons"]
        total, outside = prepared["prepared_count"], prepared["unadmitted_count"]
        if len(rows) != min(count, MAX_MEMORY_ROWS):
            raise ValueError("Prepared lessons differ from the recorded memory selection")
        if (len(rows) == count and all(row["status"] != "ambiguous" for row in rows)
                and sum("position" in row for row in rows) + outside != total):
            raise ValueError("Prepared memory coverage leaves unaccounted lessons")
        if whole_query_matched and (total != count or outside or any(
            row != {"status": "matched", "position": ordinal} for ordinal, row in enumerate(rows, 1)
        )):
            raise ValueError("Prepared lessons conflict with the verified brief")
        if count and not whole_query_matched:
            matched = sum(row["status"] == "matched" for row in rows)
            if matched == count and total == count:
                state = "confirmed"
            elif matched:
                state = "partially_confirmed"
    return {"selected_count": count, "at_adapter": state,
            **({"adapter_lessons": prepared} if prepared is not None else {})}


def inspect_council_inputs(trace, selector: str) -> dict:
    from wairu.sessions.trace_council_wire import (
        PREPARED_BALLOTS,
        PREPARED_FINDINGS,
        PREPARED_MEMORY,
        PREPARED_PASSAGES,
        PREPARED_VOTER_BALLOTS,
        WIRE_BALLOTS,
        WIRE_FINDINGS,
        WIRE_GRANT_SCOPE,
        WIRE_PASSAGES,
        WIRE_VOTER_BALLOTS,
    )

    number, attempt = _select_attempt(trace.get("provider_attempts", ()), selector)
    participant = attempt.get("participant")
    if participant not in ("seat", "facilitator"):
        raise ValueError("Choose a council participant's provider attempt")
    prefix = "facilitator_input" if participant == "facilitator" else "council_input"
    basis, matches = attempt.get(f"{prefix}_basis"), attempt.get(f"{prefix}_matches")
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
    prepared = attempt.get(PREPARED_PASSAGES)
    if prepared is not None and prepared["state"] == "observed":
        if basis is None:
            prepared = {"state": "admission_unavailable"}
        else:
            rows = prepared["passages"]
            if len(rows) != len(basis["passages"]):
                raise ValueError("Prepared passage observations differ from the recorded grant coverage")
            if (len(rows) == basis["passage_count"] and all(row["status"] != "ambiguous" for row in rows)
                    and sum("position" in row for row in rows) + prepared["unadmitted_count"]
                    != prepared["prepared_count"]):
                raise ValueError("Prepared grant coverage leaves unaccounted passages")
            if matches["query"]["status"] == "matched" and (
                prepared["prepared_count"] != basis["passage_count"] or prepared["unadmitted_count"]
                or any(row != {"status": "matched", "position": pos} for pos, row in enumerate(rows, 1))
            ):
                raise ValueError("Prepared passages conflict with the verified brief")
    prior = attempt.get(VOTER_PRIOR_BALLOTS)
    ballot_basis = basis if participant == "facilitator" else prior
    ballot_key = WIRE_BALLOTS if participant == "facilitator" else WIRE_VOTER_BALLOTS
    adapter_ballots = attempt.get(PREPARED_BALLOTS if participant == "facilitator" else PREPARED_VOTER_BALLOTS)
    if adapter_ballots is not None:
        adapter_ballots = _ballot_observation(adapter_ballots, ballot_basis, adapter_matches=matches)
    wire = []
    wire_ballots = []
    wire_findings = []
    admitted_findings = basis.get("blind_findings") if basis else None
    adapter_findings = attempt.get(PREPARED_FINDINGS)
    if adapter_findings is not None:
        adapter_findings = _finding_observation(adapter_findings, admitted_findings, adapter_matches=matches)
    for exchange in attempt.get("http", {}).get("exchanges", ()):
        request = exchange["request"]
        if ballots := request.get(ballot_key):
            wire_ballots.append({"exchange": exchange["exchange"], **_ballot_observation(ballots, ballot_basis)})
        if findings := request.get(WIRE_FINDINGS):
            wire_findings.append({
                "exchange": exchange["exchange"], **_finding_observation(findings, admitted_findings),
            })
        evidence, grant_scope = request.get(WIRE_PASSAGES), request.get(WIRE_GRANT_SCOPE)
        if evidence is None and grant_scope is None:
            continue
        if evidence is not None and evidence["state"] != "observed":
            wire.append({"exchange": exchange["exchange"], **evidence})
            continue
        if basis is None:
            wire.append({"exchange": exchange["exchange"], "state": "admission_unavailable"})
            continue
        if evidence is None:
            evidence = {"state": "observed", "wire_count": grant_scope["wire_count"], "passages": []}
        passages = evidence["passages"]
        if len(passages) != len(basis["passages"]):
            raise ValueError("HTTP passage observations differ from the recorded grant coverage")
        if grant_scope is not None:
            if (len(passages) == basis["passage_count"] and all(row["status"] != "ambiguous" for row in passages)
                    and sum("position" in row for row in passages) + grant_scope["unadmitted_count"]
                    != evidence["wire_count"]):
                raise ValueError("HTTP grant coverage leaves unaccounted wire passages")
            evidence = {**evidence, "grant_scope": grant_scope}
        wire.append({"exchange": exchange["exchange"], **evidence})
    memory = attempt.get(COUNCIL_MEMORY_INPUT)
    if memory is not None:
        memory = _memory_report(memory, attempt.get(PREPARED_MEMORY), matches)
    return {
        "provider_attempt_number": number,
        **{key: attempt[key] for key in ("round", "brief_revision", "attempt", "route_ordinal")},
        **({"participant": "facilitator"} if participant == "facilitator" else {"seat": attempt["seat"]}),
        "status": status, "basis": basis, "adapter_slots": matches,
        **({"private_memory": memory} if memory is not None else {}),
        **({CODE_SEARCH_RANKS: attempt[CODE_SEARCH_RANKS]} if CODE_SEARCH_RANKS in attempt else {}),
        **({VOTER_PRIOR_BALLOTS: prior} if prior is not None else {}),
        **({"adapter_passages": prepared} if prepared is not None else {}),
        **({"adapter_blind_findings": adapter_findings} if adapter_findings is not None else {}),
        **({"adapter_ballots": adapter_ballots} if adapter_ballots is not None else {}),
        **({"wire_exchanges": wire} if wire else {}),
        **({"wire_blind_findings": wire_findings} if wire_findings else {}),
        **({"wire_ballots": wire_ballots} if wire_ballots else {}),
    }


def _recorded_projected_ballots(events, basis, packet, grants, ordinals):
    from wairu.sessions.council import ballot_projection

    source_seal = basis["source_seal_sequence"]
    [seal] = [event["body"] for event in events if event["seq"] == source_seal and event["kind"] == "round.sealed"]
    if seal["round"] != basis["source_round"]:
        raise ValueError("The recorded source seal belongs to a different round")
    if "decision" in seal:
        records = seal["decision"]["seats"]
    else:
        # Legacy automatic seals leave their ballots in the seat returns.
        returns = {}
        for event in events:
            body = event["body"]
            if (event["seq"] < source_seal and event["kind"] == "seat.returned"
                    and body["round"] == basis["source_round"]):
                record = body.get("record", body)
                returns[record["seat"]] = record
        records = [returns[seat] for seat in ordinals]
    opening = events[0]["body"]
    protocol = opening.get("source_protocol")
    if protocol in LINKED_BLIND_SWARM_PROTOCOLS:
        legacy_refresh = {
            seat for event in events if event["kind"] == "owner.decided"
            for seat in event["body"].get("applied_sources", {}).get("review_seats", ())
        } if protocol == LINKED_BLIND_SWARM_PROTOCOL else ()
        origins = finding_origins(opening["blind_swarm"])
        links = finding_source_links(origins, packet, tuple(packet["seats"]), grants)
        return scoped_linked_ballots(records, origins, grants, {"finding_sources": links}, legacy_refresh=legacy_refresh)
    projected = ballot_projection(records)
    return scoped_ballots(projected, packet, grants) if packet else projected


def inspect_local_council_inputs(trace, selector, *, journal=None, workspace=None):
    """Verify the recorded admission and resolve private source references."""
    from wairu.sessions.trace_council_timeline import CouncilTimeline, council_route_scope

    report = inspect_council_inputs(trace, selector)
    basis = report["basis"]
    council = trace.get("council_id")
    if basis is None or council is None:
        raise ValueError("This trace does not identify a recorded council admission")
    role = report.get("participant", "seat")
    sequence = basis[f"{role}_started_sequence"]
    journal = journal or default_journal()
    root = str(Path(workspace or Path.cwd()).resolve())
    events, timeline = [], CouncilTimeline()
    try:
        for event in journal.replay(root, "council", council):
            if event["seq"] > sequence:
                break
            events.append(event)
            timeline.accept(event["seq"], event["kind"], event["body"])
            if event["seq"] == sequence:
                break
    except (FileNotFoundError, UninitializedJournal, ValueError) as exc:
        raise ValueError("The council admission is unavailable in this workspace") from exc
    start = timeline.entries.get(sequence)
    if (not events or events[0]["kind"] != "council.opened" or start is None
            or start["kind"] != f"{role}.started"
            or council_route_scope(start) != council_route_scope({**report, "participant": role})):
        raise ValueError("The trace coordinates differ from the recorded council admission")
    packet = packet_at(events, sequence)
    if packet is not None and packet.get("sha256") != contract_digest({k: v for k, v in packet.items() if k != "sha256"}):
        raise ValueError("The recorded council source packet changed")
    opening, admission = events[0]["body"], events[-1]["body"]
    code_ranks, lesson_refs = [], []
    if role == "seat":
        name = admission["seat"]
        memory = report.get("private_memory")
        if "memory_selection" in admission:
            from wairu.sessions.trace_council_wire import MAX_MEMORY_ROWS

            pins = admission["memory_selection"]
            if memory is None or not isinstance(pins, list) or memory["selected_count"] != len(pins):
                raise ValueError("The trace memory count differs from the recorded seat selection")
            for ordinal, pin in enumerate(pins[:MAX_MEMORY_ROWS], 1):
                if (not isinstance(pin, dict) or not isinstance(lesson := pin.get("id"), str)
                        or re.fullmatch(r"[a-f0-9]{32}", lesson) is None or not _count(pin.get("revision"), 1)):
                    raise ValueError("Invalid private lesson coordinate in the recorded seat selection")
                lesson_refs.append({"ordinal": ordinal, "id": lesson, "revision": pin["revision"]})
        elif memory is not None:
            raise ValueError("The recorded seat has no private memory selection")
        grants = packet["seats"][name] if packet else []
        expected = council_input_basis(sequence, name in opening.get("voter_roles", {}), packet, name, grants)
        if admission.get("source_entries", []) != grants or expected != {
            key: value for key, value in basis.items() if key != "blind_findings"
        }:
            raise ValueError("The trace passage coverage differs from the recorded seat grants")
        code_ranks = council_code_search_ranks(packet, name, grants, basis["passages"])
        if CODE_SEARCH_RANKS in report and report[CODE_SEARCH_RANKS] != code_ranks:
            raise ValueError("The trace code search ranks differ from the recorded seat grants")
        if prior := report.get(VOTER_PRIOR_BALLOTS):
            if opening.get("source_protocol") in LINKED_BLIND_SWARM_PROTOCOLS:
                raise ValueError("This voter admission uses a different ballot protocol")
            try:
                recorded = _recorded_projected_ballots(events, prior, packet, grants, timeline.roster)
                expected = _ballot_basis(recorded, timeline.roster)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("The voter's recorded source seal is unavailable") from exc
            if len(recorded) != prior["ballot_count"] or expected != prior["ballots"]:
                raise ValueError("The trace ballot coverage differs from the recorded voter admission")
    else:
        name = "Facilitator"
        if (start.get("source_seal_sequence") != basis["source_seal_sequence"]
                or admission.get("source_round") != basis["source_round"]):
            raise ValueError("The trace does not match the facilitator's recorded source seal")
        grants = []
        if packet:
            by_seat = packet["seats"]
            [first, *_] = timeline.roster
            grants = [key for key in by_seat[first] if all(key in allowed for allowed in by_seat.values())]
        selected = [packet["entries"][key] for key in grants[:MAX_PASSAGES]]
        expected = [{"origin": source_origin(row), "start": row["start"], "end": row["end"]} for row in selected]
        if len(grants) != basis["passage_count"] or expected != basis["passages"]:
            raise ValueError("The trace passage coverage differs from the recorded common grants")
        try:
            prior = _recorded_projected_ballots(events, basis, packet, grants, timeline.roster)
            expected_ballots = _ballot_basis(prior, timeline.roster)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("The facilitator's recorded ballot coverage is unavailable") from exc
        if len(prior) != basis["ballot_count"] or expected_ballots != basis["ballots"]:
            raise ValueError("The trace ballot coverage differs from the recorded facilitator admission")
    findings = []
    if "blind_findings" in basis:
        evidence, private = opening.get("review_evidence"), opening.get("blind_swarm")
        validate_blind_swarm(evidence, private)
        recipient = f"seat/{name}" if role == "seat" else "facilitator"
        scoped = blind_material({"review_evidence": evidence}, private, recipient)
        expected = blind_finding_basis(scoped, private)["blind_findings"]
        if expected != basis["blind_findings"]:
            raise ValueError("The trace finding order differs from the recorded blind admission")
        for ordinal in expected["ordinals"]:
            member = private["members"][ordinal - 1]
            findings.append({"ordinal": ordinal, "worker": member["id"],
                             "generation": member["generation"], "result_sequence": member.get("result_sequence")})
    return {**report, "local_sources": {
        "council_id": council, "start_sequence": sequence, "participant": name,
        "grants": [
            {"ordinal": index, **{field: packet["entries"][key][field] for field in ("source", "revision", "commit")
                                  if field in packet["entries"][key]}}
            for index, key in enumerate(grants[:MAX_PASSAGES], 1)
        ],
        **({"blind_findings": findings} if findings else {}),
        **({"memory_lessons": lesson_refs} if lesson_refs else {}),
        **({CODE_SEARCH_RANKS: code_ranks} if code_ranks else {}),
    }}


def _plain_label(text):
    return "".join(char if char.isprintable() else "?" for char in text)


def format_council_inputs(report: dict) -> str:
    status = report["status"].replace("_", " ")
    facilitator = report.get("participant") == "facilitator"
    participant = "facilitator" if facilitator else f"seat {report['seat']} · seat"
    lines = [
        f"Council inputs · attempt {report['provider_attempt_number']} · {status}",
        f"Round {report['round']} · brief revision {report['brief_revision']} · {participant} "
        f"attempt {report['attempt']} · route {report['route_ordinal']}",
    ]
    if basis := report["basis"]:
        if facilitator:
            label = basis["system_origin"].replace("_", " ")
            lines.append(
                f"Facilitator start #{basis['facilitator_started_sequence']} · "
                f"source round {basis['source_round']} seal #{basis['source_seal_sequence']} · {label}"
            )
        else:
            label = "bound Grimoire role" if basis["system_origin"] == "bound_role" else "base role"
            lines.append(f"Seat start #{basis['seat_started_sequence']} · {label} · {basis['passage_count']} passages")
            if prior := report.get(VOTER_PRIOR_BALLOTS):
                lines.append(
                    f"Source round {prior['source_round']} seal #{prior['source_seal_sequence']} · "
                    f"{prior['ballot_count']} prior ballot records"
                )
    if slots := report["adapter_slots"]:
        for slot in _SLOTS:
            row = slots[slot]
            position = f" · message {row['position']}" if row['position'] is not None else ""
            lines.append(f"{slot.capitalize()} at adapter input · {row['status']}{position}")
    local = report.get("local_sources")
    if memory := report.get("private_memory"):
        if memory["selected_count"]:
            state = memory["at_adapter"].replace("_", " ")
            lines.append(f"Private memory · {memory['selected_count']} selected · {state} at adapter input")
        else:
            lines.append("Private memory · no lessons selected")
        refs = {row["ordinal"]: row for row in (local or {}).get("memory_lessons", ())}
        if prepared := memory.get("adapter_lessons"):
            state = prepared["state"].replace("_", " ")
            lines.append(f"Adapter lessons · {state}")
            if prepared["state"] == "observed":
                outside = prepared["unadmitted_count"]
                lines.append(f"  {prepared['prepared_count']} lessons · {outside} outside the selection")
                for ordinal, row in enumerate(prepared["lessons"], 1):
                    position = f" · prepared position {row['position']}" if "position" in row else ""
                    source = f" · {refs[ordinal]['id']}@{refs[ordinal]['revision']}" if ordinal in refs else ""
                    lines.append(f"  Lesson {ordinal} · {row['status']}{position}{source}")
                if omitted := memory["selected_count"] - len(prepared["lessons"]):
                    lines.append(f"  {omitted} more selected lessons")
    local_grants = {row["ordinal"]: row for row in local["grants"]} if local else {}
    code_ranks = {row["ordinal"]: row for row in (local or report).get(CODE_SEARCH_RANKS, ())}
    if local:
        lines.append(f"Local admission #{local['start_sequence']} · {_plain_label(local['participant'])}")
    if basis:
        if findings := basis.get("blind_findings"):
            order = ", ".join(str(ordinal) for ordinal in findings["ordinals"])
            omitted = findings["count"] - len(findings["ordinals"])
            more = f" · {omitted} more" if omitted else ""
            lines.append(f"Blind findings in admitted brief · {order}{more}")
            for row in (local or {}).get("blind_findings", ()):
                receipt = f" · result #{row['result_sequence']}" if row["result_sequence"] is not None else ""
                lines.append(f"  Finding {row['ordinal']} · worker {_plain_label(row['worker'])} · "
                             f"generation {row['generation']}{receipt}")
        if facilitator:
            lines.append(f"Previous round · {basis['ballot_count']} ballot records · {basis['passage_count']} common passages")
        if ballot_basis := basis if facilitator else report.get(VOTER_PRIOR_BALLOTS):
            for row in ballot_basis["ballots"]:
                lines.append(f"  Seat {row['seat']} · {row['state'].replace('_', ' ')}")
            if omitted := ballot_basis["ballot_count"] - len(ballot_basis["ballots"]):
                lines.append(f"  {omitted} more ballot records")
        description = "Common passage" if facilitator else "Grant"
        for ordinal, row in enumerate(basis["passages"], 1):
            kind = row["origin"].replace("_", " ")
            ranks = ", ".join(str(rank) for rank in row.get("ranks", ()))
            lines.append(f"  {description} {ordinal} · {kind} · source bytes [{row['start']}, {row['end']})")
            if source := local_grants.get(ordinal):
                lines.append(f"    {_plain_label(source['source'])} · revision {_plain_label(source['revision'])}")
                if commit := source.get("commit"):
                    lines.append(f"    Git commit {_plain_label(commit)}")
            if ranks:
                omitted = row["rank_count"] - len(row["ranks"])
                rest = f" · {omitted} more" if omitted else ""
                lines.append(f"    Search ranks {ranks}{rest}")
            if row_ranks := code_ranks.get(ordinal):
                formatted = ", ".join(map(str, row_ranks["ranks"]))
                omitted = row_ranks["rank_count"] - len(row_ranks["ranks"])
                rest = f" · {omitted} more" if omitted else ""
                lines.append(f"    Code search receipt ranks {formatted}{rest}")
        if omitted := basis["passage_count"] - len(basis["passages"]):
            lines.append(f"  {omitted} more {description.lower()}s")
    if prepared := report.get("adapter_passages"):
        lines.append(f"Adapter passages · {prepared['state'].replace('_', ' ')}")
        if prepared["state"] == "observed":
            lines.append(f"  {prepared['prepared_count']} passages · {prepared['unadmitted_count']} outside admitted grant IDs")
            for ordinal, row in enumerate(prepared["passages"], 1):
                position = f" · prepared position {row['position']}" if "position" in row else ""
                lines.append(f"  Admitted passage {ordinal} · {row['status']}{position}")
    ballot_observations = [
        (f"HTTP request {row['exchange']}", "wire", row) for row in report.get("wire_ballots", ())
    ]
    if prepared := report.get("adapter_ballots"):
        ballot_observations.insert(0, ("Adapter", "prepared", prepared))
    for label, boundary, observation in ballot_observations:
        state = observation["state"].replace("_", " ")
        lines.append(f"{label} · previous ballots · {state}")
        if observation["state"] == "observed":
            count, outside = observation[f"{boundary}_count"], observation["unadmitted_count"]
            lines.append(f"  {count} ballot records · {outside} outside admitted seats")
            for row in observation["ballots"]:
                position = f" · {boundary} position {row['position']}" if "position" in row else ""
                lines.append(f"  Seat {row['seat']} · {row['state'].replace('_', ' ')} · {row['status']}{position}")
            if positions := observation["positions"]:
                shown = ", ".join(str(pos) for pos in positions)
                more = f" · {outside - len(positions)} more" if outside > len(positions) else ""
                lines.append(f"    Outside positions {shown}{more}")
    for exchange in report.get("wire_exchanges", ()):
        state = exchange["state"].replace("_", " ")
        lines.append(f"HTTP request {exchange['exchange']} · {state}")
        if exchange["state"] == "observed":
            lines.append(f"  {exchange['wire_count']} passage entries at the HTTP boundary")
            for ordinal, row in enumerate(exchange["passages"], 1):
                position = f" · wire position {row['position']}" if "position" in row else ""
                source = f" · {_plain_label(local_grants[ordinal]['source'])}" if ordinal in local_grants else ""
                lines.append(f"  Admitted passage {ordinal}{source} · {row['status']}{position}")
            if grant_scope := exchange.get("grant_scope"):
                count, positions = grant_scope["unadmitted_count"], grant_scope["positions"]
                lines.append(f"  Wire passages outside admitted grant IDs · {count}")
                if positions:
                    shown = ", ".join(str(pos) for pos in positions)
                    more = f" · {count - len(positions)} more" if count > len(positions) else ""
                    lines.append(f"    Wire positions {shown}{more}")
    finding_observations = [
        (f"HTTP request {row['exchange']}", "wire", row) for row in report.get("wire_blind_findings", ())
    ]
    if prepared := report.get("adapter_blind_findings"):
        finding_observations.insert(0, ("Adapter", "prepared", prepared))
    for label, boundary, observation in finding_observations:
        state = observation["state"].replace("_", " ")
        lines.append(f"{label} · blind findings · {state}")
        if observation["state"] != "observed":
            continue
        lines.append(f"  {observation[f'{boundary}_count']} finding entries")
        for row in observation["findings"]:
            position = f" · {boundary} position {row['position']}" if "position" in row else ""
            lines.append(f"  Finding {row['ordinal']} · {row['status']}{position}")
        lines.append(f"  Findings outside admitted IDs · {observation['unadmitted_count']}")
        if positions := observation["positions"]:
            shown = ", ".join(str(pos) for pos in positions)
            omitted = observation["unadmitted_count"] - len(positions)
            more = f" · {omitted} more" if omitted else ""
            lines.append(f"    {boundary.capitalize()} positions {shown}{more}")
    return "\n".join(lines)
