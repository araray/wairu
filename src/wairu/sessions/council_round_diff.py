"""Compare what two sealed council rounds decided and what each seat received."""

from collections import Counter
from uuid import UUID

from wairu.sessions.council_decision import quorum_explanation, sealed_quorum_evidence
from wairu.sessions.council_memo import closed_round_decisions
from wairu.sessions.council_sources import packet_at
from wairu.sessions.journal import contract_digest

SCHEMA = "wairu.council.round-diff.v1"
_BALLOT_FIELDS = ("rationale", "strongest_objection", "verification")
_CITATION_FIELDS = ("field", "entry_id", "start", "end", "quote_sha256")
_SUPPORT_FIELDS = ("distinct_routes", "distinct_model_identities", "votes_short",
                   "missing_required_seats", "diversity_shortfall")


def read_council_round_diff(journal, workspace, council_id, before=None, after=None):
    try:
        identifier = UUID(council_id).hex
    except (ValueError, AttributeError):
        raise ValueError("Supply a recorded council ID") from None
    events = list(journal.replay(workspace, "council", identifier))
    seals, decisions = sealed_council_rounds(identifier, events)
    if len(seals) < 2:
        raise ValueError("A round comparison needs two sealed rounds")
    if after is None:
        after = len(seals)
    if before is None and type(after) is int:
        before = after - 1
    if type(before) is not int or type(after) is not int or not 1 <= before < after <= len(seals):
        raise ValueError("Choose two sealed rounds in chronological order")
    first, last = decisions[before - 1], decisions[after - 1]
    if first is None or last is None:
        raise ValueError("An older metadata-only seal needs its closed memo before comparison")
    if first["options"] != last["options"]:
        raise ValueError("The sealed rounds differ in their decision options")
    start, end = ((row["seq"], row["body"]) for row in (seals[before - 1], seals[after - 1]))
    old_packet = sealed_source_packet(events, start[0], first)
    new_packet = sealed_source_packet(events, end[0], last)
    history = [event for event in events if start[0] < event["seq"] < end[0] and event["kind"] == "owner.decided"]
    old_votes, new_votes = sealed_seat_votes(first), sealed_seat_votes(last)
    old = sealed_round_summary(before, start, first, old_packet)
    new = sealed_round_summary(after, end, last, new_packet)
    seats = []
    for name in dict.fromkeys((*old_votes, *new_votes)):
        prior, current = old_votes.get(name), new_votes.get(name)
        evidence = _evidence_delta(name, old_packet, new_packet, history)
        seats.append({"seat": name, "before": prior, "after": current, "evidence": evidence})
    return {
        "schema": SCHEMA, "council_id": identifier, "before": old, "after": new,
        "brief_changed": (old["brief_revision"], old["question"]) != (new["brief_revision"], new["question"]),
        "packet_changed": old["packet_sha256"] != new["packet_sha256"],
        "owner_actions": [
            {"sequence": event["seq"], **{key: event["body"][key] for key in ("action", "reason", "comparison")
                                         if key in event["body"]}} for event in history
        ],
        "seats": seats,
    }


def sealed_council_rounds(identifier, events):
    if not events or events[0]["kind"] != "council.opened":
        raise ValueError("Missing council opening receipt")
    seals = [event for event in events if event["kind"] == "round.sealed"]
    if any(seal["body"].get("round") != number for number, seal in enumerate(seals, 1)):
        raise ValueError("Council seals do not follow round order")
    if events[-1]["kind"] == "council.closed":
        decisions = closed_round_decisions(identifier, events[-1]["body"], [(s["seq"], s["body"]) for s in seals])
    else:
        decisions = [seal["body"].get("decision") for seal in seals]
    return seals, decisions


def sealed_source_packet(events, sequence, decision):
    packet = packet_at(events, sequence)
    digest = packet["sha256"] if packet else None
    if decision.get("source_packet_sha256", digest) != digest or (
        packet and contract_digest({key: value for key, value in packet.items() if key != "sha256"}) != digest
    ):
        raise ValueError("Sealed source packet differs from its recorded evidence")
    return packet


def sealed_round_summary(number, seal, decision, packet):
    at, body = seal
    support = decision.get("support", {})
    tally = []
    for option in decision["options"]:
        stats = support.get(option, {})
        tally.append({"option": option, "votes": decision["votes"][option],
                      **{key: stats[key] for key in _SUPPORT_FIELDS if key in stats}})
    quorum = sealed_quorum_evidence(decision)
    return {
        "round": number, "seal_sequence": at, "seal_sha256": contract_digest(body),
        "brief_revision": decision.get("brief_revision", 1), "question": decision["question"],
        "status": decision["status"], "recommendation": decision["recommendation"],
        "packet_sha256": packet["sha256"] if packet else None,
        "tally": tally,
        **({"quorum": quorum} if quorum else {}),
    }


def sealed_seat_votes(decision):
    options, votes = decision["options"], Counter()
    recommendation = decision["recommendation"]
    if (decision["status"] not in {"advisory", "unresolved"}
            or (recommendation is not None and recommendation not in options)):
        raise ValueError("Invalid recommendation in a sealed council round")
    rows = {}
    for record in decision["seats"]:
        name, state = record["seat"], record["status"]
        ballot = record.get("ballot") or {}
        choice = ballot.get("choice")
        if name in rows or (choice is not None and choice not in options) or (state == "voted" and choice is None):
            raise ValueError("Invalid ballot in a sealed council round")
        if state == "voted":
            votes[choice] += 1
        carried = record.get("carried_from") or {}
        rows[name] = {
            "status": state, "choice": choice, "route": record.get("resolved"),
            "dissent": state == "voted" and recommendation not in (None, choice),
            "carried_from_round": carried.get("round"),
            **({"carried_from_seal": carried["seal_seq"]} if "seal_seq" in carried else {}),
            "citations": [{key: citation[key] for key in _CITATION_FIELDS}
                          for citation in record.get("source_citations", ())],
            **{key: ballot[key] for key in _BALLOT_FIELDS if key in ballot},
        }
    tally = decision["votes"]
    if set(tally) != set(options) or any(type(tally[option]) is not int or tally[option] != votes[option] for option in options):
        raise ValueError("The sealed tally differs from its recorded ballots")
    return rows


def _evidence_delta(seat, before, after, history):
    old = (before or {}).get("seats", {}).get(seat, ())
    new = (after or {}).get("seats", {}).get(seat, ())
    lineage = {entry: entry for entry in old}
    for record in history:
        if refresh := record["body"].get("applied_sources"):
            lineage = {entry: refresh["mapping"].get(current) for entry, current in lineage.items()}
    targets = set(new)
    retained, removed, replacements = set(), [], []
    for entry, successor in lineage.items():
        if successor not in targets:
            removed.append(entry)
            continue
        retained.add(successor)
        if successor != entry:
            replacements.append({"from": entry, "to": successor,
                                 "content_changed": before["entries"][entry]["content_sha256"] !=
                                 after["entries"][successor]["content_sha256"]})
    return {"before_count": len(old), "after_count": len(new), "removed": removed,
            "added": [entry for entry in new if entry not in retained], "replaced": replacements}


def _vote_label(vote):
    if vote is None:
        return "absent"
    text = vote["choice"] or vote["status"]
    if vote["dissent"]:
        text += " · dissent"
    if vote["carried_from_round"] is not None:
        text += f" · carried from round {vote['carried_from_round']}"
    return text


def format_council_round_diff(report):
    from wairu.host.job_access import plain_output

    old, new = report["before"], report["after"]
    lines = [f"Council rounds {old['round']} → {new['round']}"]
    for row in (old, new):
        tally = ", ".join(f"{entry['option']} {entry['votes']}" for entry in row["tally"])
        recommendation = f" · recommends {row['recommendation']}" if row["recommendation"] is not None else ""
        lines.extend((f"Round {row['round']} · brief {row['brief_revision']} · seal #{row['seal_sequence']}",
                      f"  {row['question']}", f"  {row['status']}{recommendation} · {tally}"))
        if quorum := row.get("quorum"):
            lines.extend(f"  {line}" for line in quorum_explanation(quorum))
    for action in report["owner_actions"]:
        reason = f" · {action['reason']}" if "reason" in action else ""
        lines.append(f"Owner {action['action']} #{action['sequence']}{reason}")
    lines.append("Evidence packet changed" if report["packet_changed"] else "Evidence packet unchanged")
    for item in report["seats"]:
        prior, current = item["before"], item["after"]
        lines.append(f"{item['seat']} · {_vote_label(prior)} → {_vote_label(current)}")
        evidence = item["evidence"]
        if evidence["added"] or evidence["removed"] or evidence["replaced"]:
            changed = sum(row["content_changed"] for row in evidence["replaced"])
            moved = len(evidence["replaced"]) - changed
            lines.append(f"  Evidence · {len(evidence['added'])} added · {len(evidence['removed'])} removed · "
                         f"{changed} changed bytes · {moved} same bytes at a new address")
        previous_citations, current_citations = ((vote or {}).get("citations", ()) for vote in (prior, current))
        added = sum(row not in previous_citations for row in current_citations)
        removed = sum(row not in current_citations for row in previous_citations)
        if added or removed:
            lines.append(f"  Citations · {added} added · {removed} removed")
        for field in _BALLOT_FIELDS:
            previous, present = (prior or {}).get(field), (current or {}).get(field)
            if previous != present:
                label = field.replace("_", " ").capitalize()
                if previous:
                    lines.append(f"  Previous {label.lower()} · {previous}")
                if present:
                    lines.append(f"  {label} · {present}")
            elif field == "strongest_objection" and present:
                lines.append(f"  Strongest objection · {present}")
    return plain_output("\n".join(lines))
