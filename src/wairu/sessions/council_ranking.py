"""Review independent, sealed council ballots before revealing their authors."""

from collections import Counter
from uuid import NAMESPACE_URL, UUID, uuid5

from wairu.sessions.council_round_diff import (
    sealed_council_rounds,
    sealed_seat_votes,
    sealed_source_packet,
)
from wairu.sessions.journal import JournalConflict, contract_digest

SCHEMA = "wairu.council.ballot-ranking.v1"
_CATEGORY = "council-ballot-ranking"
_BALLOT_FIELDS = ("status", "choice", "rationale", "strongest_objection", "verification")


def _sealed_ballots(journal, db, workspace, ident):
    events = list(journal.replay_in(db, workspace, "council", ident))
    seals, decisions = sealed_council_rounds(ident, events)
    if not seals or decisions[0] is None:
        raise ValueError("Ballot ranking requires a saved first-round seal")
    opening = events[0]["body"]
    owner = db.execute("SELECT parent FROM streams WHERE id=?", (ident,)).fetchone()["parent"]
    if opening.get("owner_parent", owner) != owner:
        raise ValueError("Council ownership differs from the recorded session")
    if opening.get("order", "concurrent") != "concurrent" or opening.get("knowledge", "previous-round") != "previous-round":
        raise ValueError("Ballot ranking requires an independent first round with concurrent, previous-round voting")
    seal, decision = seals[0], decisions[0]
    votes = sealed_seat_votes(decision)
    names = [seat for seat, row in votes.items() if row["status"] in ("voted", "abstained")]
    if not 2 <= len(names) <= 16:
        raise ValueError("Ballot ranking requires two to sixteen valid first-round ballots")
    if any(votes[seat]["carried_from_round"] is not None
           or any(field not in votes[seat] for field in _BALLOT_FIELDS) for seat in names):
        raise ValueError("The first round lacks complete independent ballots")
    # Mix the admission order using the exact private seal. Reopening the
    # preview gives the same labels without writing an event or revealing seats.
    seal_digest = contract_digest(seal["body"])
    names.sort(key=lambda seat: contract_digest({"council": ident, "seal": seal_digest, "seat": seat}))
    authors = {chr(ord("A") + index): seat for index, seat in enumerate(names)}
    cards = [{"label": label, **{field: votes[seat][field] for field in _BALLOT_FIELDS}} for label, seat in authors.items()]
    packet = sealed_source_packet(events, seal["seq"], decision)
    grants = {tuple(packet["seats"].get(seat, ())) for seat in names} if packet else set()
    view = {
        "schema": SCHEMA, "council_id": ident, "round": 1, "seal_sequence": seal["seq"],
        "question": decision["question"], "options": decision["options"],
        "same_source_grants": len(grants) <= 1,
        "excluded": dict(Counter(row["status"] for seat, row in votes.items() if seat not in names)),
        "cards": cards,
    }
    view["review_sha256"] = contract_digest({**view, "seal": seal_digest, "authors": authors})
    records = {row["seat"]: row for row in decision["seats"]}
    identities = {
        label: {"seat": seat, **{field: records[seat][field]
                               for field in ("requested", "resolved", "configured_instance", "reported_model")
                               if records[seat].get(field)}}
        for label, seat in authors.items()
    }
    return owner, view, identities


def _saved_ranking(journal, db, workspace, stream, source, review_sha256, labels):
    scope = db.execute("SELECT workspace,parent,category FROM streams WHERE id=?", (stream,)).fetchone()
    if scope is None:
        return None
    if tuple(scope) != (workspace, source, _CATEGORY):
        raise ValueError("Ballot ranking is outside this recorded council")
    events = list(journal.replay_in(db, workspace, _CATEGORY, stream))
    if len(events) != 1 or events[0]["kind"] != "ranking.closed":
        raise ValueError("Invalid ballot ranking receipt")
    row = events[0]["body"]
    if (row.keys() != {"review_sha256", "order", "note"} or row["review_sha256"] != review_sha256
            or not isinstance(row["order"], list) or len(row["order"]) != len(labels)
            or any(not isinstance(label, str) for label in row["order"]) or set(row["order"]) != labels
            or not isinstance(row["note"], str)):
        raise ValueError("Ballot ranking no longer matches the sealed preview")
    return {**row, "recorded_at": events[0]["at"]}


def council_ballot_ranking(journal, workspace, council_id, *, owners=(), order=None, expect=None, note=None):
    """Read a blind preview, or freeze one complete ranking and reveal its authors."""
    try:
        ident = UUID(council_id).hex
    except (ValueError, AttributeError):
        raise ValueError("Supply a recorded council ID") from None
    if order is None and (expect is not None or note is not None):
        raise ValueError("--expect and --note belong to a submitted --order")
    if order is not None and expect is None:
        raise ValueError("Preview the ballots first, then use the displayed digest with --expect")
    if note is not None and (len(note) > 2000 or any(not (char.isprintable() or char.isspace()) for char in note)):
        raise ValueError("Ranking notes must contain at most 2,000 printable characters")
    stream = uuid5(NAMESPACE_URL, f"{SCHEMA}:{ident}").hex
    with journal.transaction(write=order is not None) as db:
        if order is None:
            db.execute("BEGIN")
        parent, view, identities = _sealed_ballots(journal, db, workspace, ident)
        digest, labels = view["review_sha256"], set(identities)
        saved = _saved_ranking(journal, db, workspace, stream, ident, digest, labels)
        if order is not None:
            if parent not in owners:
                raise ValueError("Record the ranking from the council's owning session")
            if expect != digest:
                raise JournalConflict("The preview digest changed. Read the sealed ballots again.")
            positions = [label.strip().upper() for label in order.split(",")]
            if len(positions) != len(labels) or set(positions) != labels:
                raise ValueError("Rank every displayed label exactly once in a comma-separated order")
            row = {"review_sha256": digest, "order": positions, "note": (note or "").strip()}
            if saved is None:
                journal.append_in_transaction(db, stream=stream, workspace=workspace, parent=ident, category=_CATEGORY,
                                              expected_tail=0, command="rank", kind="ranking.closed", body=row)
                saved = _saved_ranking(journal, db, workspace, stream, ident, digest, labels)
            elif any(saved[key] != value for key, value in row.items()):
                raise JournalConflict("This round already has a ranking and its authors were revealed")
    if saved is None:
        return {**view, "blind": True}
    by_label = {card["label"]: card for card in view["cards"]}
    view["cards"] = [{**by_label[label], **identities[label], "rank": index}
                     for index, label in enumerate(saved["order"], 1)]
    return {**view, "blind": False, "ranking": {field: saved[field] for field in ("order", "note", "recorded_at")}}


def format_council_ballot_ranking(report, command="wairu council rank"):
    from wairu.host.job_access import plain_output

    lines = [f"Council ballots · {report['council_id']} · first round",
             "Blind preview" if report["blind"] else "Recorded ranking", report["question"]]
    if not report["same_source_grants"]:
        lines.append("Scoped evidence grants differed between ballots.")
    if report["excluded"]:
        lines.append("Excluded · " + ", ".join(f"{count} {status}" for status, count in sorted(report["excluded"].items())))
    for card in report["cards"]:
        label = f"Ballot {card['label']}" if report["blind"] else (
            f"{card['rank']}. Ballot {card['label']} · {card['seat']} · {card.get('resolved') or 'served route unavailable'}"
        )
        lines.extend(("", label, f"Choice · {card['choice'] or 'abstained'}", card["rationale"],
                      f"Objection · {card['strongest_objection']}", f"Verify · {card['verification']}"))
        if reported := card.get("reported_model"):
            lines.append(f"Provider reported {reported}")
    if report["blind"]:
        lines.extend(("", "List every ballot label in your preferred order, separated by commas.",
                      f"{command} {report['council_id']} --order ORDER --expect {report['review_sha256']}"))
    elif note := report["ranking"]["note"]:
        lines.extend(("", f"Review note · {note}"))
    return plain_output("\n".join(lines))
