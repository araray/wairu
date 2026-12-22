"""Recover selected failed ballots from an immutable independent Council round."""

import json
from uuid import UUID

from wairu.sessions.journal import contract_digest

_SCHEMA = "wairu.council.ballot-retry.v1"
_FEEDBACK_SCHEMA = "wairu.council.ballot-retry.v2"
_CONVERSATION_SCHEMA = "wairu.council.ballot-retry.v3"
_FEEDBACK_FIELDS = ("previous_output_feedback", "previous_citation_feedback")
_RETRYABLE = {"failed", "timed_out", "invalid_ballot"}
_EXCLUDED = {
    "private_council", "workflow", "finding_review", "poll", "decision_method", "blind_swarm",
    "budget_id", "transport", "evidence_requests", "consultation", "order", "knowledge",
}
_BRIEF_FIELDS = ("question", "options", "voter_system", "voter_roles", "review_evidence", "source_packet", "quorum")


def _conversation_scope(opened):
    if "conversation_id" in opened:
        return {"id": opened["conversation_id"], "owner": opened.get("owner_parent")}
    return None


def _valid_conversation_scope(scope):
    return (isinstance(scope, dict) and scope.keys() == {"id", "owner"}
            and isinstance(scope["id"], str) and bool(scope["id"])
            and isinstance(scope["owner"], str) and scope["owner"].startswith("session/")
            and len(scope["owner"]) > len("session/"))


def _parent(rows):
    if not rows or [row["kind"] for row in (rows[0], *rows[-2:])] != [
        "council.opened", "round.sealed", "council.closed",
    ]:
        raise ValueError("Choose a Council with a sealed, closed decision")
    opened, seal, closed = rows[0]["body"], rows[-2], rows[-1]["body"]
    decision = seal["body"]["decision"]
    scope = _conversation_scope(opened)
    valid_owner = (_valid_conversation_scope(scope) if scope is not None else
                   opened.get("owner_parent") in {"operator", "local-cli"})
    if (
        not valid_owner or _EXCLUDED & opened.keys()
        or opened.get("pinned_facilitator") or not opened.get("pinned_seats") or not opened.get("voter_system")
        or (opened.get("review_evidence") or {}).get("reviewer_profile_sha256")
        or seal["body"]["round"] != 1 or decision.get("brief_revision") != 1
        or closed.get("status") != "unresolved" or decision.get("status") != "unresolved"
        or any(closed.get(key) != decision.get(key) for key in ("seats", "question", "options", "votes", "support"))
        or any(opened.get(key) != decision.get(key) for key in ("question", "options", "quorum"))
    ):
        raise ValueError("Retry ballots from an unresolved independent first round of an unbudgeted Lite Council")
    rows_by_name = {row["seat"]: row for row in decision["seats"]}
    if list(rows_by_name) != [seat["name"] for seat in opened["pinned_seats"]] or any(
        seat.get("engine", "lite") != "lite" or seat.get("pool_name") or seat.get("openrouter_quote")
        for seat in opened["pinned_seats"]
    ) or not any(row["status"] == "voted" for row in rows_by_name.values()):
        raise ValueError("Ballot retry needs a direct Lite roster with at least one completed vote")
    from wairu.sessions.council_research import conversation_research_digest

    research_scope = conversation_research_digest(scope["id"]) if scope else None
    for entry in (opened.get("source_packet") or {}).get("entries", {}).values():
        proof = entry.get("research", {})
        if "conversation_sha256" in proof and proof["conversation_sha256"] != research_scope:
            raise ValueError("Conversation research can only be reused within its original conversation")
    return opened, seal, rows_by_name


def _carried(parent_id, seal, row):
    return {
        **{key: value for key, value in row.items() if key not in {"citation_entry_corrections", "provider_diagnostics"}},
        "usage": None,
        "carried_from": row.get("carried_from") or {
            "council_id": parent_id, "round": 1, "seal_seq": seal["seq"],
        },
    }


def _context(opened):
    return {key: opened.get(key) for key in _BRIEF_FIELDS}


def ballot_retry_id(plan):
    return contract_digest(plan)[:32]


def _retry_feedback(opened, records, seats, generation):
    from wairu.sessions.council import _previous_citation_feedback, _previous_output_feedback

    packet = opened.get("source_packet")
    feedback = {}
    for name in seats:
        notes = {}
        if generation.get("include_prior_output_feedback"):
            output = _previous_output_feedback(
                records[name], 1, version=generation.get("output_feedback_version"),
                ballot_field_chars=generation.get("ballot_field_chars", 0),
                ballot_max_citations=generation.get("ballot_max_citations", 0), replacement=True,
            )
            if output:
                notes["previous_output_feedback"] = output
        if packet and generation.get("include_prior_citation_feedback"):
            citation = _previous_citation_feedback(
                records[name], packet, 1, line_citations=generation.get("line_citations", False),
                version=generation.get("citation_feedback_version"),
            )
            if citation:
                notes["previous_citation_feedback"] = citation
        if notes:
            feedback[name] = notes
    return feedback


def prepare_ballot_retry(parent_id, rows, replacements, generation, seat_seconds, *, with_feedback=True):
    opened, seal, records = _parent(rows)
    names = {seat.name for seat in replacements}
    if (not names or len(names) != len(replacements)
            or any(name not in records or records[name]["status"] not in _RETRYABLE for name in names)
            or any(seat.engine != "lite" or seat.pool_name or seat.openrouter_quote for seat in replacements)):
        raise ValueError("Use --replace SEAT=INSTANCE:MODEL for distinct failed, timed-out or invalid ballots")
    plan = {
        "schema": _SCHEMA, "parent": parent_id, "seal_seq": seal["seq"],
        "opening_sha256": contract_digest(opened), "seal_sha256": contract_digest(seal["body"]),
        "brief_sha256": contract_digest(_context(opened)), "seat_seconds": seat_seconds, "generation": generation,
        "replacements": {seat.name: seat.target for seat in replacements},
        "carried": {name: contract_digest(_carried(parent_id, seal, row))
                    for name, row in records.items() if name not in names},
    }
    if with_feedback and (feedback := _retry_feedback(opened, records, plan["replacements"], generation)):
        plan.update(schema=_FEEDBACK_SCHEMA, feedback=feedback)
    if scope := _conversation_scope(opened):
        plan.update(schema=_CONVERSATION_SCHEMA, conversation=scope)
    return plan


def load_ballot_retry_parent(db, workspace, plan):
    if not _valid_retry_plan(plan):
        raise ValueError("Invalid Council ballot retry plan")
    records = db.execute("""
        SELECT event.seq,event.kind,event.body FROM streams AS stream
        JOIN events AS event ON event.stream=stream.id AND event.seq IN (1,?,stream.tail)
        WHERE stream.workspace=? AND stream.id=? AND stream.category='council'
        ORDER BY event.seq
    """, (plan["seal_seq"], workspace, plan["parent"]))
    rows = [{**dict(row), "body": json.loads(row["body"])} for row in records]
    opened, seal, decisions = _parent(rows)
    replacements = plan["replacements"]
    carried = {name: _carried(plan["parent"], seal, row) for name, row in decisions.items() if name not in replacements}
    if (
        contract_digest(opened) != plan["opening_sha256"] or contract_digest(seal["body"]) != plan["seal_sha256"]
        or contract_digest(_context(opened)) != plan["brief_sha256"]
        or _conversation_scope(opened) != plan.get("conversation")
        or any(name not in decisions or decisions[name]["status"] not in _RETRYABLE for name in replacements)
        or {name: contract_digest(row) for name, row in carried.items()} != plan["carried"]
    ):
        raise ValueError("Ballot retry no longer matches the original sealed decision")
    if plan["schema"] != _SCHEMA and (
        plan.get("feedback", {}) != _retry_feedback(opened, decisions, replacements, plan["generation"])
    ):
        raise ValueError("Ballot retry feedback differs from the original sealed decision")
    return opened, carried


def _valid_retry_plan(plan):
    schema = plan.get("schema")
    if schema == _CONVERSATION_SCHEMA:
        if not _valid_conversation_scope(plan.get("conversation")):
            return False
    elif schema not in {_SCHEMA, _FEEDBACK_SCHEMA} or "conversation" in plan:
        return False
    if "feedback" not in plan:
        return schema != _FEEDBACK_SCHEMA
    feedback = plan.get("feedback")
    return bool(
        schema != _SCHEMA and isinstance(feedback, dict) and feedback
        and feedback.keys() <= plan["replacements"].keys()
        and all(isinstance(notes, dict) and notes and set(notes) <= set(_FEEDBACK_FIELDS)
                and all(isinstance(note, dict) and note.keys() == {"round", "issue", "instruction"}
                        and type(note["round"]) is int and note["round"] == 1
                        and isinstance(note["issue"], str) and isinstance(note["instruction"], str)
                        for note in notes.values())
                for notes in feedback.values())
    )


def verify_ballot_retry(identifier, rows):
    from wairu.sessions.council import Seat, summarize_round

    opened = rows[0]["body"]
    plan = opened["ballot_retry"]
    targets = {row["seat"]: row["target"] for row in opened["roster"]}
    replacements, carried = plan["replacements"], plan["carried"]
    generation = opened.get("generation_policy", {})
    planned_generation = plan["generation"]
    native = generation.get("structured_ballots", [])
    native_options = {"structured_ballots", "constrain_line_citations", "strict_numbered_ballots",
                      "constrain_finding_lines", "constrain_question_quotes", "require_quote_citation_array"}
    dynamic = native_options if planned_generation.get("structured_ballots") == "auto" else set()
    seats = [Seat.from_record(row) for row in opened["pinned_seats"]]
    scope = plan.get("conversation")
    if (
        not _valid_retry_plan(plan) or ballot_retry_id(plan) != identifier or UUID(plan["parent"]).hex != plan["parent"]
        or plan["parent"] == identifier or not replacements or not carried or replacements.keys() & carried.keys()
        or replacements.keys() | carried.keys() != targets.keys()
        or any(targets.get(name) != target for name, target in replacements.items())
        or [(seat.name, seat.target) for seat in seats] != list(targets.items())
        or any(seat.engine != "lite" or seat.pool_name or seat.openrouter_quote for seat in seats)
        or contract_digest(_context(opened)) != plan["brief_sha256"] or opened["seat_seconds"] != plan["seat_seconds"]
        or {k: v for k, v in generation.items() if k not in dynamic}
        != {k: v for k, v in planned_generation.items() if k not in dynamic}
        or (dynamic and (not isinstance(native, list) or not set(native) <= replacements.keys()))
        or opened["round_limit"] != 1 or _EXCLUDED & opened.keys()
        or _conversation_scope(opened) != scope or opened.get("owner_parent") != (scope["owner"] if scope else "local-cli")
        or opened.get("pinned_facilitator")
    ):
        raise ValueError("Invalid Council ballot retry opening")
    receipts = {}
    for event in rows[1:]:
        kind, body = event["kind"], event["body"]
        if kind == "seat.started" and replacements.get(body["seat"]) != body["requested"]:
            raise ValueError("Council ballot retry dispatch differs from its admitted replacement")
        if kind in {"seat.carried", "seat.returned"}:
            record = body["record"]
            name = record["seat"]
            if (kind == "seat.carried" and carried.get(name) != contract_digest(record)) or (
                kind == "seat.returned" and record.get("requested") != replacements.get(name)
            ):
                raise ValueError("Council ballot retry receipt differs from its admission")
            if kind == "seat.returned":
                expected = plan.get("feedback", {}).get(name, {})
                source = {"council_id": plan["parent"], "seal_seq": plan["seal_seq"]} if expected else None
                if ({key: record[key] for key in _FEEDBACK_FIELDS if key in record} != expected
                        or record.get("feedback_source") != source):
                    raise ValueError("Council replacement ballot feedback differs from its admission")
            receipts[name] = record
        if kind == "round.sealed" or (kind == "council.closed" and body.get("status") != "ended"):
            decision = body["decision"] if kind == "round.sealed" else body
            if decision["seats"] != [receipts.get(name) for name in targets]:
                raise ValueError("Council ballot retry seal differs from its receipts")
            expected = summarize_round(opened["question"], opened["options"], seats, decision["seats"],
                                       quorum=opened.get("quorum"))
            if any(decision.get(key) != value for key, value in expected.items()):
                raise ValueError("Council ballot retry result differs from its recorded quorum")
