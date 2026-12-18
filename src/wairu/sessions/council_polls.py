"""Named follow-up votes pinned to one closed parent council and its electorate."""

from __future__ import annotations

import json
from contextlib import closing, suppress
from pathlib import Path
from uuid import UUID

from wairu.sessions.council_evidence_requests import select_request
from wairu.sessions.council_research import research_receipt
from wairu.sessions.council_sources import (
    RATIONALE_CITATION_POLICY,
    REQUIRED_RATIONALE_POLICY,
    freeze_evidence,
    packet_at,
    select_packet_voters,
)
from wairu.sessions.council_workgroups import (
    parent_roles,
    parent_seats,
    read_workgroups,
    reference,
    require_current_workgroup,
    require_name,
)
from wairu.sessions.journal import UnknownJournalStream, contract_digest
from wairu.workspace_instructions import read_regular_prefix

_SCHEMA = "wairu.council.poll.v1"
MAX_POLL_QUESTION_BYTES = 24 * 1024
_INHERITED_CITATION_SETTINGS = frozenset({"citation_policy", "line_citations"})


def read_poll_question(path) -> str:
    path = Path(path).resolve(strict=True)
    try:
        data, truncated = read_regular_prefix(path.parent, path.name, None, MAX_POLL_QUESTION_BYTES)
    except ValueError as exc:
        raise ValueError("Choose a regular UTF-8 poll question file") from exc
    if data is None:
        raise FileNotFoundError("The poll question file is unavailable")
    if truncated:
        raise ValueError("The poll question file exceeds 24 KiB")
    return data.decode("utf-8")


def poll_id(parent: str, name: str) -> str:
    return contract_digest({"schema": _SCHEMA, "parent": parent, "name": name})[:32]


def _route(seat) -> dict:
    return {
        "name": seat.name, "target": seat.target,
        **({"instance": seat.instance} if seat.instance else {}),
        **({"adapter": seat.adapter} if seat.adapter else {}),
        **({"candidates": [
            {key: row[key] for key in ("provider", "instance", "model")} for row in seat.pool.offers
        ]} if seat.pool else {}),
        **({"destinations": seat.destination_bindings()} if seat.destination_bindings() else {}),
    }


def require_poll_voters(plan: dict, seats) -> None:
    actual = [_route(seat) for seat in seats]
    expected = plan["voters"]
    if len(actual) != len(expected) or any(
        any(current.get(key) != value for key, value in saved.items() if key != "destinations")
        or any(seat.destination_bindings().get(key) != value for key, value in saved.get("destinations", {}).items())
        for seat, current, saved in zip(seats, actual, expected, strict=True)
    ):
        raise ValueError("The frozen poll electorate's configured routes changed")


def prepare_poll(
    journal, workspace, parent, name, question, options, voters, *, reuse_evidence=False, budget=None,
    answer_request=None, cite=None, cite_read=None, cite_index=None, cite_search=None, source_ref=None,
    source_workspace=False, config_path=None, stop=None, workgroup=None, cite_json=None, cite_receipt=None,
):
    from wairu.sessions.council import Seat

    parent = UUID(parent).hex
    require_name(name, "poll")
    if (not question or len(question.encode()) > MAX_POLL_QUESTION_BYTES or not 2 <= len(options) <= 12
            or any(not option or len(option.encode()) > 256 for option in options) or len(set(options)) != len(options)):
        raise ValueError("Supply a question up to 24 KiB and 2 to 12 distinct options of at most 256 bytes each")
    events = list(journal.replay(workspace, "council", parent))
    if not events or events[0]["kind"] != "council.opened" or events[-1]["kind"] != "council.closed":
        raise ValueError("A follow-up poll needs a closed parent council")
    opened, memo = events[0]["body"], events[-1]
    seal = next((event for event in reversed(events) if event["kind"] == "round.sealed"), None)
    if seal is None:
        raise ValueError("The parent council has no sealed round")
    group = None
    if workgroup is not None:
        if voters:
            raise ValueError("Choose a workgroup or individual voters")
        group = read_workgroups(journal, workspace, parent, workgroup)
        if budget is not None and budget != group["budget"]:
            raise ValueError("The workgroup's revision supplies this poll's shared budget")
        seats = [Seat.from_record(row) for row in group["seats"]]
        names, roles = {seat.name for seat in seats}, group["roles"]
        budget, guarded = group["budget"], group["guarded_stream"]
    else:
        roster = parent_seats(opened)
        available = {seat.name for seat in roster}
        names = set(voters) if voters else available
        if (voters and len(voters) != len(names)) or not 2 <= len(names) <= 16 or names - available:
            raise ValueError("Choose 2 to 16 distinct voting seats from the parent council")
        seats = [seat for seat in roster if seat.name in names]
        roles = parent_roles(opened, names)
        budget = budget or opened.get("budget_id")
        guarded = bool(opened.get("transport")) or any(seat.pool_name for seat in seats)
    request = select_request(parent, events, answer_request) if answer_request is not None else None
    new_evidence = bool(cite or cite_read or cite_index or cite_search or cite_json or cite_receipt)
    if reuse_evidence and new_evidence:
        raise ValueError("Choose the parent's packet or fresh citations for this poll")
    code_receipts = any(not research_receipt(spec) for spec in cite_receipt or ())
    if (source_ref is not None or source_workspace) and not (cite or cite_read or cite_json or code_receipts):
        raise ValueError("Select file passages to set a source revision")
    if source_ref is not None and (source_workspace or code_receipts):
        raise ValueError("Choose either --source-ref or --source-workspace")
    if request and (not new_evidence or request["seat"] not in names):
        raise ValueError("An evidence follow-up needs fresh citations and the original requesting voter")
    packet = None
    if new_evidence:
        packet = freeze_evidence(
            cite, cite_read, cite_index, [seat.name for seat in seats], source_ref,
            cite_search=cite_search, cite_json=cite_json, cite_receipt=cite_receipt, workspace=source_workspace,
            config_path=config_path, stop=stop,
        )
    elif reuse_evidence:
        previous = packet_at(events, seal["seq"])
        if previous is None:
            raise ValueError("The parent round has no seat-scoped source packet to reuse")
        if any(row.get("origin") == "research" and "conversation_sha256" in row["research"]
               for row in previous["entries"].values()):
            raise ValueError("Conversation research stays in its private Council. Use new evidence for an operator poll.")
        packet = select_packet_voters(previous, [seat.name for seat in seats])
    response = None
    if request:
        entries = packet["seats"][request["seat"]]
        if not entries:
            raise ValueError("Grant at least one fresh passage to the requesting voter")
        response = {"request": request, "entries": entries}
    if guarded and not budget:
        raise ValueError("The inherited routes require a guarded shared budget")
    plan = {
        "schema": _SCHEMA, "name": name, "parent": parent, "seal": seal["seq"],
        "seal_sha256": contract_digest(seal["body"]), "memo": memo["seq"], "memo_sha256": contract_digest(memo["body"]),
        "voters": [_route(seat) for seat in seats], "roles": roles,
        "brief_sha256": contract_digest({"question": question, "options": options}),
        "packet_sha256": packet["sha256"] if packet else None,
        "budget": budget, "guarded_stream": guarded, "seat_seconds": opened.get("seat_seconds", 120),
        **({"workgroup": reference(group)} if group else {}),
        **({"answer_request": response} if response else {}),
    }
    if reuse_evidence:
        plan["line_citations"] = bool(memo["body"].get("generation_policy", {}).get("line_citations"))
        if memo["body"].get("citation_policy") in (RATIONALE_CITATION_POLICY, REQUIRED_RATIONALE_POLICY):
            plan["citation_policy"] = (
                REQUIRED_RATIONALE_POLICY if packet.get("required_rationale") else RATIONALE_CITATION_POLICY
            )
        # A poll created before these settings were inherited keeps its
        # exact frozen plan when opened again with the same arguments.
        first = None
        with suppress(UnknownJournalStream), closing(journal.replay(workspace, "council", poll_id(parent, name))) as rows:
            first = next(rows, None)
        if first and first["kind"] == "council.opened" and (saved := first["body"].get("poll")):
            matching = {key: value for key, value in plan.items()
                        if key not in _INHERITED_CITATION_SETTINGS or key in saved}
            if saved == {**matching, "sha256": contract_digest(matching)}:
                return saved, seats, packet
    return {**plan, "sha256": contract_digest(plan)}, seats, packet


def validate_poll_opening(council_id: str, opened: dict) -> None:
    from wairu.sessions.council import Seat

    plan = opened["poll"]
    if (
        plan.get("schema") != _SCHEMA or poll_id(plan["parent"], plan["name"]) != council_id
        or plan.get("sha256") != contract_digest({key: value for key, value in plan.items() if key != "sha256"})
        or plan["brief_sha256"] != contract_digest({"question": opened["question"], "options": opened["options"]})
        or plan["packet_sha256"] != opened.get("source_packet", {}).get("sha256")
        or ("citation_policy" in plan and (
            plan["citation_policy"] not in (RATIONALE_CITATION_POLICY, REQUIRED_RATIONALE_POLICY)
            or plan["citation_policy"] != opened.get("citation_policy")
        ))
        or ("line_citations" in plan and (
            type(plan["line_citations"]) is not bool
            or plan["line_citations"] != bool(opened.get("generation_policy", {}).get("line_citations"))
        ))
        or plan["budget"] != opened.get("budget_id") or plan["guarded_stream"] != bool(opened.get("transport"))
        or plan["seat_seconds"] != opened["seat_seconds"]
        or opened.get("round_limit") != 1 or opened.get("order") != "fixed" or opened.get("knowledge")
        or plan["roles"] != parent_roles(opened, opened.get("voter_roles", {}))
    ):
        raise ValueError("Invalid frozen council poll admission")
    require_poll_voters(plan, [Seat.from_record(seat) for seat in opened["pinned_seats"]])
    if answer := plan.get("answer_request"):
        request = answer["request"]
        entries = answer["entries"]
        packet = opened.get("source_packet", {})
        if (request["council_id"] != plan["parent"] or not entries
                or entries != packet.get("seats", {}).get(request["seat"])):
            raise ValueError("The poll's evidence grant does not match its linked request")


def require_poll_parent(db, *, writer, opened: dict) -> None:
    """Check both immutable parent coordinates inside the child's opening transaction."""
    from wairu.sessions.council import Seat

    validate_poll_opening(writer.id, opened)
    plan = opened["poll"]
    events = db.execute(
        "SELECT event.seq,event.kind,event.body FROM events AS event JOIN streams AS stream ON stream.id=event.stream "
        "WHERE stream.workspace=? AND stream.category='council' AND stream.id=? AND event.seq IN (?,?) ORDER BY event.seq",
        (writer.workspace, plan["parent"], plan["seal"], plan["memo"]),
    ).fetchall()
    if [(row["seq"], row["kind"], contract_digest(json.loads(row["body"]))) for row in events] != [
        (plan["seal"], "round.sealed", plan["seal_sha256"]), (plan["memo"], "council.closed", plan["memo_sha256"]),
    ]:
        raise ValueError("The poll's parent memo or sealed round changed")
    parent_memo = json.loads(events[-1]["body"])
    if ("citation_policy" in plan and parent_memo.get("citation_policy")
            not in (RATIONALE_CITATION_POLICY, REQUIRED_RATIONALE_POLICY)):
        raise ValueError("The poll's rationale citation policy differs from its parent")
    if ("line_citations" in plan
            and plan["line_citations"] != bool(parent_memo.get("generation_policy", {}).get("line_citations"))):
        raise ValueError("The poll's rationale citation format differs from its parent")
    if workgroup := plan.get("workgroup"):
        group = require_current_workgroup(db, writer.workspace, plan["parent"], workgroup)
        if (
            plan["voters"] != [_route(Seat.from_record(row)) for row in group["seats"]]
            or any(plan[key] != group[key] for key in ("roles", "budget", "guarded_stream", "seat_seconds"))
        ):
            raise ValueError("The poll differs from its appointed workgroup")
    if answer := plan.get("answer_request"):
        request = answer["request"]
        rows = [
            {"seq": row["seq"], "kind": row["kind"], "body": json.loads(row["body"])}
            for row in db.execute("SELECT seq,kind,body FROM events WHERE stream=? AND seq IN (1,?) ORDER BY seq",
                                  (plan["parent"], request["seal"]))
        ]
        if select_request(plan["parent"], rows, request["id"]) != request:
            raise ValueError("The poll's sealed evidence request changed")


def list_polls(journal, workspace, parent):
    parent = UUID(parent).hex
    with journal.transaction() as db:
        if not db.execute("SELECT 1 FROM streams WHERE workspace=? AND category='council' AND id=?", (workspace, parent)).fetchone():
            raise ValueError("Unknown parent council in this workspace")
        rows = db.execute(
            "SELECT stream.id, json_extract(open.body,'$.poll') AS poll, tip.kind FROM streams AS stream "
            "JOIN events AS open ON open.stream=stream.id AND open.seq=1 "
            "JOIN events AS tip ON tip.stream=stream.id AND tip.seq=stream.tail "
            "WHERE stream.workspace=? AND stream.category='council' AND open.kind='council.opened' "
            "AND json_extract(open.body,'$.poll.parent')=? ORDER BY stream.created DESC,stream.id LIMIT 100",
            (workspace, parent),
        )
        return [{"council_id": row["id"], "state": "closed" if row["kind"] == "council.closed" else "open",
                 "poll": json.loads(row["poll"])} for row in rows]
