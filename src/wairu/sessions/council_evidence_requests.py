"""Project bounded requests from sealed votes and link scoped follow-up evidence."""

from __future__ import annotations

import json
from uuid import UUID

from wairu.sessions.journal import contract_digest

REQUEST_PROTOCOL = 1
ASSESSMENTS = ("supported", "still_missing")


def parse_requests(value) -> list[dict]:
    if not isinstance(value, list) or len(value) > 4:
        raise ValueError("A ballot can specify up to four evidence requests")
    rows = []
    for item in value:
        if (
            not isinstance(item, dict)
            or item.keys() != {"kind", "need", "why"}
            or item["kind"] not in ("source", "verification")
        ):
            raise ValueError("Invalid evidence request")
        row = {"kind": item["kind"]}
        for field in ("need", "why"):
            text = item[field]
            if (
                not isinstance(text, str) or not text.strip() or not text.isprintable()
                or len(text.encode("utf-8")) > 512
            ):
                raise ValueError("Evidence request text must be printable and at most 512 UTF-8 bytes")
            row[field] = text.strip()
        if row in rows:
            raise ValueError("Duplicate evidence request")
        rows.append(row)
    return rows


def sealed_requests(council_id: str, seals) -> list[dict]:
    rows = []
    for event in seals:
        if event["kind"] != "round.sealed":
            continue
        body = event["body"]
        for record in body.get("decision", {}).get("seats", ()):
            if record["status"] not in ("voted", "abstained") or record.get("carried_from"):
                continue
            for ordinal, item in enumerate(parse_requests(record.get("evidence_requests", [])), 1):
                row = {"council_id": council_id, "round": body["round"], "seal": event["seq"],
                       "seat": record["seat"], "ordinal": ordinal, **item}
                rows.append({"id": contract_digest(row)[:24], **row})
    return rows


def select_request(council_id: str, events, identity: str) -> dict:
    if events and events[0]["body"].get("evidence_requests") == REQUEST_PROTOCOL:
        for request in sealed_requests(council_id, events):
            if request["id"] == identity:
                return request
    raise ValueError("Unknown sealed evidence request in the parent council")


def _followup_result(plan: dict, memo: dict) -> str:
    if memo.get("poll") != plan:
        return "missing"
    answer = plan["answer_request"]
    request = answer["request"]
    seat = next((row for row in memo.get("seats", ()) if row["seat"] == request["seat"]), None)
    if seat is None or seat.get("status") not in ("voted", "abstained"):
        return "missing"
    delivery = seat.get("source_delivery", {})
    if (
        delivery.get("status") != "returned"
        or delivery.get("packet_sha256") != plan["packet_sha256"]
        or delivery.get("entries") != answer["entries"]
    ):
        return "missing"
    assessment = seat.get("evidence_assessment")
    if assessment is None:
        return "supplied"
    return assessment if assessment in ASSESSMENTS else "missing"


def read_requests(journal, workspace: str, council_id: str) -> list[dict]:
    parent = UUID(council_id).hex
    with journal.transaction() as db:
        db.execute("BEGIN")
        events = list(journal.replay_in(db, workspace, "council", parent))
        if not events or events[0]["body"].get("evidence_requests") != REQUEST_PROTOCOL:
            return []
        sealed = {row["id"]: row for row in sealed_requests(parent, events)}
        requests = {identity: {**row, "state": "open", "followups": []} for identity, row in sealed.items()}
        if not requests:
            return []
        rows = db.execute(
            "SELECT stream.id, json_extract(open.body,'$.poll') AS plan, tip.kind, "
            "CASE WHEN tip.kind='council.closed' THEN tip.body END AS memo FROM streams AS stream "
            "JOIN events AS open ON open.stream=stream.id AND open.seq=1 AND open.kind='council.opened' "
            "JOIN events AS tip ON tip.stream=stream.id AND tip.seq=stream.tail "
            "WHERE stream.workspace=? AND stream.category='council' AND json_extract(open.body,'$.poll.parent')=? "
            "AND json_type(open.body,'$.poll.answer_request')='object' ORDER BY stream.rowid",
            (workspace, parent),
        )
        for row in rows:
            plan = json.loads(row["plan"])
            request = plan["answer_request"]["request"]
            identity = request["id"]
            if request != sealed.get(identity):
                continue
            observed = requests[identity]
            state = _followup_result(plan, json.loads(row["memo"])) if row["memo"] else "in_poll"
            observed["followups"].append({"council_id": row["id"], "name": plan["name"], "state": state,
                                          "packet_sha256": plan["packet_sha256"]})
            observed["state"] = state
        return list(requests.values())
