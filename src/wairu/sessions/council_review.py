"""Project sealed owner-review boundaries and fence commands against a private council."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from wairu.sessions.council_sources import packet_at
from wairu.sessions.journal import JournalWriter, contract_digest


def owner_decision(
    action: str,
    seal: int,
    revision: int,
    operation: str | None,
    question: str | None,
    reason: str | None,
    *,
    comparison: str | None = None,
    against: str | None = None,
    against_index: str | None = None,
    allow_source: list[str] | None = None,
    replace: list[str] | None = None,
) -> dict:
    if action not in {"pass", "redirect", "end", "refresh"}:
        raise ValueError("Choose pass, redirect, refresh or end")
    if seal < 1 or revision < 1:
        raise ValueError("Review needs a positive seal cursor and brief revision")
    if action == "redirect":
        if not question or not question.strip() or not reason or not reason.strip():
            raise ValueError("Redirect requires a new question and a reason")
    elif question is not None or reason is not None:
        raise ValueError("A new question and reason belong to a redirect")
    intent = {"action": action, "seal_seq": seal, "brief_revision": revision}
    if action == "redirect":
        intent.update(question=question.strip(), reason=reason.strip())
    if action == "refresh":
        if comparison is None or not re.fullmatch(r"[0-9a-f]{64}", comparison):
            raise ValueError("Refresh requires --comparison with the digest from council sources")
        intent.update(
            comparison=comparison,
            against=against or "HEAD",
            allowed_sources=sorted(set(allow_source or [])),
            replacements=sorted(replace or []),
        )
        if against_index is not None:
            intent["against_index"] = against_index
    elif comparison is not None or against is not None or against_index is not None or allow_source or replace:
        raise ValueError("Source comparison options belong to a refresh")
    if operation is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", operation):
        raise ValueError(
            "Choose an operation ID of at most 128 letters, digits, dots, dashes or underscores"
        )
    return {**intent, "operation": operation if operation is not None else contract_digest(intent)}


OWNER_VERSIONS = frozenset({3, 4, 5, 6, 7, 8, 9})


@dataclass
class CouncilReview:
    council_id: str
    events: list[dict]

    def __post_init__(self):
        if (
            not self.events
            or self.events[0]["kind"] != "council.opened"
            or self.opened.get("version") not in OWNER_VERSIONS
        ):
            raise ValueError("This council was not opened for owner review")
        if self.opened["version"] in {7, 8, 9}:
            opening_packet = packet_at(self.events, self.events[0]["seq"])
            if self.opened["version"] == 9 and not opening_packet.get("search_hits"):
                raise ValueError("Recorded ranked evidence packet has no search origins")
        if self.opened["version"] == 6 or self.opened.get("voter_roles"):
            roles = self.opened.get("voter_roles")
            base = self.opened.get("voter_system")
            if (
                not isinstance(roles, dict) or not roles or not isinstance(base, str)
                or contract_digest(roles) != self.opened.get("voter_roles_sha256")
                or base != self.opened.get("ballot_instructions")
            ):
                raise ValueError("Recorded council voting role contract is incomplete or changed")
            names = {seat["name"] for seat in self.opened["pinned_seats"]}
            for name, role in roles.items():
                if name not in names or not isinstance(role, dict) or not isinstance(role.get("instructions"), str):
                    raise ValueError("Recorded council voting role has no matching seat or instructions")
                system = base + "\n\n" + role["instructions"]
                if hashlib.sha256(system.encode()).hexdigest() != role.get("system_sha256"):
                    raise ValueError("Recorded council voting instructions changed")

    @classmethod
    def read(cls, writer: JournalWriter) -> CouncilReview:
        events = list(writer.journal.replay(writer.workspace, writer.category, writer.id))
        return cls(writer.id, events)

    @property
    def opened(self) -> dict:
        return self.events[0]["body"]

    @property
    def seals(self) -> list[dict]:
        return [e for e in self.events if e["kind"] == "round.sealed"]

    def report(self, seals: list[dict], *, awaiting: bool) -> dict:
        """Project a specific historical boundary. Later commands cannot change its votes."""
        last = seals[-1]
        history = [e["body"]["decision"] for e in seals]
        result = {**history[-1], "council_id": self.council_id, "rounds": history}
        for key in ("preset", "roster_preview", "review_evidence", "voter_roles", "ballot_instructions"):
            if key in self.opened:
                result[key] = self.opened[key]
        if "budget" in last["body"]:
            result["budget"] = last["body"]["budget"]
        if awaiting:
            result.update(
                status="awaiting_owner",
                round_status=history[-1]["status"],
                boundary={
                    "round": len(history),
                    "seal_seq": last["seq"],
                    "brief_revision": history[-1]["brief_revision"],
                },
            )
        return result

    def inspect(self) -> dict:
        last = self.events[-1]
        if last["kind"] == "council.closed":
            return last["body"]
        if last["kind"] == "round.sealed" and last["body"]["round"] < self.opened["round_limit"]:
            return self.report(self.seals, awaiting=True)
        return {
            "council_id": self.council_id,
            "status": "incomplete",
            "through_seq": last["seq"],
            "owner_decision": next(
                (
                    e["body"]
                    for e in reversed(self.pending_events())
                    if e["kind"] == "owner.decided"
                ),
                None,
            ),
            "unconfirmed": self.unconfirmed(),
            "events": self.events,
        }

    def command_event(self, operation: str) -> dict | None:
        for event in self.events:
            if event["kind"] == "owner.decided":
                request = event["body"]
            elif event["kind"] == "council.closed":
                request = event["body"].get("ended_by_owner")
            else:
                continue
            if request and request["operation"] == operation:
                return event
        return None

    def require_owner(self, parent: str) -> None:
        if self.opened["owner_parent"] != parent:
            raise ValueError("This council belongs to a different parent session")

    def admit(self, intent: dict | None, parent: str) -> dict | None:
        """Return the original result on replay, or validate the boundary for further execution."""
        self.require_owner(parent)
        if intent is None:
            return self.report(self.seals[:1], awaiting=True) if self.seals else None
        accepted = self.command_event(intent["operation"])
        if accepted:
            closed = accepted["kind"] == "council.closed"
            original = accepted["body"]["ended_by_owner"] if closed else accepted["body"]
            if {k: v for k, v in original.items() if k != "applied_sources"} != intent:
                raise ValueError("Operation ID already used for a different council decision")
            if closed:
                return accepted["body"]
        seals = self.seals
        if accepted:
            following = next((e for e in seals if e["seq"] > accepted["seq"]), None)
            if following:
                history = [e for e in seals if e["seq"] <= following["seq"]]
                if following["body"]["round"] < self.opened["round_limit"]:
                    return self.report(history, awaiting=True)
                if self.events[-1]["kind"] == "council.closed":
                    return self.events[-1]["body"]
                # The final seal survived a crash before publication. The owner can finish offline.
                return None
            return None
        if self.events[-1]["kind"] != "round.sealed" or not seals:
            raise ValueError("Council has no available owner-review boundary")
        latest = seals[-1]
        if (latest["seq"], latest["body"]["decision"]["brief_revision"]) != (
            intent["seal_seq"],
            intent["brief_revision"],
        ):
            raise ValueError("Stale council seal or brief revision")
        if latest["body"]["round"] >= self.opened["round_limit"]:
            raise ValueError("Council reached its round limit")
        if (
            intent["action"] == "redirect"
            and intent["question"] == latest["body"]["decision"]["question"]
        ):
            raise ValueError("A redirect must change the question")
        return None

    def pending_events(self) -> list[dict]:
        sealed = self.seals[-1]["seq"] if self.seals else 0
        return [e for e in self.events if e["seq"] > sealed]

    def ready_to_seal(self) -> bool:
        events = self.pending_events()
        returned = {e["body"]["record"]["seat"] for e in events if e["kind"] == "seat.returned"}
        for event in events:
            if event["kind"] == "owner.decided" and "applied_sources" in event["body"]:
                return set(event["body"]["applied_sources"]["review_seats"]) <= returned
        roster = {s["name"] for s in self.opened["pinned_seats"]}
        return returned == roster and (
            not self.seals
            or not self.opened["pinned_facilitator"]
            or any(e["kind"] == "facilitator.returned" for e in events)
        )

    def unconfirmed(self) -> list[dict]:
        pending = {}
        for event in self.pending_events():
            kind, body = event["kind"], event["body"]
            if kind in {"seat.started", "facilitator.started"}:
                role = kind.partition(".")[0]
                key = (role, body.get("seat"))
                pending[key] = {
                    "role": role,
                    "seat": body.get("seat"),
                    "started_seq": event["seq"],
                    "attempt": body.get("attempt", 1),
                }
            elif kind == "seat.returned":
                pending.pop(("seat", body["record"]["seat"]), None)
            elif kind == "facilitator.returned":
                pending.pop(("facilitator", None), None)
            elif kind == "owner.retry_authorized":
                for item in body["requests"]:
                    pending.pop((item["role"], item["seat"]), None)
        return list(pending.values())

    def attempt_numbers(self) -> dict[tuple[str, str | None], int]:
        numbers = {}
        for event in self.pending_events():
            if event["kind"] == "owner.retry_authorized":
                for item in event["body"]["requests"]:
                    numbers[(item["role"], item["seat"])] = item["attempt"] + 1
        return numbers

    async def authorize_retry(
        self, writer: JournalWriter, intent: dict | None, cursor: int | None
    ) -> None:
        pending = self.unconfirmed()
        if cursor is None:
            if pending:
                raise ValueError(
                    "A council request has an unconfirmed outcome. Inspect it, then explicitly authorize --retry-unknown-at with the current journal cursor."
                )
            return
        if intent is not None:
            accepted = self.command_event(intent["operation"])
            if not accepted or accepted["kind"] != "owner.decided":
                raise ValueError("Retry requires the original accepted pass or redirect command")
        for event in self.pending_events():
            if event["kind"] == "owner.retry_authorized" and event["body"]["through_seq"] == cursor:
                if pending:
                    raise ValueError(
                        "A later dispatch has an unconfirmed outcome. Inspect the new cursor."
                    )
                return
        if cursor != writer.tail or not pending:
            raise ValueError("Stale retry cursor or no unconfirmed requests")
        body = {
            "operation": intent["operation"] if intent else None,
            "through_seq": cursor,
            "requests": pending,
            "round": len(self.seals) + 1,
            "brief_revision": intent["brief_revision"] + int(intent["action"] == "redirect")
            if intent
            else 1,
        }
        await writer.record(f"retry-{cursor}", "owner.retry_authorized", body)
        self.events.append({"kind": "owner.retry_authorized", "body": body, "seq": writer.tail})
