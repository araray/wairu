"""Project sealed owner-review boundaries and fence commands against a private council."""

from __future__ import annotations

import re
from dataclasses import dataclass

from wairu.sessions.journal import JournalWriter, contract_digest


def owner_decision(
    action: str,
    seal: int,
    revision: int,
    operation: str | None,
    question: str | None,
    reason: str | None,
) -> dict:
    if action not in {"pass", "redirect", "end"}:
        raise ValueError("Choose pass, redirect or end")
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
    if operation is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", operation):
        raise ValueError(
            "Choose an operation ID of at most 128 letters, digits, dots, dashes or underscores"
        )
    return {**intent, "operation": operation if operation is not None else contract_digest(intent)}


@dataclass
class CouncilReview:
    council_id: str
    events: list[dict]

    def __post_init__(self):
        if (
            not self.events
            or self.events[0]["kind"] != "council.opened"
            or self.opened.get("version") != 3
        ):
            raise ValueError("This council was not opened for owner review")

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
        for key in ("preset", "review_evidence"):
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
        return {"council_id": self.council_id, "status": "incomplete", "events": self.events}

    def admit(self, intent: dict, parent: str) -> dict | None:
        """Return the original result on replay, or validate the boundary for further execution."""
        if self.opened["owner_parent"] != parent:
            raise ValueError("This council belongs to a different parent session")
        operation = intent["operation"]
        accepted = None
        for event in self.events:
            body = event["body"]
            previous = (
                body
                if event["kind"] == "owner.decided"
                else body.get("ended_by_owner")
                if event["kind"] == "council.closed"
                else None
            )
            if previous and previous["operation"] == operation:
                if previous != intent:
                    raise ValueError("Operation ID already used for a different council decision")
                if event["kind"] == "council.closed":
                    return body
                accepted = event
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
            if self.unknown_attempts():
                raise ValueError(
                    "A council request has an unconfirmed outcome. Inspect the journal before another dispatch."
                )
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

    def unknown_attempts(self) -> set[tuple[str, str]]:
        pending = set()
        for event in self.pending_events():
            kind, body = event["kind"], event["body"]
            if kind == "seat.started":
                pending.add(("seat", body["seat"]))
            elif kind == "seat.returned":
                pending.discard(("seat", body["record"]["seat"]))
            elif kind == "facilitator.started":
                pending.add(("facilitator", ""))
            elif kind == "facilitator.returned":
                pending.discard(("facilitator", ""))
        return pending
