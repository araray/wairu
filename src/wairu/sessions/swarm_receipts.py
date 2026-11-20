"""Durable receipts for one operator-authorized batch of local review workers."""

from __future__ import annotations

from typing import Any

from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.swarm_scheduling import RouteScheduler
from wairu.subagents import SubagentResult


class SwarmReceipts(JournalWriter):
    def __init__(
        self, journal: SessionJournal, workspace: str, parent: str, batch: str | None = None
    ) -> None:
        super().__init__(journal, workspace, parent, "swarm", batch)
        self.generation = 1

    async def record(self, command: str, kind: str, body: dict[str, Any]) -> None:
        await super().record(
            f"{self.generation}:{command}", kind, {**body, "generation": self.generation}
        )

    async def member_event(self, ordinal: int, result: SubagentResult | None) -> None:
        if result is None:
            await self.record(f"start-{ordinal}", "member.started", {"ordinal": ordinal})
        else:
            await self.record(
                f"result-{ordinal}",
                "member.result",
                {"ordinal": ordinal, "result": result.to_dict()},
            )


def read_swarm(journal: SessionJournal, workspace: str, batch: str) -> dict[str, Any]:
    """Project persisted evidence. A started member can still have an unknown outcome."""
    events = list(journal.replay(workspace, "swarm", batch))
    if not events or events[0]["kind"] != "batch.opened":
        raise ValueError("Missing swarm admission record")
    opened = events[0]["body"]
    if opened.get("version") != 1:
        raise ValueError("Unsupported swarm receipt version")
    members = [
        {"ordinal": i, "id": f"{batch}/{i}", "item": item, "state": "queued"}
        for i, item in enumerate(opened["items"], 1)
    ]
    state = "open"
    generation = 1
    deadline = opened.get("generation_deadline")
    for event in events[1:]:
        kind, body = event["kind"], event["body"]
        if kind == "batch.resumed":
            state = "open"
            generation = body["generation"]
            deadline = body.get("generation_deadline")
            for ordinal in body["ordinals"]:
                member = members[ordinal - 1]
                prior = {"generation": member.get("generation", 1), "state": member["state"]}
                if "result" in member:
                    prior["result"] = member.pop("result")
                member.setdefault("history", []).append(prior)
                member.update(state="queued", generation=generation)
        elif kind == "batch.closed":
            state = body["state"]
        elif kind in {"member.started", "member.result"}:
            member = members[body["ordinal"] - 1]
            if kind == "member.started":
                member["state"] = "started"
            else:
                member["state"] = "completed" if body["result"]["ok"] else "failed"
                member["result"] = body["result"]
        else:
            raise ValueError("Unknown swarm state transition")
    return {
        "batch_id": batch,
        "session_id": opened["session_id"],
        "description": opened["description"],
        **({"budget_id": opened["budget_id"]} if "budget_id" in opened else {}),
        **({"fork": opened["fork"]} if "fork" in opened else {}),
        **(
            {"routes": RouteScheduler(journal, workspace).snapshot(batch, generation)}
            if opened.get("route_schedule") == 1
            else {}
        ),
        "state": state,
        "generation": generation,
        **({"generation_deadline": deadline} if deadline is not None else {}),
        "through_seq": events[-1]["seq"],
        "members": members,
    }
