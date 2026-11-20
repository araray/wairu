"""Durable receipts for one operator-authorized batch of local review workers."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from wairu.sessions.journal import SessionJournal
from wairu.subagents import SubagentResult


def default_journal() -> SessionJournal:
    return SessionJournal(Path.home() / ".local" / "share" / "wairu" / "journal")


class SwarmReceipts:
    def __init__(self, journal: SessionJournal, workspace: str, parent: str) -> None:
        self.journal = journal
        self.workspace = workspace
        self.parent = parent
        self.id = uuid.uuid4().hex
        self.tail = 0
        self._lock = asyncio.Lock()

    async def record(self, command: str, kind: str, body: dict[str, Any]) -> None:
        async with self._lock:
            write = asyncio.create_task(
                asyncio.to_thread(
                    self.journal.append,
                    stream=self.id,
                    workspace=self.workspace,
                    parent=self.parent,
                    category="swarm",
                    expected_tail=self.tail,
                    command=command,
                    kind=kind,
                    body=body,
                )
            )
            try:
                self.tail = await asyncio.shield(write)
            except asyncio.CancelledError:
                # Allow a committed member to advance the cursor before cancellation closes the batch.
                self.tail = await write
                raise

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
    events = journal.events(workspace, "swarm", batch)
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
    for event in events[1:]:
        kind, body = event["kind"], event["body"]
        if kind == "batch.closed":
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
        "state": state,
        "through_seq": events[-1]["seq"],
        "members": members,
    }
