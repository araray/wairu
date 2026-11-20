"""Durable receipts for one operator-authorized batch of local review workers."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from wairu.sessions.journal import SessionJournal
from wairu.subagents import SubagentResult


def default_journal() -> SessionJournal:
    return SessionJournal(Path.home() / ".local" / "share" / "wairu" / "journal")


class SwarmReceipts:
    def __init__(
        self, journal: SessionJournal, workspace: str, parent: str, batch: str | None = None
    ) -> None:
        self.journal = journal
        self.workspace = workspace
        self.parent = parent
        self.id = uuid.uuid4().hex if batch is None else uuid.UUID(batch).hex
        self.generation = 1
        self.tail = 0
        self._lock = asyncio.Lock()

    @contextmanager
    def claim(self) -> Iterator[None]:
        """Hold a local cross-process coordinator lock until close or process death."""
        directory = self.journal.path.parent
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / f"{self.id}.lease"
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        os.close(fd)
        with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as lock:
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
                    raise ValueError("Another coordinator owns this batch") from exc
                raise
            yield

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
                    command=f"{self.generation}:{command}",
                    kind=kind,
                    body={**body, "generation": self.generation},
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
    # Batches initially use at most 258 events. Recovery can add generations.
    while len(events) and len(events) % 500 == 0:
        page = journal.events(workspace, "swarm", batch, after=events[-1]["seq"])
        if not page:
            break
        events.extend(page)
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
    for event in events[1:]:
        kind, body = event["kind"], event["body"]
        if kind == "batch.resumed":
            state = "open"
            generation = body["generation"]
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
        "state": state,
        "generation": generation,
        "through_seq": events[-1]["seq"],
        "members": members,
    }
