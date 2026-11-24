"""Run scheduled verification and review of one exact worktree candidate."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable

from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalConflict,
    JournalWriter,
    UninitializedJournal,
    contract_digest,
)
from wairu.sessions.schedule_rules import local_owner_uid
from wairu.sessions.worktree_advice import pinned_council_id
from wairu.sessions.worktrees import Worktrees

CATEGORY = "worktree-handoff"
_READY = ("handoff.opened", "handoff.started", "handoff.verified", "handoff.retried")
_TERMINAL = ("reviewed", "cancelled", "candidate_stale", "verification_failed", "verification_unconfirmed")
_ID = re.compile(r"[0-9a-f]{32}")
Review = Callable[[dict, list[int]], Awaitable[dict]]


def handoff_opening(job: str, pins: dict, due: int | None) -> dict:
    return {"version": 1, **pins, "due_utc": due, "verifier_round": uuid.uuid5(uuid.UUID(job), "verifier").hex}


def _require_owner(state: dict) -> None:
    if "schedule_id" in state and state["schedule_owner_uid"] != local_owner_uid():
        raise ValueError("This scheduled handoff belongs to a different local operator")


def handoff_progress(db, scopes: dict[str, str]) -> dict[str, dict]:
    """Project the latest scheduled handoff per worktree from a caller's journal snapshot."""
    marks = ",".join("?" for _ in scopes)
    rows = db.execute(f"""SELECT s.id, s.parent, s.workspace, last.kind, last.body,
                                json_extract(first.body,'$.due_utc') AS due_utc
                         FROM streams s
                         JOIN events first ON first.stream=s.id AND first.seq=1
                         JOIN events last ON last.stream=s.id AND last.seq=s.tail
                         WHERE s.category=? AND s.parent IN ({marks}) AND s.id=(
                             SELECT latest.id FROM streams latest
                             WHERE latest.parent=s.parent AND latest.workspace=s.workspace AND latest.category=?
                             ORDER BY latest.created DESC, latest.id LIMIT 1)""",
                      (CATEGORY, *scopes, CATEGORY)).fetchall()
    states = {
        "handoff.opened": "queued", "handoff.started": "verifying",
        "handoff.verified": "reviewing", "handoff.retried": "reviewing", "handoff.reviewed": "reviewed",
    }
    return {
        row["parent"]: {
            "id": row["id"], "due_utc": row["due_utc"],
            "state": json.loads(row["body"])["state"] if row["kind"] == "handoff.disposition" else states[row["kind"]],
        }
        for row in rows if row["workspace"] == scopes[row["parent"]]
    }


def _view(events: list[dict]) -> dict:
    state = {
        **events[0]["body"],
        "state": "queued",
    }
    for event in events[1:]:
        kind, body = event["kind"], event["body"]
        if kind == "handoff.started":
            state["state"] = "verifying"
        elif kind == "handoff.verified":
            state.update(state="reviewing", verification=body)
        elif kind == "handoff.retried":
            state["state"] = "reviewing"
            state.pop("block", None)
        elif kind == "handoff.reviewed":
            state.update(state="reviewed", council=body)
        elif kind == "handoff.disposition":
            state.update(body)
    state["through_seq"] = events[-1]["seq"]
    return state


class WorktreeHandoffs:
    """Private, repository-scoped one-shot workflow queue."""

    def __init__(self, worktrees: Worktrees):
        self.worktrees = worktrees
        self.journal = worktrees.journal
        self.workspace = worktrees.workspace

    def _events(self, job: str) -> list[dict]:
        if not _ID.fullmatch(job):
            raise ValueError("Expected a worktree handoff ID")
        try:
            events = list(self.journal.replay(self.workspace, CATEGORY, job))
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise ValueError("Unknown worktree handoff in this repository") from exc
        if not events or events[0]["kind"] != "handoff.opened":
            raise ValueError("Unknown worktree handoff protocol")
        opening = events[0]["body"]
        version = opening.get("version")
        if version not in (1, 2) or (version == 2 and not {"schedule_id", "schedule_revision", "schedule_owner_uid"} <= opening.keys()):
            raise ValueError("Unknown worktree handoff protocol")
        return events

    def _writer(self, job: str, assignment: str) -> JournalWriter:
        return JournalWriter(self.journal, self.workspace, assignment, CATEGORY, job)

    def _lookup(self, job: str) -> bool:
        try:
            with self.journal.transaction() as db:
                return db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category=?",
                                  (job, self.workspace, CATEGORY)).fetchone() is not None
        except (FileNotFoundError, UninitializedJournal):
            return False

    def _queue_id(self, assignment: str, base: str, head: str, due: int | None) -> str:
        request = {"assignment": assignment, "base": base, "head": head, "due_utc": due}
        return uuid.uuid5(uuid.NAMESPACE_URL,
                          f"wairu:worktree-handoff:{self.workspace}:{contract_digest(request)}").hex

    def enqueue_pinned(self, db, pins: dict, due: int | None = None) -> str:
        """Join an already checked candidate to the caller's admission transaction."""
        job = self._queue_id(pins["assignment"], pins["base"], pins["head"], due)
        self.journal.append_in_transaction(
            db, stream=job, workspace=self.workspace, parent=pins["assignment"], category=CATEGORY,
            expected_tail=0, command="schedule", kind="handoff.opened", body=handoff_opening(job, pins, due),
        )
        return job

    def enqueue(self, assignment: str, base: str, head: str, due: int | None = None) -> dict:
        job = self._queue_id(assignment, base, head, due)
        if not self._lookup(job):
            pins = self.worktrees.handoff_inputs(assignment, base, head)
            with self.journal.transaction(write=True) as db:
                self.enqueue_pinned(db, pins, due)
        return self.show(job)

    def show(self, job: str) -> dict:
        return {**_view(self._events(job)), "id": job}

    def list(self, limit: int = 50) -> list[dict]:
        try:
            rows = self.journal.streams(self.workspace, CATEGORY, limit=limit)
        except (FileNotFoundError, UninitializedJournal):
            return []
        return [self.show(row["id"]) for row in rows]

    def due(self, now: int, limit: int = 20) -> list[str]:
        try:
            with self.journal.transaction() as db:
                return [row["id"] for row in db.execute(
                    """SELECT s.id FROM streams s
                        JOIN events first ON first.stream=s.id AND first.seq=1
                        JOIN events last ON last.stream=s.id AND last.seq=s.tail
                        WHERE s.workspace=? AND s.category=? AND last.kind IN (?, ?, ?, ?)
                          AND (json_extract(first.body,'$.schedule_id') IS NULL
                               OR json_extract(first.body,'$.schedule_owner_uid') IS ?)
                          AND (last.kind != 'handoff.opened' OR coalesce(json_extract(first.body,'$.due_utc'),?)<=?)
                        ORDER BY coalesce(json_extract(first.body,'$.due_utc'),
                                          cast(strftime('%s',s.created) AS integer)),s.created,s.id LIMIT ?""",
                    (self.workspace, CATEGORY, *_READY, local_owner_uid(), now, now, limit),
                )]
        except (FileNotFoundError, UninitializedJournal):
            return []

    async def run_due(
        self, review: Review, *, may_start: Callable[[], bool] | None = None,
    ) -> AsyncIterator[dict]:
        """Process one bounded batch, checking the coordinator before each claim."""
        from wairu.sessions.worktree_schedules import WorktreeSchedules

        now = int(time.time())
        await asyncio.to_thread(WorktreeSchedules(self.worktrees).deliver, now)
        for job in await asyncio.to_thread(self.due, now):
            if may_start is not None and not may_start():
                return
            try:
                yield await self.run(job, review)
            except CoordinatorBusy:
                continue

    def control(self, job: str, action: str) -> dict:
        state = self.show(job)
        _require_owner(state)
        writer = self._writer(job, state["assignment"])
        with writer.claim():
            state = self.show(job)
            if action == "cancel":
                if state["state"] == "cancelled":
                    return state
                if state["state"] in _TERMINAL:
                    raise ValueError("The handoff has already reached a terminal state")
                kind, body = "handoff.disposition", {"state": "cancelled"}
            elif action == "retry":
                if state["state"] != "review_blocked":
                    raise ValueError("Retry requires a handoff blocked at review")
                kind, body = "handoff.retried", {}
            else:
                raise ValueError("Choose cancel or retry")
            tail = state["through_seq"]
            self.journal.append(
                stream=job, workspace=self.workspace, parent=writer.parent, category=CATEGORY,
                expected_tail=tail, command=f"{action}:{tail}", kind=kind, body=body,
            )
        return self.show(job)

    async def run(self, job: str, review: Review, *, now: int | None = None) -> dict:
        state = self.show(job)
        _require_owner(state)
        writer = self._writer(job, state["assignment"])
        lock_id = uuid.uuid5(uuid.NAMESPACE_URL,
                             f"wairu:worktree-handoff-worker:{self.workspace}:{writer.parent}").hex
        assignment_lease = self._writer(lock_id, writer.parent)
        with assignment_lease.claim(), writer.claim():
            state = self.show(job)
            if state["state"] in (*_TERMINAL, "review_blocked"):
                return state
            if now is None:
                now = int(time.time())
            if state["state"] == "queued" and state["due_utc"] is not None and now < state["due_utc"]:
                return state
            writer.tail = state["through_seq"]
            if state["state"] == "queued":
                try:
                    await writer.record("start", "handoff.started", {})
                except JournalConflict:
                    current = self.show(job)
                    if current["state"] == "cancelled":
                        return current
                    raise
            try:
                binding = await asyncio.to_thread(
                    self.worktrees.handoff_inputs, state["assignment"], state["base"], state["head"],
                )
            except CoordinatorBusy:
                raise
            except (OSError, ValueError):
                return await self._disposition(writer, "candidate_stale")
            if any(state[key] != value for key, value in binding.items()):
                return await self._disposition(writer, "candidate_stale")

            verification = state.get("verification")
            if verification is None:
                try:
                    verification = await asyncio.to_thread(
                        self.worktrees.verify_profile, state["assignment"], state["base"], state["head"],
                        state["verifier_round"],
                    )
                except CoordinatorBusy:
                    raise
                except (OSError, ValueError):
                    return await self._disposition(writer, "candidate_stale")
                if verification["state"] != "passed":
                    failure = ("verification_unconfirmed" if verification["state"] == "unconfirmed"
                               else "candidate_stale" if verification["state"] == "superseded"
                               else "verification_failed")
                    return await self._disposition(writer, failure, verification=verification)
                await writer.record("verified", "handoff.verified", verification)

            receipts = [check["seq"] for check in verification["checks"]]
            try:
                packet = await asyncio.to_thread(
                    self.worktrees.council_packet, state["assignment"], state["base"], state["head"], receipts,
                )
            except CoordinatorBusy:
                raise
            except (OSError, ValueError):
                return await self._disposition(writer, "candidate_stale")
            council = pinned_council_id(packet)
            try:
                await review(state, receipts)
                memo = await asyncio.to_thread(self._closed_memo, council, packet, state["assignment"])
            except CoordinatorBusy:
                raise
            except (OSError, ValueError):
                memo = None
            if memo is None:
                return await self._disposition(writer, "review_blocked", block={"council": council})
            if await asyncio.to_thread(self._packet_changed, state, receipts, packet):
                return await self._disposition(writer, "candidate_stale")
            await writer.record("reviewed", "handoff.reviewed", memo)
        return self.show(job)

    def _packet_changed(self, state, receipts, packet):
        try:
            return self.worktrees.council_packet(
                state["assignment"], state["base"], state["head"], receipts,
            ) != packet
        except CoordinatorBusy:
            raise
        except (OSError, ValueError):
            return True

    async def _disposition(self, writer, state, **evidence):
        await writer.record(f"disposition:{writer.tail}", "handoff.disposition", {"state": state, **evidence})
        return self.show(writer.id)

    def _closed_memo(self, council, packet, assignment):
        policy = self.worktrees.reviewer_profile(assignment)
        events = list(self.journal.replay(policy["workspace"], "council", council))
        if not events or events[-1]["kind"] != "council.closed":
            return None
        final = events[-1]
        report = final["body"]
        if report.get("review_evidence") != packet or report.get("council_id") != council:
            return None
        if report.get("status") == "ended" or len(report.get("rounds", ())) != policy["preset"]["max_rounds"]:
            return None
        return {
            "id": council, "seq": final["seq"], "evidence_sha256": packet["sha256"],
            "recommendation": report["recommendation"], "status": report["status"],
        }
