"""Repository-local schedules and their durable worktree handoff outbox."""

from __future__ import annotations

import json
import time
import uuid
from zoneinfo import ZoneInfoNotFoundError

from wairu.sessions.journal import JournalConflict, UninitializedJournal
from wairu.sessions.schedule_mutations import ScheduleMutation
from wairu.sessions.schedule_recurrence import RecurrenceCatchupLimit
from wairu.sessions.schedule_rules import ScheduleRule, local_owner_uid
from wairu.sessions.worktree_handoffs import CATEGORY as HANDOFF_CATEGORY
from wairu.sessions.worktree_handoffs import handoff_opening
from wairu.sessions.worktrees import Worktrees

CATEGORY = "worktree-handoff-schedule"
_SCHEDULES = """SELECT s.id, s.tail, last.body FROM streams s
    JOIN events last ON last.stream=s.id AND last.seq=s.tail
    WHERE s.workspace=? AND s.category=?"""


class WorktreeSchedules:
    """Persist timing and frozen candidate authority in the handoff journal."""

    def __init__(self, worktrees: Worktrees) -> None:
        self.worktrees = worktrees
        self.journal = worktrees.journal
        self.workspace = worktrees.workspace
        self.owner_uid = local_owner_uid()

    def _read(self, db, schedule: str) -> tuple[dict, int]:
        row = db.execute(_SCHEDULES + " AND s.id=?", (self.workspace, CATEGORY, schedule)).fetchone()
        if row is None:
            raise ValueError("Unknown worktree handoff schedule in this repository")
        return self._definition(row["body"]), row["tail"]

    @staticmethod
    def _definition(payload) -> dict:
        definition = json.loads(payload)
        if definition.get("version") not in (1, 2):
            raise ValueError("Unsupported worktree schedule protocol")
        definition.pop("control", None)
        return definition

    def _write(self, db, schedule: str, tail: int, kind: str, definition: dict, *, mutation=None) -> None:
        self.journal.append_in_transaction(
            db, stream=schedule, workspace=self.workspace, parent="local-operator", category=CATEGORY,
            expected_tail=tail, command=mutation.command if mutation else f"{kind}:{tail}", kind=f"schedule.{kind}",
            body={**definition, "control": mutation.receipt} if mutation else definition,
        )

    def create(self, target: tuple[str, str, str], rule: ScheduleRule, *, now: int | None = None) -> dict:
        candidate = self.worktrees.handoff_inputs(*target)
        if now is None:
            now = int(time.time())
        first = rule.anchor_utc if rule.anchor_utc is not None else now
        schedule = uuid.uuid4().hex
        definition = {
            "version": rule.protocol_version, "revision": 1, "state": "active", "owner_uid": self.owner_uid,
            "target": candidate, "rule": rule.record(), "next_due_utc": rule.first(first),
            "last_due_utc": None, "last_handoff": None, "coalesced": 0, "overlap_skipped": 0,
        }
        with self.journal.transaction(write=True) as db:
            self._write(db, schedule, 0, "opened", definition)
        return self._present(schedule, 1, definition)

    @staticmethod
    def _present(schedule: str, tail: int, definition: dict) -> dict:
        start = definition["next_due_utc"]
        try:
            preview = ScheduleRule(**definition["rule"]).preview(start) if start is not None else []
        except ZoneInfoNotFoundError:
            preview = []
        return {"id": schedule, "through_seq": tail, **definition, "next_occurrences": preview}

    def show(self, schedule: str) -> dict:
        try:
            with self.journal.transaction() as db:
                definition, tail = self._read(db, schedule)
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise ValueError("Unknown worktree handoff schedule in this repository") from exc
        return self._present(schedule, tail, definition)

    def list(self, limit: int = 50) -> list[dict]:
        try:
            with self.journal.transaction() as db:
                rows = db.execute(
                    _SCHEDULES + " ORDER BY s.created DESC, s.id LIMIT ?", (self.workspace, CATEGORY, limit),
                ).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            return []
        return [self._present(row["id"], row["tail"], self._definition(row["body"])) for row in rows]

    def history(self, schedule: str, after: int, limit: int) -> list[dict]:
        return self.journal.events(self.workspace, CATEGORY, schedule, after=after, limit=limit)

    def change(
        self, schedule: str, revision: int, action: str, *, rule: ScheduleRule | None = None,
        target: tuple[str, str, str] | None = None, now: int | None = None, command_id: str | None = None,
    ) -> dict:
        # Git preflight precedes the SQLite write lock. Execution rechecks these pins.
        candidate = self.worktrees.handoff_inputs(*target) if target is not None else None
        mutation = ScheduleMutation(command_id, revision, action, rule.record() if rule else None,
                                    candidate) if command_id else None
        if now is None:
            now = int(time.time())
        with self.journal.transaction(write=True) as db:
            definition, tail = self._read(db, schedule)
            if definition["owner_uid"] != self.owner_uid:
                raise ValueError("This schedule belongs to a different local operator")
            if mutation and (saved := mutation.replay(db, schedule)):
                return self._present(schedule, saved[0], self._definition(saved[1]))
            if definition["revision"] != revision:
                raise JournalConflict("Schedule revision changed. Inspect it and retry against the current revision.")
            state = definition["state"]
            if state == "deleted":
                raise ValueError("This schedule was deleted")
            if action == "edit" and rule is not None:
                definition.update(
                    rule=rule.record(), target=candidate or definition["target"],
                    version=max(definition["version"], rule.protocol_version),
                )
                if state == "suspended":
                    definition["state"] = "active"
                definition.pop("suspension", None)
            elif action == "pause" and state == "active":
                definition["state"] = "paused"
            elif action == "resume" and state == "paused":
                definition["state"] = "active"
            elif action == "delete":
                definition["state"] = "deleted"
            else:
                raise ValueError("This transition is unavailable for the current schedule state")

            self._cancel_pending(db, definition["last_handoff"], action)
            definition["revision"] += 1
            definition["next_due_utc"] = None
            if definition["state"] == "active":
                previous = definition["last_due_utc"]
                floor = max(now, previous + 1) if previous is not None else now
                definition["next_due_utc"] = ScheduleRule(**definition["rule"]).first(floor)
            self._write(db, schedule, tail, action, definition, mutation=mutation)
        return self._present(schedule, tail + 1, definition)

    def _last_handoff(self, db, job: str | None):
        if job is None:
            return None
        return db.execute(
            """SELECT s.tail, s.parent, last.kind, last.body,
                      json_extract(first.body, '$.schedule_revision') AS revision
               FROM streams s JOIN events first ON first.stream=s.id AND first.seq=1
               JOIN events last ON last.stream=s.id AND last.seq=s.tail
               WHERE s.workspace=? AND s.category=? AND s.id=?""",
            (self.workspace, HANDOFF_CATEGORY, job),
        ).fetchone()

    def _cancel_pending(self, db, job: str | None, action: str) -> None:
        previous = self._last_handoff(db, job)
        if previous is not None and previous["kind"] == "handoff.opened":
            self.journal.append_in_transaction(
                db, stream=job, workspace=self.workspace, parent=previous["parent"], category=HANDOFF_CATEGORY,
                expected_tail=previous["tail"], command=f"schedule-{action}", kind="handoff.disposition",
                body={"state": "cancelled", "reason": f"schedule_{action}"},
            )

    def deliver(self, now: int, limit: int = 20) -> None:
        """Advance due schedules and enqueue their effects in the same transaction."""
        try:
            with self.journal.transaction() as db:
                rows = db.execute(
                    _SCHEDULES + " AND json_extract(last.body, '$.next_due_utc')<=? "
                    "ORDER BY json_extract(last.body, '$.next_due_utc'), s.id LIMIT ?",
                    (self.workspace, CATEGORY, now, limit),
                ).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            return
        for row in rows:
            with self.journal.transaction(write=True) as db:
                current, tail = self._read(db, row["id"])
                next_due = current["next_due_utc"]
                if current["state"] == "active" and next_due is not None and next_due <= now:
                    kind = self._advance(db, row["id"], current, now)
                    self._write(db, row["id"], tail, kind, current)

    def _advance(self, db, schedule: str, definition: dict, now: int) -> str:
        if definition["owner_uid"] != self.owner_uid:
            definition.update(state="suspended", suspension="operator_changed", next_due_utc=None)
            return "suspended"
        previous = self._last_handoff(db, definition["last_handoff"])
        outcome = None
        if previous is not None and previous["kind"] == "handoff.disposition":
            outcome = json.loads(previous["body"])["state"]
            if outcome == "candidate_stale" and previous["revision"] == definition["revision"]:
                definition.update(state="suspended", suspension="candidate_stale", next_due_utc=None)
                return "suspended"

        try:
            rule = ScheduleRule(**definition["rule"])
            due, missed = rule.coalesce(definition["next_due_utc"], now)
            following = rule.first(due + 1)
        except ZoneInfoNotFoundError:
            definition.update(state="suspended", suspension="timezone_unavailable", next_due_utc=None)
            return "suspended"
        except RecurrenceCatchupLimit:
            definition.update(state="suspended", suspension="recurrence_catchup_limit", next_due_utc=None)
            return "suspended"

        definition.update(last_due_utc=due, next_due_utc=following, coalesced=definition["coalesced"] + missed)
        if previous is not None and (
            outcome == "review_blocked" or (outcome is None and previous["kind"] != "handoff.reviewed")
        ):
            definition["overlap_skipped"] += 1
            return "overlap"

        job = uuid.uuid5(uuid.UUID(schedule), str(due)).hex
        pins = definition["target"]
        self.journal.append_in_transaction(
            db, stream=job, workspace=self.workspace, parent=pins["assignment"], category=HANDOFF_CATEGORY,
            expected_tail=0, command="schedule", kind="handoff.opened",
            body={
                **handoff_opening(job, pins, due), "version": 2, "schedule_id": schedule,
                "schedule_revision": definition["revision"], "schedule_owner_uid": definition["owner_uid"],
            },
        )
        definition["last_handoff"] = job
        return "delivered"
