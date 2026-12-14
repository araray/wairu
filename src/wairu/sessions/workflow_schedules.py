"""Durable schedule definitions and delivery for typed workflow occurrences."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from zoneinfo import ZoneInfoNotFoundError

from wairu.sessions.council_search import SEARCH_CATEGORY
from wairu.sessions.journal import CoordinatorBusy, JournalConflict, UninitializedJournal
from wairu.sessions.schedule_mutations import ScheduleMutation
from wairu.sessions.schedule_recurrence import RecurrenceCatchupLimit
from wairu.sessions.schedule_rules import MAX_APPROVAL_TTL, ScheduleRule, local_owner_uid
from wairu.sessions.spending import BUDGET_CHANGES, BudgetLedger
from wairu.sessions.workflow_notifications import (
    deliver_notifications,
    enqueue_notification,
    notification_history,
    revoke_notifications,
)
from wairu.sessions.workflows import ACTIVE_STATES, WORKER_BLOCKED, YIELDED, Workflows
from wairu.sessions.workflows import CATEGORY as WORKFLOW

CATEGORY = "workflow-schedule"
BATCH_SIZE = 20
_WEBHOOK_PROTOCOL = 3
_APPROVAL_ALERT_PROTOCOL = 4
_SCHEDULES = """SELECT s.id, s.tail, last.body FROM streams s
    JOIN events last ON last.stream=s.id AND last.seq=s.tail
    WHERE s.workspace=? AND s.category=?"""
RunOccurrence = Callable[[str, int], Awaitable[dict]]


def _schedule_protocol(version, webhook):
    if webhook is None:
        return version
    required = _APPROVAL_ALERT_PROTOCOL if webhook.get("approvals") else _WEBHOOK_PROTOCOL
    return max(version, required)


class WorkflowSchedules:
    def __init__(self, workflows: Workflows) -> None:
        self.workflows = workflows
        self.journal = workflows.journal
        self.workspace = workflows.workspace

    def _read(self, db, schedule: str) -> tuple[dict, int]:
        row = db.execute(
            _SCHEDULES + " AND s.id=?", (self.workspace, CATEGORY, schedule)
        ).fetchone()
        if row is None:
            raise ValueError("Unknown workflow schedule in this workspace")
        return self._definition(row["body"]), row["tail"]

    @staticmethod
    def _definition(payload: str) -> dict:
        definition = json.loads(payload)
        if definition.get("version") not in (1, 2, _WEBHOOK_PROTOCOL, _APPROVAL_ALERT_PROTOCOL):
            raise ValueError("Unsupported workflow schedule protocol")
        definition.pop("plan", None)
        definition.pop("control", None)
        return definition

    def _write(self, db, schedule, tail, action, definition, *, plan=None, mutation=None):
        self.journal.append_in_transaction(
            db,
            stream=schedule,
            workspace=self.workspace,
            parent="local-operator",
            category=CATEGORY,
            expected_tail=tail,
            command=mutation.command if mutation else f"{action}:{tail}",
            kind=f"schedule.{action}",
            body={**definition, **({"plan": plan} if plan is not None else {}),
                  **({"control": mutation.receipt} if mutation else {})},
        )

    def create(
        self, plan: dict, rule: ScheduleRule, approval_ttl: int, *, now: int | None = None,
        webhook: dict | None = None,
    ) -> dict:
        if not 1 <= approval_ttl <= MAX_APPROVAL_TTL:
            raise ValueError(
                "Scheduled workflow approval lifetime must be between one second and seven days"
            )
        now = int(time.time()) if now is None else now
        first = rule.anchor_utc if rule.anchor_utc is not None else now
        schedule = uuid.uuid4().hex
        definition = {
            "version": _schedule_protocol(rule.protocol_version, webhook),
            "revision": 1,
            "state": "active",
            "owner_uid": local_owner_uid(),
            "plan_seq": 1,
            "plan_sha256": plan["sha256"],
            "ritual": plan["ritual"],
            "rule": rule.record(),
            "approval_ttl_seconds": approval_ttl,
            "next_due_utc": rule.first(first),
            "last_due_utc": None,
            "last_run": None,
            "coalesced": 0,
            "overlap_skipped": 0,
            **({"webhook": webhook} if webhook is not None else {}),
        }
        with self.journal.transaction(write=True) as db:
            self._write(db, schedule, 0, "opened", definition, plan=plan)
        return self._present(schedule, 1, definition)

    @staticmethod
    def _present(schedule, tail, definition):
        due = definition["next_due_utc"]
        try:
            preview = ScheduleRule(**definition["rule"]).preview(due) if due is not None else []
        except ZoneInfoNotFoundError:
            preview = []
        return {"id": schedule, "through_seq": tail, **definition, "next_occurrences": preview}

    def show(self, schedule: str) -> dict:
        try:
            with self.journal.transaction() as db:
                definition, tail = self._read(db, schedule)
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise ValueError("Unknown workflow schedule in this workspace") from exc
        return self._present(schedule, tail, definition)

    def list(self, limit: int) -> list[dict]:
        try:
            with self.journal.transaction() as db:
                rows = db.execute(
                    _SCHEDULES + " ORDER BY s.created DESC, s.id LIMIT ?",
                    (self.workspace, CATEGORY, limit),
                ).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            return []
        return [
            self._present(row["id"], row["tail"], self._definition(row["body"])) for row in rows
        ]

    def history(self, schedule: str, after: int, limit: int) -> list[dict]:
        return self.journal.events(self.workspace, CATEGORY, schedule, after=after, limit=limit)

    def notifications(self, schedule: str, limit: int) -> list[dict]:
        self.show(schedule)
        return notification_history(self.journal, self.workspace, schedule, limit)

    def set_webhook(self, schedule: str, revision: int, webhook: dict | None) -> dict:
        with self.journal.transaction(write=True) as db:
            definition, tail = self._read(db, schedule)
            self._require_change(definition, revision)
            if webhook == definition.get("webhook"):
                return self._present(schedule, tail, definition)
            revoke_notifications(db, self.workspace, schedule)
            if webhook is None:
                definition.pop("webhook")
            else:
                definition["webhook"] = webhook
                definition["version"] = _schedule_protocol(definition["version"], webhook)
            definition["revision"] += 1
            self._write(db, schedule, tail, "notification_changed", definition)
        return self._present(schedule, tail + 1, definition)

    @staticmethod
    def _require_change(definition, revision):
        if definition["owner_uid"] != local_owner_uid():
            raise ValueError("This workflow schedule belongs to a different local operator")
        if definition["revision"] != revision:
            raise JournalConflict("Workflow schedule revision changed. Inspect it before editing.")
        if definition["state"] == "deleted":
            raise ValueError("This workflow schedule was deleted")

    def change(self, schedule, revision, action, *, rule=None, plan=None, now=None, command_id=None) -> dict:
        now = int(time.time()) if now is None else now
        mutation = ScheduleMutation(command_id, revision, action, rule.record() if rule else None,
                                    plan["sha256"] if plan else None) if command_id else None
        with self.journal.transaction(write=True) as db:
            definition, tail = self._read(db, schedule)
            if mutation:
                if definition["owner_uid"] != local_owner_uid():
                    raise ValueError("This workflow schedule belongs to a different local operator")
                if saved := mutation.replay(db, schedule):
                    return self._present(schedule, saved[0], self._definition(saved[1]))
            self._require_change(definition, revision)
            state = definition["state"]
            if action == "edit" and rule is not None:
                definition.update(rule=rule.record(), version=max(definition["version"], rule.protocol_version))
                if plan is not None:
                    definition.update(
                        plan_seq=tail + 1, plan_sha256=plan["sha256"], ritual=plan["ritual"]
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
                if definition.pop("webhook", None) is not None:
                    revoke_notifications(db, self.workspace, schedule)
            else:
                raise ValueError("This transition is unavailable for the workflow schedule")
            last = self._last_run(db, definition["last_run"])
            if last is not None and (
                last["kind"] == "workflow.opened"
                or (last["kind"] == WORKER_BLOCKED and not last["claimed"])
            ):
                self.journal.append_in_transaction(
                    db,
                    stream=last["id"],
                    workspace=self.workspace,
                    parent=last["parent"],
                    category=WORKFLOW,
                    expected_tail=last["tail"],
                    command="cancel",
                    kind="workflow.cancelled",
                    body={"reason": f"schedule_{action}"},
                )
            definition["revision"] += 1
            definition["next_due_utc"] = None
            if definition["state"] == "active":
                previous = definition["last_due_utc"]
                floor = max(now, previous + 1) if previous is not None else now
                definition["next_due_utc"] = ScheduleRule(**definition["rule"]).first(floor)
            self._write(db, schedule, tail, action, definition, plan=plan, mutation=mutation)
        return self._present(schedule, tail + 1, definition)

    def _last_run(self, db, run):
        if run is None:
            return None
        return db.execute(
            """SELECT s.id, s.parent, s.tail, last.kind, last.body,
                      EXISTS(SELECT 1 FROM events WHERE stream=s.id AND command='claim') AS claimed
               FROM streams s JOIN events last ON last.stream=s.id AND last.seq=s.tail
               WHERE s.workspace=? AND s.category=? AND s.id=?""",
            (self.workspace, WORKFLOW, run),
        ).fetchone()

    def deliver(self, now: int, *, may_start: Callable[[], bool] | None = None) -> None:
        """Atomically materialize each due workflow alongside its schedule receipt."""
        try:
            with self.journal.transaction() as db:
                rows = db.execute(
                    _SCHEDULES + " AND json_extract(last.body,'$.next_due_utc')<=? "
                    "ORDER BY json_extract(last.body,'$.next_due_utc'), s.id LIMIT ?",
                    (self.workspace, CATEGORY, now, BATCH_SIZE),
                ).fetchall()
        except (FileNotFoundError, UninitializedJournal):
            return
        for row in rows:
            if may_start is not None and not may_start():
                return
            with self.journal.transaction(write=True) as db:
                definition, tail = self._read(db, row["id"])
                due = definition["next_due_utc"]
                if definition["state"] == "active" and due is not None and due <= now:
                    action = self._advance(db, row["id"], definition, now)
                    self._write(db, row["id"], tail, action, definition)

    def _advance(self, db, schedule, definition, now):
        if definition["owner_uid"] != local_owner_uid():
            definition.update(state="suspended", suspension="operator_changed", next_due_utc=None)
            return "suspended"
        try:
            rule = ScheduleRule(**definition["rule"])
            due, missed = rule.coalesce(definition["next_due_utc"], now)
            following = rule.first(due + 1)
        except ZoneInfoNotFoundError:
            definition.update(
                state="suspended", suspension="timezone_unavailable", next_due_utc=None
            )
            return "suspended"
        except RecurrenceCatchupLimit:
            definition.update(state="suspended", suspension="recurrence_catchup_limit", next_due_utc=None)
            return "suspended"
        definition.update(
            next_due_utc=following, last_due_utc=due, coalesced=definition["coalesced"] + missed
        )
        previous = self._last_run(db, definition["last_run"])
        settled = (
            previous is None
            or previous["kind"] == "workflow.cancelled"
            or (
                previous["kind"] == YIELDED
                and json.loads(previous["body"])["state"] not in ACTIVE_STATES
            )
        )
        if not settled:
            definition["overlap_skipped"] += 1
            return "overlap"
        event = db.execute(
            "SELECT body FROM events WHERE stream=? AND seq=?", (schedule, definition["plan_seq"])
        ).fetchone()
        plan = json.loads(event["body"])["plan"]
        run = uuid.uuid5(uuid.UUID(schedule), str(due)).hex
        self.workflows.open_in_transaction(
            db,
            run,
            plan,
            schedule={
                "id": schedule,
                "revision": definition["revision"],
                "due_utc": due,
                "owner_uid": definition["owner_uid"],
                "approval_ttl_seconds": definition["approval_ttl_seconds"],
            },
        )
        definition["last_run"] = run
        if webhook := definition.get("webhook"):
            enqueue_notification(db, self.workspace, schedule, run, due, definition["owner_uid"], webhook)
        return "delivered"

    def _available_for_waiting_budgets(self, db, owner, now):
        waiting = db.execute(
            """SELECT DISTINCT waiting.key FROM streams s
               JOIN events first ON first.stream=s.id AND first.seq=1
               JOIN events last ON last.stream=s.id AND last.seq=s.tail AND last.kind=?
               JOIN json_each(last.body,'$.waiting_budget_funds') waiting
               WHERE s.workspace=? AND s.category=?
                 AND json_extract(first.body,'$.schedule.owner_uid') IS ?
                 AND json_extract(first.body,'$.schedule.due_utc')<=?""",
            (YIELDED, self.workspace, WORKFLOW, owner, now),
        ).fetchall()
        ledger = BudgetLedger(self.journal, self.workspace)
        amounts = {}
        for row in waiting:
            try:
                amounts[row["key"]] = ledger.status_in(db, row["key"])["available"]
            except ValueError:
                # A missing or out-of-scope budget cannot wake this occurrence.
                continue
        return json.dumps(amounts)

    def due(self, now: int) -> list[tuple[str, int]]:
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                owner = local_owner_uid()
                available = self._available_for_waiting_budgets(db, owner, now)
                return [
                    (row["id"], row["tail"])
                    for row in db.execute(
                        """SELECT s.id, s.tail FROM streams s
                       JOIN events first ON first.stream=s.id AND first.seq=1
                       JOIN events last ON last.stream=s.id AND last.seq=s.tail
                       WHERE s.workspace=? AND s.category=?
                         AND json_extract(first.body,'$.schedule.id') IS NOT NULL
                         AND json_extract(first.body,'$.schedule.owner_uid') IS ?
                         AND json_extract(first.body,'$.schedule.due_utc')<=?
                         AND last.kind NOT IN ('workflow.cancelled', ?)
                         AND (
                           last.kind!=? OR json_extract(last.body,'$.approval_expiry')<=?
                           OR EXISTS (
                             SELECT 1 FROM json_each(last.body,'$.waiting_search_grants') waiting
                             WHERE NOT EXISTS (
                               SELECT 1 FROM streams grants WHERE grants.id=waiting.value
                                 AND grants.workspace=s.workspace AND grants.category=? AND grants.tail=1
                             )
                           )
                           OR EXISTS (
                             SELECT 1 FROM json_each(last.body,'$.waiting_budget_extensions') waiting
                             JOIN streams changes ON changes.workspace=s.workspace AND changes.category=?
                               AND changes.parent=waiting.key
                             JOIN events extended ON extended.stream=changes.id AND extended.kind='budget.extended'
                             WHERE json_extract(extended.body,'$.limit')>waiting.value
                           )
                           OR EXISTS (
                             SELECT 1 FROM json_each(last.body,'$.waiting_budget_funds') waiting
                             JOIN json_each(?) available ON available.key=waiting.key AND available.value>=waiting.value
                           )
                         )
                       ORDER BY json_extract(first.body,'$.schedule.due_utc'), s.id LIMIT ?""",
                        (
                            self.workspace,
                            WORKFLOW,
                            owner,
                            now,
                            WORKER_BLOCKED,
                            YIELDED,
                            now,
                            SEARCH_CATEGORY,
                            BUDGET_CHANGES,
                            available,
                            BATCH_SIZE,
                        ),
                    )
                ]
        except (FileNotFoundError, UninitializedJournal):
            return []

    async def run_due(self, run: RunOccurrence, *, may_start=None) -> AsyncIterator[dict]:
        now = int(time.time())
        await asyncio.to_thread(self.deliver, now, may_start=may_start)
        for run_id, cursor in await asyncio.to_thread(self.due, now):
            if may_start is not None and not may_start():
                return
            try:
                try:
                    result = await run(run_id, cursor)
                except CoordinatorBusy:
                    raise
                except (OSError, ValueError):
                    result = await self.workflows.defer_worker(run_id, cursor)
                yield result
                if result["state"] == "awaiting_approval" and (may_start is None or may_start()):
                    await deliver_notifications(self.journal, self.workspace, may_start=may_start)
            except CoordinatorBusy:
                continue
        if may_start is None or may_start():
            await deliver_notifications(self.journal, self.workspace, may_start=may_start)
