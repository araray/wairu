"""Shared workspace schedule views and revision-bound operator controls."""

from pathlib import Path

from wairu.sessions import workflow_schedules, worktree_schedules
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.schedule_rules import ACTIONS, KINDS, TIMING_FIELDS, ScheduleRule
from wairu.sessions.workflows import Workflows
from wairu.sessions.worktrees import Worktrees

PAGE_SIZE = 20
_COMMON = ("id", "revision", "through_seq", "state", "rule", "next_due_utc", "last_due_utc",
           "next_occurrences", "coalesced", "overlap_skipped", "suspension")


class UnknownSchedule(ValueError):
    """The schedule or cursor is outside the selected workspace registry."""


def schedule_timing(fields):
    if fields.keys() - set(TIMING_FIELDS):
        raise ValueError("Choose only schedule timing options")
    for field, value in fields.items():
        if field == "every":
            if type(value) is not int or value < 1:
                raise ValueError("Choose a positive interval in seconds")
        elif not isinstance(value, str) or not 1 <= len(value.encode("utf-8")) <= 4096:
            raise ValueError(f"Choose a bounded timing value for {field}")
    return ScheduleRule.parse(*(fields.get(key) for key in TIMING_FIELDS[:5]),
                              cron=fields.get("cron"), rrule=fields.get("rrule"))


def _summary(kind, view):
    summary = {"kind": kind, **{key: view[key] for key in _COMMON if key in view}}
    if kind == "worktree":
        summary["target"] = {key: view["target"][key] for key in ("assignment", "base", "head")}
    else:
        summary["target"] = {key: view[key] for key in ("ritual", "plan_sha256", "approval_ttl_seconds")}
        summary["notifications"] = {"enabled": bool(webhook := view.get("webhook")),
                                    "approvals": bool(webhook and webhook.get("approvals"))}
    return summary


def _last_occurrence(db, kind, scope, view):
    if kind == "worktree":
        identifier = view["last_handoff"]
        category, opening, claim = "worktree-handoff", "handoff.opened", "handoff.started"
        path, revision, due = "$.schedule_id", "$.schedule_revision", "$.due_utc"
    else:
        identifier = view["last_run"]
        category, opening, claim = "workflow", "workflow.opened", "workflow.claimed"
        path, revision, due = "$.schedule.id", "$.schedule.revision", "$.schedule.due_utc"
    if identifier is None:
        return None
    row = db.execute(
        """SELECT s.id, s.tail AS through_seq, last.kind AS receipt,
                  json_extract(first.body, ?) AS revision, json_extract(first.body, ?) AS due_utc,
                  json_extract(last.body, '$.state') AS state,
                  EXISTS(SELECT 1 FROM events WHERE stream=s.id AND kind=?) AS claimed
           FROM streams s
           JOIN events first ON first.stream=s.id AND first.seq=1
           JOIN events last ON last.stream=s.id AND last.seq=s.tail
           WHERE s.workspace=? AND s.category=? AND s.id=? AND first.kind=? AND json_extract(first.body, ?)=?""",
        (revision, due, claim, scope, category, identifier, opening, path, view["id"]),
    ).fetchone()
    return {**dict(row), "claimed": bool(row["claimed"])} if row else None


_CATALOG = """SELECT s.id, s.workspace, s.category, s.tail, s.created, json_remove(last.body, '$.plan') AS body
              FROM streams s JOIN events last ON last.stream=s.id AND last.seq=s.tail WHERE ({scope})"""
_REGISTRIES = {"worktree": worktree_schedules, "workflow": workflow_schedules}


class ScheduleAccess:
    def __init__(self, journal, workspace):
        self.journal, self.workspace = journal, workspace

    def _registry(self, kind):
        if kind == "workflow":
            return workflow_schedules.WorkflowSchedules(Workflows(self.journal, Path(self.workspace)))
        if kind == "worktree":
            return worktree_schedules.WorktreeSchedules(Worktrees(self.journal, Path(self.workspace)))
        raise ValueError("Choose worktree or workflow schedules")

    def _scopes(self, kind):
        scopes = {}
        for name in (kind,) if kind else KINDS:
            try:
                registry = self._registry(name)
            except ValueError:
                if kind is not None:
                    raise
            else:
                scopes[registry.workspace, _REGISTRIES[name].CATEGORY] = name, registry
        return scopes

    @staticmethod
    def _project(db, kind, registry, row):
        view = registry._present(row["id"], row["tail"], registry._definition(row["body"]))
        return {**_summary(kind, view), "last_occurrence": _last_occurrence(db, kind, registry.workspace, view)}

    def list(self, kind=None, *, before=None):
        scopes = self._scopes(kind)
        clause = " OR ".join("(s.workspace=? AND s.category=?)" for _ in scopes)
        bindings = [part for pair in scopes for part in pair]
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                query = _CATALOG.format(scope=clause)
                if before is not None:
                    cursor = db.execute(query + " AND s.id=?", (*bindings, before)).fetchone()
                    if cursor is None:
                        raise UnknownSchedule("Unknown schedule cursor in this registry")
                    query += " AND (s.created,s.id) < (?,?)"
                    bindings.extend((cursor["created"], cursor["id"]))
                rows = db.execute(query + " ORDER BY s.created DESC,s.id DESC LIMIT ?", (*bindings, PAGE_SIZE + 1)).fetchall()
                views = [self._project(db, *scopes[row["workspace"], row["category"]], row) for row in rows[:PAGE_SIZE]]
        except (FileNotFoundError, UninitializedJournal) as exc:
            if before is not None:
                raise UnknownSchedule("Unknown schedule cursor in this registry") from exc
            views, rows = [], []
        return {"schedules": views, "next_before": views[-1]["id"] if len(rows) > PAGE_SIZE else None}

    def _read(self, db, registry, kind, schedule):
        category = _REGISTRIES[kind].CATEGORY
        row = db.execute(_CATALOG.format(scope="s.workspace=? AND s.category=?") + " AND s.id=?",
                         (registry.workspace, category, schedule)).fetchone()
        if row is None:
            raise UnknownSchedule("Unknown schedule in this workspace registry")
        return row

    def show(self, kind, schedule):
        registry = self._registry(kind)
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                return self._project(db, kind, registry, self._read(db, registry, kind, schedule))
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise UnknownSchedule("Unknown schedule in this workspace registry") from exc

    def history(self, kind, schedule, *, after=0, through=None):
        registry = self._registry(kind)
        try:
            with self.journal.transaction() as db:
                db.execute("BEGIN")
                tail = self._read(db, registry, kind, schedule)["tail"]
                through = tail if through is None else through
                if not 0 <= after <= through <= tail:
                    raise ValueError("Schedule history cursor is outside the inspected range")
                rows = db.execute(
                    """SELECT seq, at, kind, json_remove(body, '$.plan') AS body,
                              json_extract(body, '$.control.command_id') AS command_id
                       FROM events WHERE stream=? AND seq>? AND seq<=? ORDER BY seq LIMIT ?""",
                    (schedule, after, through, PAGE_SIZE + 1),
                ).fetchall()
                events = [{"seq": row["seq"], "time": row["at"], "event": row["kind"],
                           "command_id": row["command_id"],
                           **_summary(kind, registry._present(schedule, row["seq"], registry._definition(row["body"])))}
                          for row in rows[:PAGE_SIZE]]
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise UnknownSchedule("Unknown schedule in this workspace registry") from exc
        return {"id": schedule, "kind": kind, "events": events, "through_seq": through,
                "next_after": events[-1]["seq"] if len(rows) > PAGE_SIZE else None}

    def notifications(self, schedule):
        self.show("workflow", schedule)
        registry = self._registry("workflow")
        return {"id": schedule, "kind": "workflow", "notifications": registry.notifications(schedule, PAGE_SIZE)}

    def change(self, kind, schedule, revision, action, *, command_id, timing=None):
        if action not in ACTIONS or (action == "edit") != (timing is not None):
            raise ValueError("Choose pause, resume, delete or a timing edit")
        rule = schedule_timing(timing) if timing is not None else None
        registry = self._registry(kind)
        with self.journal.transaction() as db:
            self._read(db, registry, kind, schedule)
        view = registry.change(schedule, revision, action, rule=rule, command_id=command_id)
        return {"schedule": _summary(kind, view), "command_id": command_id, "action": action}
