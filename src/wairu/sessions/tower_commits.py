"""Publish the exact settled Tower worker files to its assignment branch."""

import re
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.swarm_worktrees import worker_settlement
from wairu.sessions.tower_missions import batch_status
from wairu.sessions.worktree_commits import WorkerCommit, check_commit_source

COMMIT_CATEGORY = "tower-commit"
COMMIT_ADMITTED = "tower.commit_admitted"
COMMIT_SETTLED = "tower.commit_settled"
_ID = re.compile(r"[0-9a-f]{32}")


def commit_stream_id(tower_id, batch, member):
    return uuid5(NAMESPACE_URL, f"wairu:tower-commit:{tower_id}:{batch}:{member}").hex


def _publication(tower, batch, member, *, automatic=False):
    plan, roster = batch_status(tower, batch)
    if not 1 <= member <= len(roster["members"]):
        raise ValueError("Choose a member ordinal from /tower batch BATCH")
    binding = plan["worktrees"][member - 1]
    if binding is None:
        raise ValueError("A read-only survey has no assignment to commit")
    row = roster["members"][member - 1]
    if row["state"] != "completed" or row.get("continued_as"):
        raise ValueError("Choose a settled Tower writer that still owns its assignment")
    mission = plan["missions"][member - 1]
    if automatic and (not mission.get("auto_commit") or "stop_requested_at" in row):
        raise ValueError("The current Tower writer has no automatic commit grant")
    checkpoint = worker_settlement(binding, row["result"])
    source = {"batch": batch, "member": member, "generation": row.get("generation", 1),
              "workspace": plan["workspace"], "checkpoint": checkpoint}
    with tower.journal.transaction() as db:
        db.execute("BEGIN")
        check_commit_source(db, binding["assignment"], source)
    return mission["id"], binding, source


def commit_member(tower, batch, member, *, stop=None, automatic=False):
    """Create or reopen one commit bound to the selected writer's successful result."""
    if not _ID.fullmatch(batch) or type(member) is not int or member < 1:
        raise ValueError("Use /tower commit BATCH MEMBER")
    commit = WorkerCommit(tower.worktrees, commit_stream_id(tower.coordinator.id, batch, member), "tower")
    wait = 3 if automatic else 0
    with tower.coordinator.claim(wait_seconds=wait), tower.worktrees.coordinator.claim(wait_seconds=wait):
        if stop is not None and stop.is_set():
            raise ValueError("Tower commit cancelled before publication")
        operation, published = commit.saved(batch, member, reconcile=True)
        if published:
            return operation
        mission, binding, source = _publication(tower, batch, member, automatic=automatic)
        if operation is None:
            operation = commit.prepare(binding, source, f"Tower: {mission}", stop=stop)
        commit.publish(binding, source, operation, stop=stop)
        return operation
