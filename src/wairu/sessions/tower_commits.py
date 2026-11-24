"""Publish the exact settled Tower worker files to its assignment branch."""

import os
import re
from contextlib import suppress
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.swarm_worktrees import worker_settlement
from wairu.sessions.tower_commit_tree import build_tree, check_index_flags, index_matches
from wairu.sessions.tower_landing import _prepared_refs
from wairu.sessions.tower_missions import batch_status
from wairu.sessions.tower_reviews import _check_source
from wairu.sessions.worktrees import (
    _check_checkout_pointer,
    _checkout_content,
    _exact_oid,
    _git,
)

COMMIT_CATEGORY = "tower-commit"
COMMIT_ADMITTED = "tower.commit_admitted"
COMMIT_SETTLED = "tower.commit_settled"
_ID = re.compile(r"[0-9a-f]{32}")


def commit_stream_id(tower_id, batch, member):
    return uuid5(NAMESPACE_URL, f"wairu:tower-commit:{tower_id}:{batch}:{member}").hex


def _events(tower, stream):
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        db.execute("BEGIN")
        if db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category=?",
                      (stream, tower.workspace, COMMIT_CATEGORY)).fetchone():
            return list(tower.journal.replay_in(db, tower.workspace, COMMIT_CATEGORY, stream))
    return []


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
        _check_source(db, binding["assignment"], source)
    return mission["id"], binding, source


def _require_parent(tower, binding, parent):
    checkout = Path(binding["path"])
    if tower.worktrees._live_tree(binding, status=False)[:2] != ("ready", parent):
        raise ValueError("The assignment branch differs from the settled worker's parent commit")
    _check_checkout_pointer(checkout)


def _prepare(tower, stream, mission, binding, source, stop):
    assignment, checkout = binding["assignment"], Path(binding["path"])
    checkpoint = source["checkpoint"]
    parent = checkpoint["head"]
    _require_parent(tower, binding, parent)
    check_index_flags(checkout)
    if not index_matches(checkout, parent):
        raise ValueError("The assignment index contains staged changes")
    tree, paths = build_tree(checkout, parent, binding["owned_paths"], checkpoint["content_sha256"])
    if stop is not None and stop.is_set():
        raise ValueError("Tower commit cancelled before publication")
    head = _exact_oid(_git(checkout, "-c", "commit.gpgSign=false", "commit-tree", tree, "-p", parent,
                           "-F", "-", input_data=f"Tower: {mission}\n".encode()).stdout)
    operation = {"assignment": assignment, "source": source, "checkout": str(checkout), "branch": binding["branch"],
                 "before": parent, "tree": tree, "head": head, "paths": paths,
                 "ref": f"refs/wairu/worktrees/{assignment}/commits/{stream}"}
    tower.journal.append(stream=stream, workspace=tower.workspace, parent=assignment, category=COMMIT_CATEGORY,
                         expected_tail=0, command="admit", kind=COMMIT_ADMITTED, body=operation,
                         before_insert=lambda db: _check_source(db, assignment, source))
    return operation


def _verify_commit(checkout, operation):
    head, parent = operation["head"], operation["before"]
    values = _git(checkout, "rev-list", "--parents", "-n", "1", head, "--").stdout.decode("ascii").split()
    tree = _exact_oid(_git(checkout, "rev-parse", "--verify", f"{head}^{{tree}}").stdout)
    if values != [head, parent] or tree != operation["tree"]:
        raise ValueError("The candidate Git object differs from the admitted Tower commit")


def _record(tower, db, stream, operation):
    tower.journal.append_in_transaction(
        db, stream=stream, workspace=tower.workspace, parent=operation["assignment"], category=COMMIT_CATEGORY,
        expected_tail=1, command="settle", kind=COMMIT_SETTLED, body=operation,
    )


def _publish(tower, stream, binding, source, operation, stop):
    checkout = Path(binding["path"])
    parent, head, marker = (operation[key] for key in ("before", "head", "ref"))
    _require_parent(tower, binding, parent)
    if _checkout_content(checkout) != source["checkpoint"]["content_sha256"]:
        raise ValueError("The checkout differs from the settled worker's files")
    _verify_commit(checkout, operation)
    pending = f"{marker}-pending"
    retained = tower.worktrees._ref(pending)
    if retained is None:
        _git(checkout, "-c", f"core.hooksPath={os.devnull}", "update-ref", "--no-deref", pending, head, "0" * len(head))
    elif retained != head:
        raise ValueError("The pending Tower commit ref changed")

    with tower.journal.transaction(write=True) as db:
        _check_source(db, binding["assignment"], source)
        with _prepared_refs(checkout, binding["branch"], parent, head, (), marker, delete=((pending, head),),
                            reason="commit settled Tower worker files"):
            if stop is not None and stop.is_set():
                raise ValueError("Tower commit paused. Repeat the command to publish the prepared commit.")
            check_index_flags(checkout)
            if index_matches(checkout, parent):
                _git(checkout, "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
                     "read-tree", "-i", "-m", parent, head, independent=True)
            if not index_matches(checkout, head):
                raise ValueError("The index differs from both the parent and the proposed worker commit")
            if tower.worktrees._live_tree(binding, status=False)[:2] != ("ready", parent):
                raise ValueError("The registered assignment changed before committing the worker files")
        if tower.worktrees._ref(marker) != head:
            raise ValueError("Git did not retain the Tower commit proof")
        _record(tower, db, stream, operation)


def commit_member(tower, batch, member, *, stop=None, automatic=False):
    """Create or reopen one commit bound to the selected writer's successful result."""
    if not _ID.fullmatch(batch) or type(member) is not int or member < 1:
        raise ValueError("Use /tower commit BATCH MEMBER")
    stream = commit_stream_id(tower.coordinator.id, batch, member)
    wait = 3 if automatic else 0
    with tower.coordinator.claim(wait_seconds=wait), tower.worktrees.coordinator.claim(wait_seconds=wait):
        if stop is not None and stop.is_set():
            raise ValueError("Tower commit cancelled before publication")
        events = _events(tower, stream)
        operation = events[0]["body"] if events else None
        if operation:
            address = operation["source"]
            if (address["batch"], address["member"]) != (batch, member):
                raise ValueError("The saved commit belongs to another Tower writer")
            proof = tower.worktrees._ref(operation["ref"])
            if proof is not None:
                if proof != operation["head"]:
                    raise ValueError("The Tower commit proof ref changed")
                if events[-1]["kind"] != COMMIT_SETTLED:
                    with tower.journal.transaction(write=True) as db:
                        _record(tower, db, stream, operation)
                return operation
            if events[-1]["kind"] == COMMIT_SETTLED:
                raise ValueError("The settled Tower commit proof ref is missing")
        mission, binding, source = _publication(tower, batch, member, automatic=automatic)
        if operation is None:
            operation = _prepare(tower, stream, mission, binding, source, stop)
        elif (operation["source"], operation["assignment"], operation["checkout"], operation["branch"]) != (
            source, binding["assignment"], binding["path"], binding["branch"],
        ):
            raise ValueError("The prepared commit differs from the current worker result")
        _publish(tower, stream, binding, source, operation, stop)
        return operation
