"""Admit and recover one pinned review for a completed Tower build."""

import asyncio
import json
import logging
import sqlite3
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import CoordinatorBusy, JournalWriter
from wairu.sessions.tower_missions import batch_status
from wairu.sessions.tower_reviews import _enqueue_review, _proposal, _review_subject, run_handoff
from wairu.sessions.worktree_handoffs import WorktreeHandoffs

_CATEGORY = "tower-auto-review"
_BLOCKED = "tower.auto_review_blocked"
_LINKED = "tower.auto_review_linked"
ACTIVE_REVIEW_STATES = frozenset({"ready", "queued", "verifying", "reviewing"})


def describe_review(review):
    state = "complete" if review["state"] == "reviewed" else review["state"].replace("_", " ")
    if job := review.get("handoff"):
        recommendation = f" · {review['recommendation']}" if "recommendation" in review else ""
        return f"Automatic review {state} · handoff {job}{recommendation}"
    if reason := review.get("reason"):
        return f"Automatic review {state} · {reason}"
    return f"Automatic review {state}"


def _writer(tower, batch, member):
    stream = uuid5(NAMESPACE_URL, f"wairu:tower-auto-review:{tower.coordinator.id}:{batch}:{member}").hex
    return JournalWriter(tower.journal, tower.workspace, batch, _CATEGORY, stream)


def _record(writer, db):
    return db.execute("""SELECT s.tail,e.kind,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=?""",
        (writer.id, writer.workspace, writer.parent, writer.category)).fetchone()


def _append(writer, db, row, kind, body):
    tail = row["tail"] if row else 0
    if row and row["kind"] == kind and json.loads(row["body"]) == body:
        return
    writer.journal.append_in_transaction(db, stream=writer.id, workspace=writer.workspace, parent=writer.parent,
                                         category=writer.category, expected_tail=tail, command=f"{kind}:{tail + 1}",
                                         kind=kind, body=body)


def attach_review_states(tower, plan, roster):
    grants = plan.get("review_grants")
    if not grants:
        return
    queue = WorktreeHandoffs(tower.worktrees)
    for mission, worker in zip(plan["missions"], roster["members"], strict=True):
        if (mission["id"] not in grants or worker["state"] != "completed" or worker.get("continued_as")
                or "stop_requested_at" in worker):
            continue
        ordinal = worker["ordinal"]
        writer = _writer(tower, roster["batch_id"], ordinal)
        with tower.journal.transaction() as db:
            row = _record(writer, db)
        if row and row["kind"] == _LINKED:
            job = queue.show(json.loads(row["body"])["handoff"])
            state = {"state": job["state"], "handoff": job["id"], "head": job["head"]}
            if council := job.get("council"):
                state["recommendation"] = council["recommendation"]
        elif row and row["kind"] == _BLOCKED:
            state = {"state": "blocked", **json.loads(row["body"])}
        elif seal := worker["result"].get("worktree_checkpoint"):
            head = tower.worktrees._ref(plan["worktrees"][ordinal - 1]["branch"])
            state = {"state": "ready" if head and head != seal["head"] else "awaiting_commit"}
        else:
            state = {"state": "blocked", "reason": "The worker has no sealed checkout"}
        worker["auto_review"] = state


def _admit(tower, batch, member, retry_blocked):
    writer = _writer(tower, batch, member)
    queue = WorktreeHandoffs(tower.worktrees)
    with writer.claim():
        plan, roster = batch_status(tower, batch)
        if not 1 <= member <= len(roster["members"]):
            raise ValueError("Unknown automatic Tower review member")
        state = roster["members"][member - 1].get("auto_review", {})
        if job := state.get("handoff"):
            return queue.show(job) if state["state"] in ACTIVE_REVIEW_STATES else None
        if state.get("state") != "ready" and not (retry_blocked and state.get("state") == "blocked"):
            return None
        try:
            assignment, source = _review_subject(plan, roster, member)
            with tower.worktrees.handoff_submission(assignment, source["checkpoint"]) as (pins, details):
                grant = plan["review_grants"][plan["missions"][member - 1]["id"]]
                if any(pins[key] != value for key, value in grant.items()) or pins["base"] != plan["head"]:
                    raise ValueError("The candidate differs from the original Tower review grant")
                proposal = _proposal(tower, source, pins, details, {})
                with tower.journal.transaction(write=True) as db:
                    job = _enqueue_review(tower, db, queue, proposal)
                    _append(writer, db, _record(writer, db), _LINKED, {"handoff": job})
        except CoordinatorBusy:
            raise
        except (OSError, ValueError) as exc:
            with tower.journal.transaction(write=True) as db:
                _append(writer, db, _record(writer, db), _BLOCKED, {"reason": str(exc)[:800]})
        else:
            return queue.show(job)
    return None


async def run_automatic_review(tower, batch, member, config_path, notify=None, *, retry_blocked=False):
    try:
        job = await asyncio.to_thread(_admit, tower, batch, member, retry_blocked)
        if job:
            await run_handoff(tower, job, config_path, notify)
    except CoordinatorBusy:
        return
    except (OSError, ValueError, sqlite3.Error) as exc:
        logging.getLogger(__name__).warning("Automatic Tower review interrupted for %s/%s: %s", batch, member, exc)
