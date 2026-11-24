"""Apply an opted-in Tower commit only after its worker result is durable."""

import asyncio
import json
import logging
import sqlite3
from threading import Event
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import CoordinatorBusy
from wairu.sessions.tower_commits import (
    COMMIT_CATEGORY,
    COMMIT_SETTLED,
    commit_member,
    commit_stream_id,
)

_CATEGORY = "tower-auto-commit"
_BLOCKED = "tower.auto_commit_blocked"


def describe_commit(state):
    if state["state"] == "committed":
        return f"Automatic commit published {state['head']}"
    if state["state"] == "blocked":
        return f"Automatic commit blocked · {state['reason']}"
    return "Automatic commit pending"


def _block_id(tower, batch, member):
    return uuid5(NAMESPACE_URL, f"wairu:tower-auto-commit:{tower.coordinator.id}:{batch}:{member}").hex


def attach_commit_states(tower, plan, roster):
    eligible = [worker for mission, worker in zip(plan["missions"], roster["members"], strict=True)
                if mission.get("auto_commit") and worker["state"] == "completed"
                and not worker.get("continued_as") and "stop_requested_at" not in worker]
    if not eligible:
        return
    batch = roster["batch_id"]
    with tower.journal.transaction() as db:
        db.execute("BEGIN")
        for worker in eligible:
            ordinal = worker["ordinal"]
            stream = commit_stream_id(tower.coordinator.id, batch, ordinal)
            settled = db.execute("""SELECT json_extract(e.body,'$.head') AS head FROM streams s
                JOIN events e ON e.stream=s.id AND e.seq=s.tail
                WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=? AND e.kind=?""",
                (stream, tower.workspace, COMMIT_CATEGORY, worker["worktree"]["assignment"], COMMIT_SETTLED)).fetchone()
            if settled:
                worker["auto_commit"] = {"state": "committed", "head": settled["head"]}
                continue
            blocked = db.execute("""SELECT json_extract(e.body,'$.reason') AS reason FROM streams s
                JOIN events e ON e.stream=s.id AND e.seq=s.tail
                WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=? AND e.kind=?""",
                (_block_id(tower, batch, ordinal), tower.workspace, _CATEGORY, batch, _BLOCKED)).fetchone()
            worker["auto_commit"] = {"state": "blocked", "reason": blocked["reason"]} if blocked else {"state": "pending"}


def _record_block(tower, batch, member, reason):
    stream = _block_id(tower, batch, member)
    body = {"reason": reason[:800]}
    with tower.journal.transaction(write=True) as db:
        row = db.execute("""SELECT s.tail,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
            WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=? AND e.kind=?""",
            (stream, tower.workspace, _CATEGORY, batch, _BLOCKED)).fetchone()
        if row and json.loads(row["body"]) == body:
            return
        tail = row["tail"] if row else 0
        tower.journal.append_in_transaction(db, stream=stream, workspace=tower.workspace, category=_CATEGORY,
                                           parent=batch, expected_tail=tail, command=f"blocked:{tail + 1}",
                                           kind=_BLOCKED, body=body)


def _publish(tower, batch, member, stop):
    try:
        commit_member(tower, batch, member, stop=stop, automatic=True)
    except CoordinatorBusy:
        # Another committer may be publishing this result. Recovery can try again.
        return
    except (OSError, ValueError, sqlite3.Error) as exc:
        if not stop.is_set():
            try:
                _record_block(tower, batch, member, str(exc))
            except (OSError, ValueError, sqlite3.Error):
                logging.getLogger(__name__).warning("Could not record the blocked Tower commit for %s/%s", batch, member)


async def publish_automatically(tower, batch, member):
    stop = Event()
    task = asyncio.create_task(asyncio.to_thread(_publish, tower, batch, member, stop))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.gather(task, return_exceptions=True)
        raise
