"""Scoped task history and links to the exact native worker result."""

import json

from wairu.sessions.swarm_tasks import _board_in
from wairu.sessions.swarm_timeline import swarm_reader, swarm_timeline_in

HISTORY_PAGE = 12


def _history_event(row):
    task = json.loads(row["body"])
    author = row["command"].partition("/")[0]
    entry = {"sequence": row["seq"], "time": row["at"], "task": task}
    if author == "worker":
        return {**entry, "action": task["last_worker_action"]["action"], "worker": task["last_worker_action"]}
    if author == "assignment":
        return {**entry, "action": row["command"].split("/", 2)[1]}
    if author == "operator":
        action = "dependencies" if row["previous_state"] == task["state"] == "pending" else task["decision"]["action"]
        return {**entry, "action": action}
    return {**entry, "action": "create"}


def task_history(journal, workspace, parent, board, key, *, before=None, through=None):
    with journal.transaction() as db:
        db.execute("BEGIN")
        head = _board_in(db, workspace, parent, board)["at"]
        through = head if through is None else through
        if type(through) is not int or not 1 <= through <= head:
            raise ValueError("Task history snapshot is outside the recorded board")
        if before is not None and (type(before) is not int or not 1 < before <= through):
            raise ValueError("Task history cursor is outside the snapshot")
        rows = list(db.execute("""SELECT * FROM (
            SELECT seq,command,at,body,LAG(json_extract(body,'$.state')) OVER (ORDER BY seq) AS previous_state
            FROM events WHERE stream=? AND kind='task.changed' AND json_extract(body,'$.id')=? AND seq<=?
            ) WHERE (? IS NULL OR seq<?) ORDER BY seq DESC LIMIT ?""",
            (board, key, through, before, before, HISTORY_PAGE + 1)))
        if not rows:
            raise ValueError("No task history at that cursor")
        entries = [_history_event(row) for row in rows[:HISTORY_PAGE]]
        return {"board": board, "id": key, "through": through, "entries": entries,
                "older_before": entries[-1]["sequence"] if len(rows) > HISTORY_PAGE else None}


def task_worker_timeline(journal, workspace, parent, board, key, sequence):
    if type(sequence) is not int or sequence < 1:
        raise ValueError("Choose a recorded task history sequence")
    with journal.transaction() as db:
        db.execute("BEGIN")
        _board_in(db, workspace, parent, board)
        row = db.execute("""SELECT seq,command,at,body FROM events WHERE stream=? AND seq=?
            AND kind='task.changed' AND json_extract(body,'$.id')=?""", (board, sequence, key)).fetchone()
        event = _history_event(row) if row and row["command"].startswith("worker/") else {}
        if not (worker := event.get("worker")):
            raise ValueError("This task event has no native worker receipt")
        swarm = swarm_reader(journal, db, workspace, worker["batch"])
        if swarm.parent != parent:
            raise ValueError("The worker is outside this board's conversation")
        opening = db.execute("SELECT body FROM events WHERE stream=? AND seq=1", (swarm.id,)).fetchone()
        if json.loads(opening["body"]).get("task_board", {}).get("id") != board:
            raise ValueError("The worker's swarm did not enroll this board")
        wire = db.execute("""SELECT e.seq,e.body FROM events e JOIN streams s ON s.id=e.stream
            WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
              AND e.command=? AND e.kind='tool.result'""",
            (worker["turn"], workspace, parent, f"tool.result/{worker['step']}/{worker['call_id']}")).fetchone()
        outcome = json.loads(wire["body"])["result"] if wire else {}
        payload = outcome.get("result") or {}
        if (outcome.get("tool_name") != "team_task_update" or outcome.get("call_id") != worker["call_id"]
            or outcome.get("success") is not True or payload.get("board") != board
            or any(payload.get("task", {}).get(field) != value for field, value in event["task"].items())):
            raise ValueError("The original task tool result could not be verified")
        timeline = swarm_timeline_in(db, swarm, worker["member"], {})
        for index, entry in enumerate(timeline["worker_events"]):
            if (entry["turn_id"], entry["sequence"]) == (worker["turn"], wire["seq"]):
                return {"timeline": timeline, "selected": len(timeline["batch_events"]) + index}
        raise ValueError("The task result is outside the admitted worker timeline")
