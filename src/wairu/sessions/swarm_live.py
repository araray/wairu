"""Resolve live text and progress from one recorded swarm worker."""

from wairu.sessions.journal import JournalWriter
from wairu.sessions.live_response import LIVE_BOUNDARY, live_response_supported, read_live_snapshot
from wairu.sessions.swarm_inbox import _stopped
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_streams import RecordedWorker

SWARM_LIVE = "swarm.member.live"
TERMINAL_LIVE_STATES = {"ended", "buffered", "generation_changed", "interrupted"}

_LATEST_ITERATION = """
    SELECT s.id,s.tail,json_extract(o.body,'$.worker.iteration') AS iteration,
           json_extract(o.body,'$.llmcore_session_id') AS session
    FROM streams s JOIN events o ON o.stream=s.id AND o.seq=1
    WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn' AND o.kind='turn.opened'
      AND json_extract(o.body,'$.worker.batch')=? AND json_extract(o.body,'$.worker.member')=?
      AND json_extract(o.body,'$.worker.origin')=? AND json_type(o.body,'$.worker.iteration')='integer'
    ORDER BY iteration DESC LIMIT 1
"""

_ATTEMPT_GENERATION = """
    SELECT json_extract(body,'$.worker_generation') FROM events
    WHERE stream=? AND seq<=? AND kind='attempt.started' ORDER BY seq DESC LIMIT 1
"""

_TOOL_PROGRESS = """
    SELECT count(CASE WHEN kind='effect.started' THEN 1 END) AS started,
           count(CASE WHEN kind='tool.result' AND json_extract(body,'$.pending') IS NULL THEN 1 END) AS settled
    FROM events WHERE stream=? AND seq>? AND kind IN ('effect.started','tool.result')
      AND json_extract(body,'$.step')=?
"""


def roster_worker(journal, workspace, roster, member):
    """Construct the deterministic worker identity from the admitted roster."""
    continued = any("source_id" in row for row in roster["members"])
    return RecordedWorker(journal, workspace, roster["session_id"], roster["batch_id"], member["ordinal"],
                          member.get("generation", 1), member["stream_origin"], roster.get("budget_id"), None,
                          forked="source_id" in member if continued else bool(roster.get("fork")))


def latest_worker_turn(db, worker):
    turn = db.execute(_LATEST_ITERATION, (worker.workspace, worker.parent, worker.batch,
                                          worker.member, worker.origin)).fetchone()
    if turn is not None and (
        type(turn["iteration"]) is not int or turn["iteration"] < 0
        or turn["id"] != worker.turn_id(turn["iteration"]) or turn["session"] != worker.session
    ):
        raise ValueError("Worker live stream differs from its recorded identity")
    return turn


def _worker_progress(journal, worker, roster_tail):
    with journal.transaction() as db:
        db.execute("BEGIN")
        swarm = db.execute("SELECT tail FROM streams WHERE id=? AND workspace=? AND parent=? AND category='swarm'",
                           (worker.batch, worker.workspace, worker.parent)).fetchone()
        if swarm is None or swarm["tail"] != roster_tail or _stopped(db, worker.batch, worker.member, worker.generation):
            return None
        turn = latest_worker_turn(db, worker)
        if turn is None:
            return None
        row = db.execute(LIVE_BOUNDARY, (turn["id"],)).fetchone()
        if row is None:
            return None
        progress = {"turn_id": turn["id"], "through_seq": turn["tail"]}
        if row["kind"] == "attempt.started":
            if row["streaming"] == 1 and row["worker_generation"] == worker.generation:
                return {**progress, "phase": "model_request", "attempt_seq": row["seq"]}
        elif row["kind"] in {"attempt.settled", "attempt.reconciled"}:
            owner = db.execute(_ATTEMPT_GENERATION, (turn["id"], row["seq"])).fetchone()
            if owner is not None and owner[0] == worker.generation:
                group = db.execute(
                    "SELECT json_extract(body,'$.step') AS step, json_array_length(body,'$.calls') AS calls "
                    "FROM events WHERE stream=? AND seq=?", (turn["id"], row["seq"]),
                ).fetchone()
                if group["calls"]:
                    tools = db.execute(_TOOL_PROGRESS, (turn["id"], row["seq"], group["step"])).fetchone()
                    return {**progress, "phase": "tools", "step": group["step"], "proposal_seq": row["seq"],
                            "calls": group["calls"], "started": tools["started"], "settled": tools["settled"]}
        return None


def read_swarm_live(journal, workspace, batch, ordinal, *, generation=None):
    if not live_response_supported():
        raise ValueError("Live worker previews require a local Linux response stream")
    roster = read_swarm(journal, workspace, batch)
    if type(ordinal) is not int or not 1 <= ordinal <= len(roster["members"]):
        raise ValueError("Choose a member ordinal from this swarm")
    member = roster["members"][ordinal - 1]
    current = member.get("generation", 1)
    result = {"batch_id": batch, "member": ordinal, "generation": current, "member_state": member["state"]}
    if generation is not None and current != generation:
        return {**result, "state": "generation_changed"}
    if roster["state"] != "open" or current != roster["generation"] or member["state"] not in {"queued", "started"}:
        return {**result, "state": "ended"}
    if not (roster.get("worker_transport") or roster.get("worker_stream")):
        return {**result, "state": "buffered"}
    activity = None
    if member["state"] == "started":
        worker = roster_worker(journal, workspace, roster, member)
        activity = _worker_progress(journal, worker, roster["through_seq"])
        if activity and activity["phase"] == "model_request":
            turn, attempt = activity["turn_id"], activity["attempt_seq"]
            snapshot = read_live_snapshot(journal.path, turn, attempt)
            if snapshot is not None:
                activity = _worker_progress(journal, worker, roster["through_seq"])
                if activity and (activity["turn_id"], activity.get("attempt_seq")) == (turn, attempt):
                    return {**result, "state": "streaming", "turn_id": turn, "attempt_seq": attempt, **snapshot}
    coordinator = JournalWriter(journal, workspace, roster["session_id"], "swarm", batch)
    state = "waiting" if coordinator.claimed() else "interrupted"
    if state == "waiting" and activity:
        result["activity"] = activity
    return {**result, "state": state}
