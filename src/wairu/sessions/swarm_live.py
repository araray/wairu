"""Resolve a private live preview from the current recorded swarm attempt."""

from wairu.sessions.journal import JournalWriter
from wairu.sessions.live_response import LIVE_BOUNDARY, live_response_supported, read_live_snapshot
from wairu.sessions.swarm_inbox import _stopped
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_streams import RecordedWorker

SWARM_LIVE = "swarm.member.live"
TERMINAL_LIVE_STATES = {"ended", "buffered", "generation_changed", "interrupted"}

_LATEST_ITERATION = """
    SELECT s.id,json_extract(o.body,'$.worker.iteration') AS iteration,
           json_extract(o.body,'$.llmcore_session_id') AS session
    FROM streams s JOIN events o ON o.stream=s.id AND o.seq=1
    WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn' AND o.kind='turn.opened'
      AND json_extract(o.body,'$.worker.batch')=? AND json_extract(o.body,'$.worker.member')=?
      AND json_extract(o.body,'$.worker.origin')=? AND json_type(o.body,'$.worker.iteration')='integer'
    ORDER BY iteration DESC LIMIT 1
"""


def _live_attempt(journal, worker, roster_tail):
    with journal.transaction() as db:
        db.execute("BEGIN")
        swarm = db.execute("SELECT tail FROM streams WHERE id=? AND workspace=? AND parent=? AND category='swarm'",
                           (worker.batch, worker.workspace, worker.parent)).fetchone()
        if swarm is None or swarm["tail"] != roster_tail or _stopped(db, worker.batch, worker.member, worker.generation):
            return None
        turn = db.execute(_LATEST_ITERATION, (worker.workspace, worker.parent, worker.batch,
                                              worker.member, worker.origin)).fetchone()
        if turn is None:
            return None
        if (turn["iteration"] < 0 or turn["id"] != worker.turn_id(turn["iteration"]) or turn["session"] != worker.session):
            raise ValueError("Worker live stream differs from its recorded identity")
        row = db.execute(LIVE_BOUNDARY, (turn["id"],)).fetchone()
        if (row is not None and row["kind"] == "attempt.started" and row["streaming"] == 1
                and row["worker_generation"] == worker.generation):
            return turn["id"], row["seq"]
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
    if not roster.get("worker_transport"):
        return {**result, "state": "buffered"}
    if member["state"] == "started":
        origin = member["stream_origin"]
        continued = any("source_id" in row for row in roster["members"])
        worker = RecordedWorker(journal, workspace, roster["session_id"], batch, ordinal, current, origin,
                                roster["budget_id"], None,
                                forked="source_id" in member if continued else bool(roster.get("fork")))
        attempt = _live_attempt(journal, worker, roster["through_seq"])
        if attempt is not None:
            snapshot = read_live_snapshot(journal.path, *attempt)
            if snapshot is not None and _live_attempt(journal, worker, roster["through_seq"]) == attempt:
                return {**result, "state": "streaming", "turn_id": attempt[0], "attempt_seq": attempt[1], **snapshot}
    coordinator = JournalWriter(journal, workspace, roster["session_id"], "swarm", batch)
    state = "waiting" if coordinator.claimed() else "interrupted"
    return {**result, "state": state}
