"""Read the current worker through its exact verified-goal admission."""

from dataclasses import replace
from time import sleep

from wairu.sessions.journal import JournalWriter
from wairu.sessions.tool_inventory_receipts import _event_body

_WORKER_STATES = {
    "batch.opened": "queued", "batch.resumed": "queued", "member.started": "started",
    "member.result": "result_recorded", "batch.closed": "closed",
}
_STATE_LABELS = {
    "awaiting_batch": "Waiting for worker admission", "queued": "Worker queued", "started": "Worker started",
    "result_recorded": "Worker result recorded", "sealed": "Worker result sealed", "closed": "Worker batch closed",
    "unavailable": "Worker activity unavailable",
}


def goal_worker_activity_in(db, journal, workspace, session, stream, goal):
    round_ = goal.get("execution", {}).get("round", {})
    if round_.get("state") != "pending":
        return None
    batch = round_["batch"]
    coordinator = JournalWriter(journal, workspace, session, "verified-goal", stream)
    active = coordinator.claimed()
    result = {"batch_id": batch, "goal_coordinator_active": active}
    opening = db.execute("""
        SELECT e.kind, e.body, e.digest FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'
        """, (batch, workspace, session)).fetchone()
    if opening is None:
        return {**result, "state": "awaiting_batch"}

    from wairu.sessions.goal_rounds import effect_for, require_goal_effect
    from wairu.sessions.swarm_inbox import _stopped
    from wairu.sessions.swarm_timeline import swarm_batch_events, swarm_reader, swarm_worker_turns
    from wairu.sessions.swarm_watch import worker_activity_in

    effect = effect_for(goal)
    manifest = _event_body(opening, label="goal worker admission")
    if opening["kind"] != "batch.opened" or manifest.get("parent_effect") != effect:
        raise ValueError("The worker batch differs from the admitted goal round")
    receipt = swarm_reader(journal, db, workspace, batch)
    require_goal_effect(db, receipt, effect, opened=manifest)
    _, _, roster, starts = swarm_batch_events(db, receipt, 1)
    boundary = roster[-1]
    generation = boundary["generation"]
    sealed = next((entry for entry in roster if entry.get("parent_result_sealed")), None)
    state = "sealed" if sealed else _WORKER_STATES[boundary["kind"]]
    result.update(state=state, generation=generation, through_seq=boundary["sequence"])
    if sealed:
        return {**result, "seal_sequence": sealed["sequence"]}
    if "outcome" in boundary:
        result["outcome"] = boundary["outcome"]
    if state in {"started", "result_recorded", "closed"} and (start := starts.get((1, generation))) and "origin" in start:
        turns = swarm_worker_turns(journal, db, receipt, manifest, starts, 1, {})
        worker = next((worker for _, origin, _, _, _, worker in reversed(turns) if origin == start["origin"]), None)
        if worker and (activity := worker_activity_in(
            db, replace(worker, generation=generation), only_terminal_diagnostic=state == "result_recorded",
        )):
            live = (state == "started" and active and coordinator.claimed() and receipt.claimed()
                    and not _stopped(db, batch, 1, generation) and activity["phase"] != "prior_generation"
                    and not activity.get("context_retry_stop"))
            result.update(activity=activity, observation="live" if live else "last_observed")
    return result


def format_goal_worker_activity(worker):
    line = _STATE_LABELS[worker["state"]]
    if "generation" in worker:
        line += f" · generation {worker['generation']} · through #{worker['through_seq']}"
    if worker.get("goal_coordinator_active") is False:
        line += " · goal coordinator idle"
    if activity := worker.get("activity"):
        from wairu.sessions.swarm_watch import format_worker_activity

        _, detail = format_worker_activity(activity)
        label = "Last observed · " if worker["observation"] == "last_observed" else ""
        return [line, f"  {label}{detail}"]
    return [line]


def watch_goal(journal, workspace, session, emit):
    from wairu.sessions.goal_rounds import round_outcome
    from wairu.sessions.verified_goals import verified_goal_command

    previous = None
    while True:
        goal = verified_goal_command(journal, workspace, session, "status")
        if previous is not None and goal.get("id") != previous.get("id"):
            return
        if goal != previous:
            emit(goal)
        if goal["state"] != "active" or ((execution := goal.get("execution")) and round_outcome(execution)):
            return
        previous = goal
        sleep(1)
