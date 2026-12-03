"""Join historical goal boundaries to the checks and worker receipts they observed."""

from collections import Counter

from wairu.sessions.goal_check_receipts import goal_check_activity_in
from wairu.sessions.journal import journal_elapsed_us, summarize_intervals
from wairu.sessions.tool_inventory_receipts import _event_body


def goal_execution_activity_in(db, journal, workspace, session, stream, goal, event):
    round_ = goal["execution"]["round"]
    opening = db.execute("""
        SELECT seq, kind, at, digest, body FROM events WHERE stream=? AND seq=?
        """, (stream, round_["at"])).fetchone()
    expected = {
        "goal.baseline.settled": {"goal.baseline.opened"},
        "goal.round.settled": {"goal.round.opened"},
        "goal.execution.ended": {"goal.baseline.opened", "goal.round.opened"},
    }
    if opening is None or opening["seq"] >= event["seq"] or opening["kind"] not in expected[event["kind"]]:
        raise ValueError("The goal execution has no matching admission")
    admitted = _event_body(opening, label="goal execution admission")
    if admitted["id"] != goal["id"] or any(
        admitted["execution"]["round"][key] != round_[key] for key in ("ordinal", "batch", "at")
    ):
        raise ValueError("The goal execution differs from its admission")
    baseline = opening["kind"] == "goal.baseline.opened"
    phase = "baseline" if baseline else "candidate"
    result = {"phase": "baseline" if baseline else "round", "admission": opening["seq"],
              "opened_at": opening["at"], "closed_at": event["at"],
              "elapsed_us": journal_elapsed_us(opening["at"], event["at"])}
    checks = goal_check_activity_in(db, journal, workspace, session, goal, scope=phase, before_event=event["position"])
    if checks:
        result["check_activity"] = checks
    if not baseline:
        worker = _worker_activity_in(db, journal, workspace, session, goal, event["position"])
        if worker is not None:
            result["worker"] = worker
    return result


def _worker_activity_in(db, journal, workspace, session, goal, before_event):
    from wairu.sessions.goal_rounds import effect_for, require_goal_effect
    from wairu.sessions.swarm_timeline import swarm_batch_events, swarm_reader, swarm_worker_turns

    effect = effect_for(goal)
    batch = effect["batch"]
    through = db.execute("""
        SELECT MAX(e.seq) FROM streams s JOIN events e ON e.stream=s.id
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm' AND e.rowid<?
        """, (batch, workspace, session, before_event)).fetchone()[0]
    if through is None:
        if "generation" in goal["execution"]["round"]:
            raise ValueError("The settled goal worker batch is missing")
        return None
    receipt = swarm_reader(journal, db, workspace, batch)
    rows, manifest, roster, starts = swarm_batch_events(db, receipt, None, through=through)
    if manifest.get("parent_effect") != effect:
        raise ValueError("The worker batch differs from the admitted goal round")
    require_goal_effect(db, receipt, effect, opened=manifest)
    sealed = next((entry for entry in roster if entry.get("parent_result_sealed")), None)
    result = {"batch_id": batch, "through_seq": through, "dispatches": len(starts), "opened_at": rows[0]["at"]}
    round_ = goal["execution"]["round"]
    if sealed:
        close = next(row for row in rows if row["seq"] == sealed["sequence"])
        seal = close["body"]["coding_result"]
        if "generation" in round_ and (sealed["generation"] != round_["generation"]
                or [member["agent_id"] for member in seal["members"]] != [round_["worker"]]):
            raise ValueError("The worker seal differs from the settled goal round")
        result.update(seal_sequence=sealed["sequence"], finished_at=close["at"],
                      elapsed_us=journal_elapsed_us(rows[0]["at"], close["at"]))
    elif "generation" in round_:
        raise ValueError("The settled goal round has no worker seal")
    turns = swarm_worker_turns(journal, db, receipt, manifest, starts, None, {}, before_event=before_event)
    observations = _worker_observations_in(db, journal, workspace, turns, before_event)
    return {**result, "turns": len(turns), **observations}


def _worker_observations_in(db, journal, workspace, turns, before_event):
    from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
    from wairu.sessions.trace_timeline import project_coding_timeline

    counts = Counter()
    proposed, failed = 0, 0
    intervals, compaction_deltas = [], []
    for _, _, _, stream, _, _ in turns:
        through = db.execute("SELECT MAX(seq) FROM events WHERE stream=? AND rowid<?", (stream, before_event)).fetchone()[0]
        entries, _, _ = project_coding_timeline(journal.replay_in(db, workspace, "swarm-turn", stream, through=through))
        for entry in entries.values():
            kind = entry["kind"]
            counts[kind] += 1
            proposed += entry.get("proposed_tools", 0)
            if kind == "tool.result":
                failed += entry.get("outcome") == "failed"
                if entry.get("outcome") in {"succeeded", "failed", "detached"}:
                    intervals.append(entry.get("receipt_elapsed_us"))
            if kind == WORKER_COMPACTION_EVENT and "before_tokens" in entry and "after_tokens" in entry:
                compaction_deltas.append(entry["after_tokens"] - entry["before_tokens"])
    return {
        "model_attempts": counts["attempt.started"],
        "model_replies": counts["attempt.settled"] + counts["attempt.reconciled"],
        "tool_proposals": proposed, "tool_results": counts["tool.result"], "tool_failures": failed,
        "tool_timing": summarize_intervals(intervals),
        "context_pressure": counts["context.pressure"], "context_compactions": counts[WORKER_COMPACTION_EVENT],
        "context_rejections": counts["attempt.context_rejected"],
        "context_retries": counts["context.retry.prepared"], "context_retry_stops": counts["context.retry.stopped"],
        **({"compaction_token_delta": {"estimated_tokens": sum(compaction_deltas), "measured": len(compaction_deltas)}}
           if compaction_deltas else {}),
    }
