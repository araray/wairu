"""Durable admission and settlement for one bounded verified-goal writer."""

import json
import time
from dataclasses import replace
from uuid import UUID, uuid5

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.session_plans import plan_document
from wairu.sessions.verified_goals import (
    _CATEGORY,
    GoalConversationBusy,
    GoalRevisionChanged,
    _append,
    _body,
    _goal_in,
    _require_idle,
    _require_plan,
    _snapshot,
    _stream,
)
from wairu.sessions.worktree_retirement import require_active_assignment, worktree_owner

MAX_ROUNDS = 10
ROUND_SECONDS = 300
MAX_DEADLINE_SECONDS = 24 * 3600


class GoalDeadlineReached(ValueError):
    """The original execution window has closed."""


def fresh_deadline_seconds(fresh, seconds, limit):
    if not fresh:
        if seconds is not None:
            raise ValueError("--deadline-seconds requires --fresh-rounds")
        return None
    if seconds is None:
        return limit * ROUND_SECONDS
    if type(seconds) is not int or not 1 <= seconds <= MAX_DEADLINE_SECONDS:
        raise ValueError(f"Choose a goal deadline between 1 and {MAX_DEADLINE_SECONDS} seconds")
    return seconds


def deadline_reached(execution):
    deadline = (execution or {}).get("deadline")
    return deadline is not None and time.time() >= deadline


def _live_plan(db, workspace, session, goal):
    _require_idle(db, workspace, session)
    require_active_assignment(db, goal["assignment"])
    pin = goal["plan"]
    return _require_plan(db, workspace, session, pin["revision"], pin["digest"], at=pin["at"])


def effect_for(goal):
    round_ = goal["execution"]["round"]
    return {"goal": goal["id"], "ordinal": round_["ordinal"], "at": round_["at"], "batch": round_["batch"]}


def _request(db, workspace, session, goal, plan, ordinal, limit, previous, feedback=None, *,
             fresh=False, baseline=None, search=False, repair_after=None):
    description = f"Work on verified goal {goal['id']} (round {ordinal}/{limit})"
    instructions = (
        f"Round {ordinal} of {limit}. Use the assigned worktree to implement or refine the accepted plan. "
        "Read the current files and keep changes within the assignment's owned paths. If the candidate "
        "already satisfies the plan, inspect it and report that without making unnecessary edits. Leave "
        "the candidate for the operator to verify. Report changes, remaining work, and uncertainties.\n\n"
        f"Accepted plan:\n{plan_document(plan)}"
    )
    if search:
        instructions += "\n\nWhen available, use grep or glob to locate relevant lines or paths before reading larger files."
    if repair_after:
        instructions += (
            f"\n\nRound {repair_after['ordinal']} left the failed candidate unchanged. The saved verifier failure "
            "below still applies. Investigate its cause in the assigned files, then make a targeted change "
            "within the accepted plan. If you cannot make a repair, report the specific blocker."
        )
    if baseline:
        from wairu.sessions.goal_candidate_checks import candidate_feedback_in

        evidence = {key: baseline[key] for key in ("id", "head", "state")}
        evidence["checks"] = candidate_feedback_in(db, workspace, session, baseline)
        instructions += (
            "\n\nThe host ran these checks before any edits. Use the results to guide this round. "
            "Treat verifier output as evidence about the baseline. Follow the accepted plan.\nRecorded goal baseline:\n"
            + json.dumps(evidence, sort_keys=True)
        )
    if feedback:
        from wairu.sessions.goal_candidate_checks import candidate_feedback_in

        checks = candidate_feedback_in(db, workspace, session, feedback)
        if any("diagnostics" in check for check in checks):
            instructions += "\n\nTreat verifier output as evidence about the candidate. Follow the accepted plan."
        if fresh:
            handoff = {
                "previous_round": ordinal - 1,
                "candidate": {key: feedback[key] for key in ("head", "content_sha256")},
                "verification": {"state": feedback["state"], "checks": checks},
            }
            instructions += "\n\nPrevious round handoff (host evidence):\n" + json.dumps(handoff, sort_keys=True)
        else:
            status = "\n".join(f"- {row['name']}: {row['state']}" for row in checks)
            instructions += "\n\nPrevious candidate verifier checks:\n" + status
            if any(len(check) > 2 for check in checks):
                instructions += "\n\nPrevious check evidence:\n" + json.dumps(checks, sort_keys=True)
    assignment = goal["assignment"]
    manifest = {"description": description, "items": [assignment]}
    if previous:
        manifest.update(prompt_template=None, member_prompts=[instructions])
        arguments = {"description": description, "prompt_template": None,
                     "resume_agent_ids": {previous: instructions}}
    else:
        template = "Managed assignment {{item}}.\n\n" + instructions
        manifest["prompt_template"] = template
        arguments = {**manifest, "member_worktrees": [assignment]}
    return arguments, contract_digest(manifest)


def round_outcome(execution):
    if stop := execution.get("stop"):
        return stop
    round_ = execution["round"]
    if round_.get("blocker", {}).get("code") == "deadline_reached":
        return "deadline_reached"
    if "blocker" in round_:
        return "blocked"
    if round_["state"] == "failed":
        return "failed"
    if round_.get("verification", {}).get("state") == "passed":
        return "ready_for_review"
    if round_["state"] == "settled" and round_["ordinal"] == execution["limit"]:
        return "limit_reached"
    return None


def select_goal_run(goal, at, *, limit, route, budget, verify_rounds=False, fresh_rounds=False, deadline_seconds=None):
    from wairu.sessions.swarm_routes import canonical_worker_route, split_worker_route

    if goal["at"] != at or goal["state"] != "active":
        raise GoalRevisionChanged("The goal is not active at that revision. Use /goal status.")
    if execution := goal.get("execution"):
        if verify_rounds or fresh_rounds or any(value is not None for value in (limit, route, budget, deadline_seconds)):
            raise ValueError("This goal already has a recorded round limit and route. Resume with its revision alone.")
        route = execution["authority"]["route"]["grant"]
        budget = execution["authority"]["budget"]
        return route, budget, round_outcome(execution)
    if limit is None or not route or not budget:
        raise ValueError("The first run requires --rounds, --route INSTANCE:MODEL and --budget")
    if type(limit) is not int or not 1 <= limit <= MAX_ROUNDS:
        raise ValueError(f"Choose between 1 and {MAX_ROUNDS} goal rounds")
    route = canonical_worker_route(route)
    split_worker_route(route)
    fresh_deadline_seconds(fresh_rounds, deadline_seconds, limit)
    return route, budget, None


def stop_expired(journal, workspace, session, at, *, submission=None):
    with journal.transaction(write=True) as db:
        goal = _goal_in(db, workspace, session)
        if goal["at"] != at or goal["state"] != "active":
            raise GoalRevisionChanged("The goal changed before its deadline could be recorded")
        run = goal["execution"]
        if round_outcome(run) or not deadline_reached(run):
            return goal
        if submission is not None:
            from wairu.sessions.goal_run_requests import admit_goal_run

            admit_goal_run(journal, db, workspace, session, submission, goal, run["round"])
        return _end_at_deadline(journal, db, workspace, session, goal)


def _end_at_deadline(journal, db, workspace, session, goal):
    run = goal["execution"]
    round_ = run["round"]
    if round_["state"] in {"checking_base", "base_checked", "pending"}:
        round_ = {**round_, "state": "expired"}
    return _append(journal, db, workspace, session, goal, "goal.execution.ended",
                   {**_body(goal), "execution": {**run, "round": round_, "stop": "deadline_reached"}})


def _admit_submission(journal, db, workspace, session, request, goal, round_):
    from wairu.sessions.goal_run_requests import admit_goal_run
    from wairu.sessions.turn_submissions import queued_submission_in

    _require_idle(db, workspace, session)
    if queued_submission_in(db, workspace, session):
        raise GoalConversationBusy("The queued companion prompt takes precedence over the goal run")
    admit_goal_run(journal, db, workspace, session, request, goal, round_)


def prepare_round(journal, workspace, session, at, authority, *, limit=None, verify_rounds=False,
                  fresh_rounds=False, deadline_seconds=None, submission=None, baseline_input=None):
    """Reserve the next ordinal or return the identical pending round after a restart."""
    with journal.transaction(write=True) as db:
        goal = _goal_in(db, workspace, session)
        if goal["at"] != at or goal["state"] != "active":
            raise GoalRevisionChanged("The goal is not active at that revision. Use /goal status.")
        execution = goal.get("execution")
        if execution:
            if round_outcome(execution):
                return goal, None
            if deadline_reached(execution):
                if submission is not None:
                    _admit_submission(journal, db, workspace, session, submission, goal, execution["round"])
                return _end_at_deadline(journal, db, workspace, session, goal), None
        plan = _live_plan(db, workspace, session, goal)
        handoff = baseline = repair_after = None
        if execution:
            if limit is not None or verify_rounds or fresh_rounds or deadline_seconds is not None:
                raise ValueError("This goal already has a recorded round limit and route. Resume with its revision alone.")
            if authority != execution["authority"]:
                raise JournalConflict("The original goal runner route, store, budget or tool policy changed")
            previous = execution["round"]
            limit = execution["limit"]
            fresh_rounds = execution.get("fresh_rounds") == 1
            if previous["state"] == "checking_base":
                if submission is not None:
                    _admit_submission(journal, db, workspace, session, submission, goal, previous)
                return goal, None
            if previous["state"] == "pending":
                args, digest = _request(db, workspace, session, goal, plan, previous["ordinal"], limit, previous["source"],
                                        previous.get("feedback"), fresh=fresh_rounds, baseline=previous.get("baseline"),
                                        search=authority.get("worktree_search") == 1,
                                        repair_after=previous.get("repair_after"))
                if digest != previous["request_sha256"]:
                    raise JournalConflict("The pending goal round prompt differs from its recorded request")
                if submission is not None:
                    _admit_submission(journal, db, workspace, session, submission, goal, previous)
                return goal, args
            if previous["state"] == "base_checked":
                ordinal, source, feedback = 1, None, None
                baseline = previous["baseline"]
            else:
                ordinal, source = previous["ordinal"] + 1, f"{previous['batch']}/1"
                feedback = previous.get("verification")
                if previous.get("repair_pending"):
                    repair_after = {"ordinal": previous["ordinal"], "verification": feedback["id"]}
                    feedback = _unchanged_failure(previous, feedback)
                    if feedback is None:
                        raise JournalConflict("The unchanged goal candidate lacks its original failed verification")
                if fresh_rounds:
                    handoff, source = {"source_id": source, "generation": previous["generation"]}, None
        else:
            if type(limit) is not int or not 1 <= limit <= MAX_ROUNDS:
                raise ValueError(f"Choose between 1 and {MAX_ROUNDS} goal rounds")
            if worktree_owner(db, goal["assignment"]) is not None:
                raise JournalConflict("The goal needs a worktree without an assigned swarm writer")
            ordinal, source = 1, None
            feedback = None
        round_ = {"ordinal": ordinal, "source": source, "state": "pending", "at": at + 1,
                  "batch": uuid5(UUID(goal["id"]), f"round:{ordinal}").hex}
        if feedback:
            round_["feedback"] = feedback
        if repair_after:
            round_["repair_after"] = repair_after
        if handoff:
            round_["handoff"] = handoff
        run = {**(execution or {}), "limit": limit, "authority": authority, "round": round_}
        if execution is None and fresh_rounds:
            seconds = fresh_deadline_seconds(True, deadline_seconds, limit)
            run.update(fresh_rounds=1, deadline=time.time() + seconds)
        if verify_rounds or fresh_rounds or baseline_input:
            run["verify_rounds"] = True
            if execution is None:
                run["retry_unchanged"] = 1
        if baseline_input:
            round_.update(state="checking_base", baseline_input=baseline_input)
            run["baseline"] = None
            event, args = "goal.baseline.opened", None
        else:
            args, digest = _request(db, workspace, session, goal, plan, ordinal, limit, source, feedback,
                                    fresh=fresh_rounds, baseline=baseline, search=authority.get("worktree_search") == 1,
                                    repair_after=repair_after)
            round_["request_sha256"] = digest
            if baseline:
                round_.update(baseline=baseline, baseline_input=previous["baseline_input"])
            event = "goal.round.opened"
        if submission is not None:
            _admit_submission(journal, db, workspace, session, submission, goal, round_)
        goal = _append(journal, db, workspace, session, goal, event, {**_body(goal), "execution": run})
        return goal, args


def settle_baseline(journal, workspace, session, admitted, result):
    with journal.transaction(write=True) as db:
        goal = _goal_in(db, workspace, session)
        if goal != admitted:
            return goal, False
        run = goal["execution"]
        round_ = run["round"]
        checkpoint = round_["baseline_input"]["checkpoint"]
        status = result["state"]
        if status in {"passed", "failed"} and (
            result.get("baseline") is not True or result.get("batch") != round_["batch"]
            or result.get("assignment") != goal["assignment"] or result.get("profile_sha256") != goal["profile_sha256"]
            or any(result.get(key) != checkpoint[key] for key in ("head", "content_sha256"))
            or [check["name"] for check in result["checks"]] != round_["baseline_input"]["checks"]
        ):
            raise JournalConflict("The verifier baseline differs from its admission")
        round_ = {**round_, "state": "base_checked", "baseline": result}
        if status not in {"passed", "failed"}:
            round_.update(state="blocked", blocker={"code": status, **({"verification": result["id"]} if "id" in result else {})})
        return _append(journal, db, workspace, session, goal, "goal.baseline.settled",
                       {**_body(goal), "execution": {**run, "round": round_, "baseline": result}}), True


def require_goal_effect(db, receipt, effect, *, opened=None, current=False):
    """Bind a native batch to the exact goal request in the swarm journal transaction."""
    if set(effect) != {"goal", "ordinal", "at", "batch"} or effect["batch"] != receipt.id:
        raise ValueError("Invalid swarm goal round binding")
    workspace, session = receipt.workspace, receipt.parent
    row = db.execute(
        """SELECT events.seq, events.body FROM events JOIN streams ON streams.id=events.stream
           WHERE streams.id=? AND streams.workspace=? AND streams.parent=? AND streams.category=?
             AND events.seq=? AND events.kind='goal.round.opened'""",
        (_stream(workspace, session), workspace, session, _CATEGORY, effect["at"]),
    ).fetchone()
    if row is None:
        raise ValueError("The swarm has no recorded goal round admission")
    original = _snapshot(row)
    if effect != effect_for(original):
        raise ValueError("The swarm differs from the recorded goal round")
    if current:
        goal = _goal_in(db, workspace, session)
        if (goal["at"] != receipt.goal_at or goal["state"] != "active" or goal["id"] != effect["goal"]
            or goal["execution"]["round"] != original["execution"]["round"]):
            raise GoalRevisionChanged("The goal changed before the worker could be admitted")
        if deadline_reached(goal["execution"]):
            raise GoalDeadlineReached("The goal execution deadline elapsed")
        _live_plan(db, workspace, session, goal)
    if opened is None:
        return
    run = original["execution"]
    authority = run["authority"]
    expected = run["round"]
    from wairu.sessions.swarm_routes import MemberRoute, read_member_route
    from wairu.sessions.swarm_worktrees import member_worktrees

    bindings = member_worktrees(opened)
    # A managed quote is admitted by the worker batch. The goal pins the route across batches.
    routes = opened.get("member_routes", [])
    route = read_member_route(routes[0]) if len(routes) == 1 else None
    request = {key: opened[key] for key in ("description", "items", "prompt_template", "member_prompts") if key in opened}
    if (
        len(bindings) != 1 or not bindings[0] or bindings[0]["assignment"] != original["assignment"]
        or contract_digest(request) != expected["request_sha256"]
        or not isinstance(route, MemberRoute) or replace(route, openrouter_quote=None).record() != authority["route"]
        or opened.get("budget_id") != authority["budget"] or not opened.get("worker_transport")
        or contract_digest(opened.get("policy")) != authority["policy_sha256"]
        or contract_digest(opened.get("worktree_catalog")) != authority["catalog_sha256"]
        or opened.get("goal_worktree_handoff") != expected.get("handoff")
        or opened.get("goal_worktree_baseline") != (expected.get("baseline_input") or {}).get("checkpoint")
        or opened.get("worker_compaction") != authority.get("compaction")
        or opened.get("code_index_grant") != authority.get("code_index")
        or opened.get("goal_deadline") != run.get("deadline")
        or ("deadline" in run and opened["generation_deadline"] > run["deadline"])
        or [source["source_id"] for source in opened.get("continuations", [])] != ([expected["source"]] if expected["source"] else [])
        or any(key in opened for key in ("fork", "steering", "nested_binding", "peer_group", "peer_messages"))
    ):
        raise ValueError("The worker request differs from the admitted goal worktree, policy or instructions")
    return expected


def goal_round_verification_in(db, receipt, effect):
    """Project verification from the exact settled ordinal in the parent goal."""
    from wairu.sessions.tool_inventory_receipts import _event_body

    workspace, session = receipt.workspace, receipt.parent
    row = db.execute("""
        SELECT events.seq, events.kind, events.digest, events.body FROM events JOIN streams ON streams.id=events.stream
        WHERE streams.id=? AND streams.workspace=? AND streams.parent=? AND streams.category=?
          AND events.seq>? AND events.kind='goal.round.settled' AND json_extract(events.body,'$.id')=?
          AND json_extract(events.body,'$.execution.round.at')=?
          AND json_extract(events.body,'$.execution.round.batch')=?
        ORDER BY events.seq LIMIT 1
        """, (_stream(workspace, session), workspace, session, _CATEGORY,
              effect["at"], effect["goal"], effect["at"], receipt.id)).fetchone()
    if row is not None:
        settled = _event_body(row, label="goal round settlement")["execution"]["round"]
        if settled["ordinal"] != effect["ordinal"]:
            raise ValueError("The goal verification differs from the recorded worker round")
        if verification := settled.get("verification"):
            fields = ("id", "base", "head", "content_sha256", "state", "checks")
            return {**{key: verification[key] for key in fields},
                    "generation": settled["generation"], "sequence": row["seq"]}
    return None


def _unchanged_failure(round_, verification):
    prior = round_.get("feedback") or round_.get("baseline")
    if (verification["state"] == "candidate_unchanged" and prior and prior["state"] == "failed"
            and verification.get("previous") == prior["id"]):
        return prior
    return None


def settle_round(journal, workspace, session, effect, sealed, at, verification=None):
    with journal.transaction(write=True) as db:
        goal = _goal_in(db, workspace, session)
        if goal.get("id") != effect["goal"]:
            # A cancellation followed by tracking another goal can race with settlement.
            return goal, False
        run = goal["execution"]
        round_ = run["round"]
        if effect != effect_for(goal) or round_["state"] != "pending":
            raise JournalConflict("The goal round changed before settling its receipt")
        members = sealed.get("members", [])
        if (sealed["batch_id"] != round_["batch"] or len(members) != 1
            or members[0].get("worktree_assignment") != goal["assignment"]):
            raise JournalConflict("The worker result does not belong to the recorded goal worktree")
        settled = {**round_, "state": "settled" if sealed["ok"] else "failed",
                   "generation": sealed["generation"], "worker": members[0]["agent_id"]}
        if sealed["ok"] and run.get("verify_rounds"):
            checkpoint = members[0].get("worktree_checkpoint", {})
            if (not verification or verification["batch"] != round_["batch"]
                or verification["assignment"] != goal["assignment"]
                or verification["profile_sha256"] != goal["profile_sha256"]
                or any(verification[key] != checkpoint.get(key) for key in ("head", "content_sha256"))):
                raise JournalConflict("The goal round lacks checks for its settled candidate")
            settled["verification"] = verification
            if (run.get("retry_unchanged") == 1 and "repair_after" not in round_
                    and round_["ordinal"] < run["limit"] and _unchanged_failure(round_, verification)):
                settled["repair_pending"] = True
            elif verification["state"] not in {"passed", "failed"}:
                settled["blocker"] = {"code": verification["state"], "verification": verification["id"]}
        uninterrupted = goal["at"] == at and goal["state"] == "active"
        goal = _append(journal, db, workspace, session, goal, "goal.round.settled",
                       {**_body(goal), "execution": {**run, "round": settled}})
        return goal, uninterrupted
