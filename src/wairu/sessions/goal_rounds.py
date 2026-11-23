"""Durable admission and settlement for one bounded verified-goal writer."""

from uuid import UUID, uuid5

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.session_plans import plan_document
from wairu.sessions.verified_goals import (
    _CATEGORY,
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


def _live_plan(db, workspace, session, goal):
    _require_idle(db, workspace, session)
    require_active_assignment(db, goal["assignment"])
    pin = goal["plan"]
    return _require_plan(db, workspace, session, pin["revision"], pin["digest"], at=pin["at"])


def effect_for(goal):
    round_ = goal["execution"]["round"]
    return {"goal": goal["id"], "ordinal": round_["ordinal"], "at": round_["at"], "batch": round_["batch"]}


def _request(goal, plan, ordinal, limit, previous, feedback=None):
    description = f"Work on verified goal {goal['id']} (round {ordinal}/{limit})"
    instructions = (
        f"Round {ordinal} of {limit}. Use the assigned worktree to implement or refine the accepted plan. "
        "Read the current files and keep changes within the assignment's owned paths. If the candidate "
        "already satisfies the plan, inspect it and report that without making unnecessary edits. Leave "
        "the candidate for the operator to verify. Report changes, remaining work, and uncertainties.\n\n"
        f"Accepted plan:\n{plan_document(plan)}"
    )
    if feedback:
        status = "\n".join(f"- {row['name']}: {row['state']}" for row in feedback["checks"])
        instructions += "\n\nPrevious candidate verifier checks:\n" + status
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
    round_ = execution["round"]
    if "blocker" in round_:
        return "blocked"
    if round_["state"] == "failed":
        return "failed"
    if round_.get("verification", {}).get("state") == "passed":
        return "ready_for_review"
    if round_["state"] == "settled" and round_["ordinal"] == execution["limit"]:
        return "limit_reached"
    return None


def prepare_round(journal, workspace, session, at, authority, *, limit=None, verify_rounds=False):
    """Reserve the next ordinal or return the identical pending round after a restart."""
    with journal.transaction(write=True) as db:
        goal = _goal_in(db, workspace, session)
        if goal["at"] != at or goal["state"] != "active":
            raise GoalRevisionChanged("The goal is not active at that revision. Use /goal status.")
        plan = _live_plan(db, workspace, session, goal)
        execution = goal.get("execution")
        if execution:
            if limit is not None or verify_rounds:
                raise ValueError("This goal already has a recorded round limit and route. Resume with its revision alone.")
            if authority != execution["authority"]:
                raise JournalConflict("The original goal runner route, store, budget or tool policy changed")
            previous = execution["round"]
            if round_outcome(execution):
                return goal, None
            limit = execution["limit"]
            if previous["state"] == "pending":
                args, digest = _request(goal, plan, previous["ordinal"], limit, previous["source"], previous.get("feedback"))
                if digest != previous["request_sha256"]:
                    raise JournalConflict("The pending goal round prompt differs from its recorded request")
                return goal, args
            ordinal, source = previous["ordinal"] + 1, f"{previous['batch']}/1"
            feedback = previous.get("verification")
        else:
            if type(limit) is not int or not 1 <= limit <= MAX_ROUNDS:
                raise ValueError(f"Choose between 1 and {MAX_ROUNDS} goal rounds")
            if worktree_owner(db, goal["assignment"]) is not None:
                raise JournalConflict("The goal needs a worktree without an assigned swarm writer")
            ordinal, source = 1, None
            feedback = None
        args, digest = _request(goal, plan, ordinal, limit, source, feedback)
        round_ = {"ordinal": ordinal, "source": source, "state": "pending", "at": at + 1,
                  "batch": uuid5(UUID(goal["id"]), f"round:{ordinal}").hex, "request_sha256": digest}
        if feedback:
            round_["feedback"] = feedback
        run = {**(execution or {}), "limit": limit, "authority": authority, "round": round_}
        if verify_rounds:
            run["verify_rounds"] = True
        goal = _append(journal, db, workspace, session, goal, "goal.round.opened", {**_body(goal), "execution": run})
        return goal, args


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
        _live_plan(db, workspace, session, goal)
    if opened is None:
        return
    run = original["execution"]
    authority = run["authority"]
    expected = run["round"]
    from wairu.sessions.swarm_worktrees import member_worktrees

    bindings = member_worktrees(opened)
    request = {key: opened[key] for key in ("description", "items", "prompt_template", "member_prompts") if key in opened}
    if (
        len(bindings) != 1 or not bindings[0] or bindings[0]["assignment"] != original["assignment"]
        or contract_digest(request) != expected["request_sha256"]
        or opened.get("member_routes") != [authority["route"]]
        or opened.get("budget_id") != authority["budget"] or not opened.get("worker_transport")
        or contract_digest(opened.get("policy")) != authority["policy_sha256"]
        or contract_digest(opened.get("worktree_catalog")) != authority["catalog_sha256"]
        or [source["source_id"] for source in opened.get("continuations", [])] != ([expected["source"]] if expected["source"] else [])
        or any(key in opened for key in ("fork", "steering", "nested_binding", "peer_group", "peer_messages", "worker_compaction"))
    ):
        raise ValueError("The worker request differs from the admitted goal worktree, policy or instructions")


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
            if verification["state"] not in {"passed", "failed"}:
                settled["blocker"] = {"code": verification["state"], "verification": verification["id"]}
        uninterrupted = goal["at"] == at and goal["state"] == "active"
        goal = _append(journal, db, workspace, session, goal, "goal.round.settled",
                       {**_body(goal), "execution": {**run, "round": settled}})
        return goal, uninterrupted
