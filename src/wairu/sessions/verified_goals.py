"""Operator-reviewed session goals backed by exact worktree verifier receipts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from wairu.sessions.coding_receipts import pending_interactive_in
from wairu.sessions.journal import JournalConflict, UninitializedJournal
from wairu.sessions.session_plans import read_plan_in
from wairu.sessions.worktrees import Worktrees

_CATEGORY = "verified-goal"
_TRANSITIONS = {
    "pause": ({"active"}, "paused"),
    "resume": ({"paused"}, "active"),
    "cancel": ({"active", "paused"}, "cancelled"),
}
VERIFIED_GOAL_ACTIONS = frozenset({"status", "track", "complete", *_TRANSITIONS})
_USAGE = (
    "Use /goal status, /goal track ASSIGNMENT PLAN_REVISION DIGEST, "
    "/goal pause AT, /goal resume AT, /goal cancel AT or /goal complete AT BASE HEAD"
)


def _stream(workspace, session):
    return uuid5(NAMESPACE_URL, f"wairu:verified-goal:{workspace}\0{session}").hex


def _goal_in(db, workspace, session):
    identifier = _stream(workspace, session)
    row = db.execute(
        """SELECT events.seq, events.body FROM streams
           JOIN events ON events.stream=streams.id AND events.seq=streams.tail
           WHERE streams.id=? AND streams.workspace=? AND streams.parent=? AND streams.category=?""",
        (identifier, workspace, session, _CATEGORY),
    ).fetchone()
    if row is None:
        return {"at": 0, "state": "inactive"}
    body = json.loads(row["body"])
    version = body.pop("version", None)
    if type(version) is not int or version != 1:
        raise JournalConflict("Unsupported verified goal contract")
    return {**body, "at": row["seq"]}


def read_verified_goal(journal, workspace, session):
    try:
        with journal.transaction() as db:
            return _goal_in(db, workspace, session)
    except (FileNotFoundError, UninitializedJournal):
        return {"at": 0, "state": "inactive"}


def _append(journal, db, workspace, session, goal, kind, body):
    seq = journal.append_in_transaction(
        db, stream=_stream(workspace, session), workspace=workspace, parent=session, category=_CATEGORY,
        expected_tail=goal["at"], command=f"{kind}/{goal['at'] + 1}", kind=kind,
        body={"version": 1, **body},
    )
    return {**body, "at": seq}


def _require_idle(db, workspace, session):
    if pending := pending_interactive_in(db, workspace, session):
        raise JournalConflict(f"Resume recorded turn {pending} before changing the goal's verification")


def _require_plan(db, workspace, session, revision, digest, *, at=None):
    plan = read_plan_in(db, workspace, session)
    if (plan["state"] != "accepted" or plan["revision"] != revision or plan["digest"] != digest
            or (at is not None and plan["at"] != at)):
        raise JournalConflict("The goal requires the current accepted plan revision and digest")
    return plan


def _track(journal, workspace, session, assignment, revision, digest):
    worktrees = Worktrees(journal, Path(workspace))
    with worktrees.coordinator.claim(wait_seconds=10):
        candidate = worktrees.show(assignment)
        profile = candidate.get("verification_profile")
        if candidate["state"] != "ready" or not profile:
            raise ValueError("Choose a ready worktree assignment with a pinned verifier profile")
        with journal.transaction(write=True) as db:
            goal = _goal_in(db, workspace, session)
            _require_idle(db, workspace, session)
            plan = _require_plan(db, workspace, session, revision, digest)
            binding = {
                "plan": {key: plan[key] for key in ("id", "at", "revision", "digest")},
                "assignment": assignment,
                "profile_sha256": profile["sha256"],
            }
            if goal["state"] in {"active", "paused", "completed"} and all(goal[key] == value for key, value in binding.items()):
                return goal
            if goal["state"] in {"active", "paused"}:
                raise JournalConflict("Complete or cancel the current verified goal before tracking a new one")
            body = {
                **binding, "id": uuid4().hex, "state": "active",
                "objective": plan["markdown"].splitlines()[0][2:].strip(),
                "criteria": [check["name"] for check in profile["checks"]],
            }
            return _append(journal, db, workspace, session, goal, "goal.tracked", body)


def _body(goal):
    return {key: value for key, value in goal.items() if key != "at"}


def _transition(journal, workspace, session, action, at):
    before, after = _TRANSITIONS[action]
    with journal.transaction(write=True) as db:
        goal = _goal_in(db, workspace, session)
        if goal["at"] != at or goal["state"] not in before:
            raise JournalConflict("The goal state or revision changed. Use /goal status.")
        if action == "resume":
            plan = goal["plan"]
            _require_plan(db, workspace, session, plan["revision"], plan["digest"], at=plan["at"])
        return _append(
            journal, db, workspace, session, goal, "goal.transition", {**_body(goal), "state": after},
        )


def _complete(journal, workspace, session, at, base, head):
    goal = read_verified_goal(journal, workspace, session)
    if goal["at"] != at or goal["state"] != "active":
        raise JournalConflict("The goal is not active at that revision. Use /goal status.")
    worktrees = Worktrees(journal, Path(workspace))
    with worktrees.current_verification(goal["assignment"], base, head, goal["profile_sha256"]) as evidence:
        with journal.transaction(write=True) as db:
            if _goal_in(db, workspace, session) != goal:
                raise JournalConflict("The goal changed while checking verification. Use /goal status.")
            _require_idle(db, workspace, session)
            pin = goal["plan"]
            _require_plan(db, workspace, session, pin["revision"], pin["digest"], at=pin["at"])
            if evidence["state"] == "passed":
                return _append(journal, db, workspace, session, goal, "goal.completed",
                               {**_body(goal), "state": "completed", "evidence": evidence})
            if evidence == goal.get("evidence"):
                return goal
            return _append(journal, db, workspace, session, goal, "goal.evidence",
                           {**_body(goal), "evidence": evidence})


def _revision(value):
    if not re.fullmatch(r"[1-9][0-9]{0,17}", value):
        raise ValueError("Use the positive revision shown with the goal or plan")
    return int(value)


def verified_goal_command(journal, workspace, session, arguments):
    action, *parts = (arguments.strip() or "status").split()
    if action == "status" and not parts:
        return read_verified_goal(journal, workspace, session)
    if action == "track" and len(parts) == 3:
        assignment, revision, digest = parts
        if re.fullmatch(r"[0-9a-f]{64}", digest):
            return _track(journal, workspace, session, assignment, _revision(revision), digest)
    if action in _TRANSITIONS and len(parts) == 1:
        return _transition(journal, workspace, session, action, _revision(parts[0]))
    if action == "complete" and len(parts) == 3:
        at, base, head = parts
        return _complete(journal, workspace, session, _revision(at), base, head)
    raise ValueError(_USAGE)


def format_verified_goal(goal):
    if goal["state"] == "inactive":
        return "No verified goal. Use /goal track ASSIGNMENT PLAN_REVISION DIGEST after accepting a plan."
    plan = goal["plan"]
    lines = [
        f"Goal {goal['state']} · revision {goal['at']}",
        goal["objective"],
        f"Accepted plan revision {plan['revision']} · {plan['digest']}",
        f"Worktree {goal['assignment']} · verifier profile {goal['profile_sha256']}",
    ]
    evidence = goal.get("evidence", {})
    if evidence:
        lines.append(f"Verification {evidence['state']} · {evidence['base']} → {evidence['head']}")
        if evidence.get("round"):
            lines.append(f"Verifier round {evidence['round']}")
    checks = {check["name"]: check for check in evidence.get("checks", [])}
    for name in goal["criteria"]:
        check = checks.get(name, {})
        receipt = f" · receipt #{check['seq']}" if "seq" in check else ""
        lines.append(f"  {name} · {check.get('state', 'pending')}{receipt}")
    return "\n".join(lines)
