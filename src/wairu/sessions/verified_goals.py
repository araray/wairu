"""Operator-reviewed session goals backed by exact worktree verifier receipts."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from wairu.sessions.coding_receipts import pending_interactive_in
from wairu.sessions.goal_check_receipts import goal_check_activity_in
from wairu.sessions.goal_execution_activity import goal_execution_activity_in
from wairu.sessions.goal_live_activity import format_goal_worker_activity, goal_worker_activity_in
from wairu.sessions.goal_waiver_signatures import (
    portable_waiver,
    sign_waiver,
    signing_policy,
    valid_policy,
    validate_waiver_reason,
)
from wairu.sessions.journal import JournalConflict, UninitializedJournal, format_elapsed_us
from wairu.sessions.schedule_rules import local_owner_uid
from wairu.sessions.session_plans import read_plan_in, validate_plan_criteria
from wairu.sessions.tool_inventory_receipts import _event_body
from wairu.sessions.worktrees import Worktrees

_CATEGORY = "verified-goal"
_TRANSITIONS = {
    "pause": ({"active"}, "paused"),
    "resume": ({"paused"}, "active"),
    "cancel": ({"active", "paused"}, "cancelled"),
}
VERIFIED_CHANGE_FIELDS = {"track": ("assignment", "plan_revision", "digest"), "complete": ("base", "head"),
                          "waive": ("criterion", "reason"), "revoke-waiver": ("criterion",),
                          **dict.fromkeys(_TRANSITIONS, ())}
VERIFIED_GOAL_ACTIONS = frozenset({"status", "history", *VERIFIED_CHANGE_FIELDS})
_USAGE = (
    "Use /goal status, /goal track ASSIGNMENT PLAN_REVISION DIGEST, "
    "/goal pause AT, /goal resume AT, /goal cancel AT, /goal complete AT BASE HEAD, "
    "/goal waive AT CHECK REASON, /goal revoke-waiver AT CHECK or /goal history [AFTER]"
)
_HISTORY_PAGE = 20


class GoalConversationBusy(JournalConflict):
    """The goal must wait for a recorded conversation turn to settle."""


class GoalRevisionChanged(JournalConflict):
    """A newer operator decision superseded the armed goal revision."""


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
    return _snapshot(row)


def _version(body):
    execution = body.get("execution", {})
    if execution.get("retry_unchanged") == 1:
        return 10
    if "code_index" in execution.get("authority", {}):
        return 9
    if "worktree_search" in execution.get("authority", {}):
        return 8
    if "compaction" in execution.get("authority", {}):
        return 7
    if "baseline" in execution:
        return 6
    if "plan_criteria" in body:
        return 5
    if "execution" in body:
        return 4 if execution.get("verify_rounds") is True else 3
    return 2 if "waiver_signing" in body else 1


def _snapshot(row):
    raw = row["body"]
    body = dict(raw) if isinstance(raw, dict) else json.loads(raw)
    version = body.pop("version", None)
    has_policy = "waiver_signing" in body
    if (
        type(version) is not int or version != _version(body)
        or (has_policy and not valid_policy(body["waiver_signing"]))
    ):
        raise JournalConflict("Unsupported verified goal contract")
    if "plan_criteria" in body:
        try:
            _bind_criteria(body["plan_criteria"], body["criteria"])
        except ValueError as exc:
            raise JournalConflict("The recorded goal criteria differ from its required checks") from exc
    body.pop("decision", None)
    return {**body, "at": row["seq"]}


def read_verified_goal(journal, workspace, session):
    try:
        with journal.transaction() as db:
            return _goal_in(db, workspace, session)
    except (FileNotFoundError, UninitializedJournal):
        return {"at": 0, "state": "inactive"}


def _append(journal, db, workspace, session, goal, kind, body, *, decision=None):
    seq = journal.append_in_transaction(
        db, stream=_stream(workspace, session), workspace=workspace, parent=session, category=_CATEGORY,
        expected_tail=goal["at"], command=f"{kind}/{goal['at'] + 1}", kind=kind,
        body={"version": _version(body), **body,
              **({"decision": decision} if decision is not None else {})},
    )
    return {**body, "at": seq}


def _require_idle(db, workspace, session):
    if pending := pending_interactive_in(db, workspace, session):
        raise GoalConversationBusy(f"Resume recorded turn {pending} before advancing the goal")


def _require_plan(db, workspace, session, revision, digest, *, at=None):
    plan = read_plan_in(db, workspace, session)
    if (plan["state"] != "accepted" or plan["revision"] != revision or plan["digest"] != digest
            or (at is not None and plan["at"] != at)):
        raise JournalConflict("The goal requires the current accepted plan revision and digest")
    return plan


def _bind_criteria(criteria, names):
    validate_plan_criteria(criteria)
    missing = sorted({name for item in criteria for name in item["checks"]} - set(names))
    if missing:
        raise ValueError("Plan criteria reference checks outside the pinned verifier profile: " + ", ".join(missing))
    return criteria


def _track(journal, workspace, session, assignment, revision, digest, *, at=None):
    worktrees = Worktrees(journal, Path(workspace))
    with worktrees.coordinator.claim(wait_seconds=10):
        candidate = worktrees.show(assignment)
        profile = candidate.get("verification_profile")
        if candidate["state"] != "ready" or not profile:
            raise ValueError("Choose a ready worktree assignment with a pinned verifier profile")
        with journal.transaction(write=True) as db:
            goal = _goal_in(db, workspace, session)
            if at is not None and goal["at"] != at:
                raise GoalRevisionChanged("The goal changed. Use /goal status before tracking the plan.")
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
            required = [check["name"] for check in profile["checks"]]
            body = {
                **binding, "id": uuid4().hex, "state": "active",
                "objective": plan["markdown"].splitlines()[0][2:].strip(),
                "criteria": required,
                **({"plan_criteria": _bind_criteria(plan["criteria"], required)} if "criteria" in plan else {}),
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


def _require_active(journal, workspace, session, at):
    goal = read_verified_goal(journal, workspace, session)
    if goal["at"] != at or goal["state"] != "active":
        raise JournalConflict("The goal is not active at that revision. Use /goal status.")
    if goal.get("execution", {}).get("round", {}).get("state") in {"checking_base", "base_checked", "pending"}:
        raise JournalConflict("Settle the pending goal round before changing its verification")
    return goal


def _require_evidence_admission(db, workspace, session, goal):
    if _goal_in(db, workspace, session) != goal:
        raise JournalConflict("The goal changed while checking verification. Use /goal status.")
    _require_idle(db, workspace, session)
    pin = goal["plan"]
    _require_plan(db, workspace, session, pin["revision"], pin["digest"], at=pin["at"])


def _waiver_basis(goal, evidence, check):
    return {
        "goal_id": goal["id"], "plan": goal["plan"], "assignment": goal["assignment"],
        "profile_sha256": goal["profile_sha256"], "base": evidence["base"], "head": evidence["head"],
        "round": evidence.get("round"), "check": check,
    }


def _eligible_waiver(goal, evidence, check):
    waiver = goal.get("waivers", {}).get(check["name"])
    if (waiver and waiver["basis"] == _waiver_basis(goal, evidence, check)
            and _matches_signing_policy(goal, waiver.get("attestation"))):
        return waiver
    return None


def _matches_signing_policy(goal, attestation):
    policy = goal.get("waiver_signing")
    return policy is None or (
        attestation and attestation.get("signature") and all(attestation.get(key) == value for key, value in policy.items())
    )


def _prepare_waiver(journal, workspace, session, at, criterion, reason):
    validate_waiver_reason(reason)
    goal = _require_active(journal, workspace, session, at)
    observed = goal.get("evidence", {})
    check = next((check for check in observed.get("checks", []) if check["name"] == criterion), None)
    if check is None or check["state"] == "passed":
        raise ValueError("Observe the candidate with /goal complete, then choose a non-passing required check")
    decision = {"at": at + 1, "reviewed_at": at, "basis": _waiver_basis(goal, observed, check),
                "operator_uid": local_owner_uid(), "reason": reason}
    return goal, decision


def _record_waiver(journal, workspace, session, goal, waiver):
    attestation = waiver.get("attestation")
    if not _matches_signing_policy(goal, attestation):
        raise ValueError("This goal requires a signed waiver from its enrolled principal and trust file")
    basis = waiver["basis"]
    criterion = basis["check"]["name"]
    worktrees = Worktrees(journal, Path(workspace))
    with worktrees.current_verification(
        goal["assignment"], basis["base"], basis["head"], goal["profile_sha256"],
    ) as evidence:
        current = next((row for row in evidence["checks"] if row["name"] == criterion), None)
        if basis != _waiver_basis(goal, evidence, current):
            raise JournalConflict("The check evidence changed. Observe the latest round with /goal complete.")
        with journal.transaction(write=True) as db:
            _require_evidence_admission(db, workspace, session, goal)
            previous = _eligible_waiver(goal, evidence, current)
            if (attestation is None and previous and previous["reason"] == waiver["reason"]
                    and previous["operator_uid"] == waiver["operator_uid"]):
                return goal
            return _append(
                journal, db, workspace, session, goal, "goal.waived",
                {**_body(goal), "waivers": {**goal.get("waivers", {}), criterion: waiver}}, decision=waiver,
            )


def _waive(journal, workspace, session, at, criterion, reason):
    goal, waiver = _prepare_waiver(journal, workspace, session, at, criterion, reason)
    return _record_waiver(journal, workspace, session, goal, waiver)


def require_waiver_signatures(journal, workspace, session, at, principal, signers):
    policy = signing_policy(principal, signers)
    goal = _require_active(journal, workspace, session, at)
    with journal.transaction(write=True) as db:
        _require_evidence_admission(db, workspace, session, goal)
        if goal.get("waiver_signing") == policy:
            return goal
        return _append(
            journal, db, workspace, session, goal, "goal.waiver_signing_required",
            {**_body(goal), "waiver_signing": policy},
            decision={"policy": policy, "reviewed_at": at, "operator_uid": local_owner_uid()},
        )


def record_signed_waiver(journal, workspace, session, at, criterion, reason, *, key, principal, signers):
    goal, waiver = _prepare_waiver(journal, workspace, session, at, criterion, reason)
    if (policy := goal.get("waiver_signing")) and signing_policy(principal, signers) != policy:
        raise ValueError("Use the enrolled principal and exact allowed signers file")
    with journal.transaction() as db:
        _require_evidence_admission(db, workspace, session, goal)
    # Signing can wait on a key or agent. Recheck all authority and evidence afterward.
    attestation = sign_waiver(waiver, key, signers, principal)
    return _record_waiver(journal, workspace, session, goal, {**waiver, "attestation": attestation})


def export_signed_waiver(journal, workspace, session, at):
    try:
        rows = journal.events(workspace, _CATEGORY, _stream(workspace, session), after=at - 1, limit=1)
    except (FileNotFoundError, UninitializedJournal) as exc:
        raise ValueError("No matching signed waiver decision") from exc
    if not rows or rows[0]["seq"] != at or rows[0]["kind"] != "goal.waived":
        raise ValueError("Choose the journal revision of a goal waiver decision")
    return portable_waiver(rows[0]["body"]["decision"])


def _revoke_waiver(journal, workspace, session, at, criterion):
    with journal.transaction(write=True) as db:
        goal = _goal_in(db, workspace, session)
        if goal["at"] != at or goal["state"] not in {"active", "paused"}:
            raise JournalConflict("The goal state or revision changed. Use /goal status.")
        waivers = dict(goal.get("waivers", {}))
        if not (revoked := waivers.pop(criterion, None)):
            raise ValueError("The current goal has no waiver for that check")
        return _append(
            journal, db, workspace, session, goal, "goal.waiver_revoked", {**_body(goal), "waivers": waivers},
            decision={"criterion": criterion, "waiver_at": revoked["at"], "reviewed_at": at,
                      "operator_uid": local_owner_uid()},
        )


def _completion(goal, evidence):
    if [check["name"] for check in evidence["checks"]] != goal["criteria"]:
        raise JournalConflict("Verification differs from the goal's required checks")
    criteria = []
    for check in evidence["checks"]:
        if check["state"] == "passed":
            criteria.append(check)
        elif waiver := _eligible_waiver(goal, evidence, check):
            criteria.append({"name": check["name"], "state": "waived", "waiver_at": waiver["at"]})
        else:
            return None
    return {"state": "waived", "criteria": criteria}


def _criterion_state(checks):
    open_states = {check["state"] for check in checks if "waiver_at" not in check and check["state"] != "passed"}
    if open_states - {"pending", "unconfirmed"}:
        return "failed"
    if open_states:
        return "unconfirmed" if "unconfirmed" in open_states else "pending"
    return "waived" if any("waiver_at" in check for check in checks) else "passed"


def _criteria_status(criteria, observed):
    result = []
    for criterion in criteria:
        checks = [observed.get(name, {"name": name, "state": "pending"}) for name in criterion["checks"]]
        result.append({"id": criterion["id"], "description": criterion["description"],
                       "state": _criterion_state(checks), "checks": checks})
    return result


def goal_view(goal):
    """Project requirements against the same receipts and waiver rules as goal completion."""
    if not (criteria := goal.get("plan_criteria")):
        return goal
    evidence = goal.get("evidence", {})
    committed = {}
    for check in evidence.get("checks", []):
        waiver = None if check["state"] == "passed" else _eligible_waiver(goal, evidence, check)
        committed[check["name"]] = {**check, **({"waiver_at": waiver["at"]} if waiver else {})}
    view = {**goal, "criterion_status": _criteria_status(criteria, committed)}
    candidate = goal.get("execution", {}).get("round", {}).get("verification", {})
    if checks := candidate.get("checks"):
        view["candidate_criterion_status"] = {
            "verification": candidate["id"], "state": candidate["state"],
            "criteria": _criteria_status(criteria, {check["name"]: check for check in checks}),
        }
    return view


def _complete(journal, workspace, session, at, base, head):
    goal = _require_active(journal, workspace, session, at)
    worktrees = Worktrees(journal, Path(workspace))
    with worktrees.current_verification(goal["assignment"], base, head, goal["profile_sha256"]) as evidence:
        with journal.transaction(write=True) as db:
            _require_evidence_admission(db, workspace, session, goal)
            completion = _completion(goal, evidence) if evidence["state"] != "passed" else None
            if evidence["state"] == "passed" or completion:
                return _append(
                    journal, db, workspace, session, goal, "goal.completed",
                    {**_body(goal), "state": "completed", "evidence": evidence,
                     **({"completion": completion} if completion else {})},
                )
            if evidence == goal.get("evidence"):
                return goal
            return _append(journal, db, workspace, session, goal, "goal.evidence",
                           {**_body(goal), "evidence": evidence})


def _history(journal, workspace, session, after):
    stream = _stream(workspace, session)
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            rows = list(db.execute("""
                SELECT e.rowid AS position, e.seq, e.at, e.kind, e.body, e.digest
                FROM streams s JOIN events e ON e.stream=s.id
                WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.seq>?
                ORDER BY e.seq LIMIT ?
                """, (stream, workspace, session, _CATEGORY, after, _HISTORY_PAGE + 1)))
            events = [_history_event(db, journal, workspace, session, stream, row) for row in rows[:_HISTORY_PAGE]]
    except (FileNotFoundError, UninitializedJournal):
        return {"events": [], "next_after": None}
    return {"events": events, "next_after": events[-1]["at"] if len(rows) > _HISTORY_PAGE else None}


def _history_event(db, journal, workspace, session, stream, row):
    kind = row["kind"]
    body = _event_body(row, label="goal history")
    event = {"at": row["seq"], "time": row["at"], "event": kind, "state": body["state"], "id": body["id"]}
    if kind in {"goal.waived", "goal.waiver_revoked", "goal.waiver_signing_required"}:
        event["decision"] = body["decision"]
    if kind == "goal.completed" and "completion" in body:
        event["completion"] = body["completion"]
    if kind in {"goal.baseline.opened", "goal.baseline.settled", "goal.round.opened", "goal.round.settled", "goal.execution.ended"}:
        event["round"] = body["execution"]["round"]
    if kind == "goal.execution.ended":
        event["outcome"] = body["execution"]["stop"]
    if "plan_criteria" in body:
        view = goal_view(_snapshot({"seq": row["seq"], "body": body}))
        event["criterion_status"] = view["criterion_status"]
        if "candidate_criterion_status" in view:
            event["candidate_criterion_status"] = view["candidate_criterion_status"]
    if kind in {"goal.baseline.settled", "goal.round.settled"} or (
        kind == "goal.execution.ended" and event["round"]["state"] == "expired"
    ):
        try:
            event["execution_activity"] = goal_execution_activity_in(db, journal, workspace, session, stream, body, row)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            event["execution_activity"] = {"unavailable": True}
    return event


def _revision(value):
    if not re.fullmatch(r"[1-9][0-9]{0,17}", value):
        raise ValueError("Use the positive revision shown with the goal or plan")
    return int(value)


def verified_goal_command(journal, workspace, session, arguments):
    action, *rest = (arguments.strip() or "status").split(maxsplit=1)
    arguments = rest[0] if rest else ""
    if action == "status" and not arguments:
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                goal = _goal_in(db, workspace, session)
                activity = goal_check_activity_in(db, journal, workspace, session, goal)
                try:
                    worker = goal_worker_activity_in(db, journal, workspace, session, _stream(workspace, session), goal)
                except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
                    worker = {"state": "unavailable", "batch_id": goal["execution"]["round"]["batch"]}
        except (FileNotFoundError, UninitializedJournal):
            return {"at": 0, "state": "inactive"}
        view = goal_view(goal)
        return {**view, **({"check_activity": activity} if activity else {}), **({"worker_activity": worker} if worker else {})}
    if action == "history":
        return _history(journal, workspace, session, _revision(arguments) if arguments else 0)
    at, fields = parse_verified_goal_change(action, arguments)
    return goal_view(change_verified_goal(journal, workspace, session, action, at, *fields.values()))


def change_verified_goal(journal, workspace, session, action, at, *values):
    """Apply a structured, reviewed action from a workspace companion."""
    scope = journal, workspace, session
    if action == "track":
        result = _track(*scope, *values, at=at)
    elif action in _TRANSITIONS:
        result = _transition(*scope, action, at)
    elif action == "complete":
        result = _complete(*scope, at, *values)
    elif action == "waive":
        result = _waive(*scope, at, *values)
    elif action == "revoke-waiver":
        result = _revoke_waiver(*scope, at, *values)
    else:
        raise ValueError(_USAGE)
    return result


def parse_verified_goal_change(action, arguments):
    if action not in VERIFIED_CHANGE_FIELDS:
        raise ValueError(_USAGE)
    parts = arguments.split(maxsplit=2 if action == "waive" else -1)
    fields = VERIFIED_CHANGE_FIELDS[action]
    if action == "track" and len(parts) == 3 and re.fullmatch(r"[0-9a-f]{64}", parts[2]):
        return None, dict(zip(fields, (parts[0], _revision(parts[1]), parts[2]), strict=True))
    if action != "track" and len(parts) == len(fields) + 1:
        return _revision(parts[0]), dict(zip(fields, parts[1:], strict=True))
    raise ValueError(_USAGE)


def _format_verifier_check(check):
    from wairu.sessions.worktree_verifiers import format_verifier_counters

    details = f"  {check['name']} · {check['state']}"
    if counters := check.get("counters"):
        details += f" · {format_verifier_counters(counters)}"
    if error := check.get("report_error"):
        details += f" · {error} counter report"
    if (elapsed := check.get("elapsed_us")) is not None:
        details += f" · {format_elapsed_us(elapsed)}"
    return details


def _format_goal_checks(label, settled, activity):
    if settled:
        receipt = f" · {settled['id']}" if "id" in settled else ""
        timing = {check["name"]: check for check in activity.get("checks", [])}
        rows = ({**check, **timing.get(check["name"], {})} for check in settled["checks"])
        return [f"{label} checks {settled['state']}{receipt}", *map(_format_verifier_check, rows)]
    if activity:
        return [f"{label} check activity · {activity['id']}", *map(_format_verifier_check, activity["checks"])]
    return []


def _format_execution_activity(activity):
    if activity.get("unavailable"):
        return ["  Execution activity unavailable"]
    lines = []
    if (elapsed := activity["elapsed_us"]) is not None:
        lines.append(f"  {activity['phase'].capitalize()} elapsed · {format_elapsed_us(elapsed)}")
    if worker := activity.get("worker"):
        counts = ((worker["model_attempts"], "model attempt"), (worker["tool_results"], "tool result"),
                  (worker["context_compactions"], "context compaction"))
        details = [f"{count:,} {label}{'s' if count != 1 else ''}" for count, label in counts]
        if (elapsed := worker.get("elapsed_us")) is not None:
            details.append(f"{format_elapsed_us(elapsed)} worker batch")
        lines.append("  Worker · " + " · ".join(details))
        if delta := worker.get("compaction_token_delta"):
            lines.append(f"  Compaction · {delta['estimated_tokens']:+,} estimated tokens · "
                         f"{delta['measured']:,}/{worker['context_compactions']:,} measured")
        if worker.get("context_rejections"):
            lines.append(f"  Context recovery · {worker['context_rejections']:,} rejected · "
                         f"{worker['context_retries']:,} prepared · {worker['context_retry_stops']:,} stopped")
    for phase in activity.get("check_activity", {}).values():
        lines.extend(_format_verifier_check(check) for check in phase["checks"])
    return lines


def format_verified_goal(goal):
    if "events" in goal:
        lines = ["Verified goal history"]
        for event in goal["events"]:
            line = f"#{event['at']} · {event['event']} · {event['state']}"
            if decision := event.get("decision"):
                if basis := decision.get("basis"):
                    line += f" · {basis['check']['name']} · {decision['reason']}"
                elif policy := decision.get("policy"):
                    line += f" · signer {policy['principal']}"
                else:
                    line += f" · {decision['criterion']} · waiver #{decision['waiver_at']}"
            if round_ := event.get("round"):
                line += f" · round {round_['ordinal']} {round_['state']} · batch {round_['batch']}"
                if repair := round_.get("repair_after"):
                    line += f" · repair after unchanged round {repair['ordinal']}"
                if baseline := round_.get("baseline"):
                    line += f" · baseline {baseline['state']}"
                if candidate := round_.get("verification"):
                    line += f" · candidate checks {candidate['state']} · {candidate['id']}"
            if criteria := event.get("criterion_status"):
                line += " · " + ", ".join(f"{item['id']} {item['state']}" for item in criteria)
            lines.append(line)
            if activity := event.get("execution_activity"):
                lines.extend(_format_execution_activity(activity))
        if goal["next_after"] is not None:
            lines.append(f"More history · /goal history {goal['next_after']}")
        return "\n".join(lines)
    if goal["state"] == "inactive":
        return "No verified goal. Use /goal track ASSIGNMENT PLAN_REVISION DIGEST after accepting a plan."
    plan = goal["plan"]
    lines = [
        f"Goal {goal['state']} · revision {goal['at']}",
        goal["objective"],
        f"Accepted plan revision {plan['revision']} · {plan['digest']}",
        f"Worktree {goal['assignment']} · verifier profile {goal['profile_sha256']}",
    ]
    if policy := goal.get("waiver_signing"):
        lines.append(f"Required waiver signer {policy['principal']} · trust {policy['allowed_signers_sha256']}")
    if execution := goal.get("execution"):
        round_ = execution["round"]
        lines.append(f"Goal round {round_['ordinal']}/{execution['limit']} · {round_['state']} · batch {round_['batch']}")
        if round_.get("repair_pending") and not execution.get("stop"):
            lines.append("Candidate unchanged · repair available in the next round")
        if repair := round_.get("repair_after"):
            lines.append(f"Repair after unchanged round {repair['ordinal']} · verification {repair['verification']}")
        if execution.get("fresh_rounds") == 1:
            deadline = datetime.fromtimestamp(execution["deadline"], timezone.utc).isoformat(timespec="seconds")
            lines.append(f"Fresh goal workers · deadline {deadline}")
        if compaction := execution["authority"].get("compaction"):
            policy = compaction["policy"]
            details = [policy["auto"]]
            for key, unit, label in (("rolling_threshold_tokens", "tokens", "rolling"),
                                     ("rolling_threshold_bytes", "bytes", "rolling"),
                                     ("continuation_threshold_tokens", "tokens", "continuation")):
                if key in policy:
                    details.append(f"{policy[key]:,} estimated {unit} for {label}")
            lines.append("Worker compaction · " + " · ".join(details))
        if stop := execution.get("stop"):
            lines.append(f"Goal execution ended · {stop.replace('_', ' ')}")
        if index := execution["authority"].get("code_index"):
            lines.append(f"Keyword index {index['collection']} · generation {index['generation']}")
        if worker := goal.get("worker_activity"):
            lines.extend(format_goal_worker_activity(worker))
        activity = goal.get("check_activity", {})
        lines.extend(_format_goal_checks("Baseline", execution.get("baseline"), activity.get("baseline", {})))
        lines.extend(_format_goal_checks("Candidate", round_.get("verification"), activity.get("candidate", {})))
        if blocker := round_.get("blocker"):
            lines.append(f"Goal blocked · {blocker['code']}")
    evidence = goal.get("evidence", {})
    if evidence:
        lines.append(f"Verification {evidence['state']} · {evidence['base']} → {evidence['head']}")
        if evidence.get("round"):
            lines.append(f"Verifier round {evidence['round']}")
    if goal.get("completion", {}).get("state") == "waived":
        lines.append("Completion includes operator waivers")
    view = goal_view(goal)
    sections = (("Acceptance criteria", view.get("criterion_status")),
                ("Candidate criteria", view.get("candidate_criterion_status", {}).get("criteria")))
    for label, criteria in sections:
        if not criteria:
            continue
        lines.append(label)
        for item in criteria:
            check_names = ", ".join(check["name"] for check in item["checks"])
            lines.append(f"  {item['id']} · {item['state']} · {item['description']} · {check_names}")
    checks = {check["name"]: check for check in evidence.get("checks", [])}
    for name in goal["criteria"]:
        check = checks.get(name, {})
        receipt = f" · receipt #{check['seq']}" if "seq" in check else ""
        lines.append(f"  {name} · {check.get('state', 'pending')}{receipt}")
        if waiver := goal.get("waivers", {}).get(name):
            label = "waiver" if check and _eligible_waiver(goal, evidence, check) else "earlier waiver"
            attestation = waiver.get("attestation")
            signer = f" · signed by {attestation['principal']}" if attestation else ""
            lines.append(f"    {label} #{waiver['at']}{signer} · {waiver['reason']}")
    return "\n".join(lines)
