"""Reviewed mission graphs with durable, dependency-ready Tower waves."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from contextlib import suppress
from itertools import combinations
from pathlib import Path
from threading import Event
from time import monotonic
from uuid import NAMESPACE_URL, UUID, uuid5

from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalWriter,
    UninitializedJournal,
    contract_digest,
)
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_submissions import read_manifest
from wairu.sessions.swarm_tasks import MAX_TASKS, _validate_dependencies
from wairu.sessions.tower_artifacts import artifact_address, changes_requested, deliverables
from wairu.sessions.tower_findings import FINDINGS_PROTOCOL, valid_finding_selection
from wairu.sessions.tower_landing import landing_progress
from wairu.sessions.tower_missions import (
    _missions,
    _peer_messages,
    _preview_launch,
    batch_status,
    launch_submission,
)
from wairu.sessions.tower_rebase import apply_rebase, automatic_rebase_status, preview_rebase
from wairu.sessions.tower_surveys import report_in, survey_report, survey_scope
from wairu.sessions.worktree_verifiers import read_profile
from wairu.sessions.worktrees import WORKTREE_CATEGORIES, _git, _owned_path

_CATEGORY = "tower-plan"
_PUBLISHED = "tower.plan_published"
_OPENED = "tower.wave_opened"
_BOUND = "tower.wave_bound"
_PAUSED = "tower.plan_paused"
_RESUMED = "tower.plan_resumed"
_ID = re.compile(r"[0-9a-f]{32}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REBASE_CANDIDATES = {"ready", "pending"}


def _plan_id(tower, digest):
    return uuid5(NAMESPACE_URL, f"wairu:tower-plan:{tower.coordinator.id}:{digest}").hex


def _assignment(plan_id, mission_id):
    return uuid5(UUID(plan_id), f"mission:{mission_id}").hex


def _launch_item(mission, assignment):
    item = {key: mission[key] for key in ("id", "objective", "route")}
    if mission.get("kind") == "survey":
        return {**item, "kind": "survey", "scope": mission["scope"]}
    item.update({policy: mission[policy] for policy in ("auto_commit", "auto_review") if policy in mission})
    if mission.get("kind") == "artifact":
        return {**item, "kind": "artifact", "assignment": assignment, "deliverables": mission["deliverables"]}
    return {**item, "assignment": assignment}


def _profile(tower, mission, workspace):
    if "verifier_profile" in mission and "review_profile_from" in mission:
        raise ValueError("Choose a verifier file or an assignment with pinned checks and reviewers")
    if "review_profile_from" in mission:
        if not isinstance(mission["review_profile_from"], str):
            raise ValueError("Supply the assignment ID with the pinned review profile")
        source = tower.worktrees.show(mission["review_profile_from"])
        policy = source.get("reviewer_profile")
        if not policy or policy["version"] != 2 or policy["workspace"] != workspace:
            raise ValueError("The review profile must pin a council in this workspace")
        return {"verification": source["verification_profile"], "reviewers": policy}
    if "verifier_profile" in mission:
        if not isinstance(mission["verifier_profile"], str) or not mission["verifier_profile"]:
            raise ValueError("Supply the path of a verifier profile")
        return {"verification": read_profile(Path(mission["verifier_profile"]))}
    return {}


def preview_plan(tower, path):
    return prepare_plan(tower, read_manifest(path, "Tower plan"))


def prepare_plan(tower, raw, *, pinned_profile=None, selected_findings=None):
    if (not isinstance(raw, dict) or set(raw) - {"peer_messages"} != {"missions", "budget"}
            or not isinstance(raw["missions"], list) or not 1 <= len(raw["missions"]) <= MAX_TASKS):
        raise ValueError(f"Supply a workspace budget and one to {MAX_TASKS} missions")
    peers = _peer_messages(raw)
    state, _ = tower._snapshot()
    target, head = tower.worktrees.target_branch(tower._active_base(state))
    if selected_findings and not valid_finding_selection(selected_findings, tower.workspace, target):
        raise ValueError("The selected findings differ from the Tower plan's repository or target")
    workspace = str(Path.cwd().resolve())
    common = {"id", "objective", "route"}
    required = common | {"path", "owns"}
    optional = {"depends", "verifier_profile", "review_profile_from", "kind", "findings", "auto_commit", "auto_review",
                "auto_rebase"}
    missions, paths = [], []
    for mission in raw["missions"]:
        if (not isinstance(mission, dict) or not common <= mission.keys()
                or not isinstance(mission.get("depends", []), list)
                or any(not isinstance(item, str) for item in mission.get("depends", []))):
            raise ValueError("Supply the mission ID, objective, route and any prerequisites")
        refs = mission.get("findings", [])
        if "findings" in mission and (
            not isinstance(refs, list) or not refs or any(not isinstance(key, str) for key in refs)
            or len(set(refs)) != len(refs) or set(refs) - (selected_findings or {}).keys()
        ):
            raise ValueError("Link missions only to findings selected for this draft")
        links = {"findings": refs} if refs else {}
        if mission.get("kind") == "survey":
            if mission.keys() - common - {"kind", "scope", "depends", "findings"}:
                raise ValueError("A survey accepts read scopes and prerequisites")
            missions.append({**{key: mission[key] for key in common}, "kind": "survey",
                             "scope": survey_scope(mission.get("scope")), "depends": mission.get("depends", []), **links})
            continue
        kind = mission.get("kind", "build")
        extension = {"deliverables"} if kind == "artifact" else set()
        if (not required <= mission.keys() or mission.keys() - required - optional - extension
                or kind not in ("build", "artifact")
                or not isinstance(mission["owns"], list) or not mission["owns"]
                or any(not isinstance(item, str) for item in mission["owns"])
                or not isinstance(mission["path"], str) or not mission["path"]):
            raise ValueError("Supply each mission's id, objective, route, unused checkout path, and owned paths")
        if "auto_rebase" in mission and type(mission["auto_rebase"]) is not bool:
            raise ValueError("Set auto_rebase to true or false")
        checkout = Path(mission["path"])
        if checkout.is_symlink():
            raise ValueError("Choose an unused worktree directory")
        checkout = checkout.resolve()
        tower.worktrees._check_destination(checkout)
        paths.append(checkout)
        owns = sorted({_owned_path(item) for item in mission["owns"]})
        profile = _profile(tower, mission, workspace) if pinned_profile is None else pinned_profile
        if mission.get("auto_review"):
            from wairu.sessions.tower_reviews import review_profile_pins

            review_profile_pins(profile.get("verification"), profile.get("reviewers"), workspace)
        artifact = {}
        if kind == "artifact":
            if pinned_profile is not None:
                profile = {key: profile[key] for key in ("verification",) if key in profile}
            if profile.get("reviewers"):
                raise ValueError("Artifact missions use owner acceptance and may pin a verifier profile")
            artifact = {"kind": kind, "deliverables": deliverables(mission.get("deliverables", []), owns)}
        missions.append({
            **{key: mission[key] for key in ("id", "objective", "route")}, "path": str(checkout),
            "owns": owns, "depends": mission.get("depends", []), **profile, **artifact, **links,
            **{policy: mission[policy] for policy in ("auto_commit", "auto_review", "auto_rebase") if policy in mission},
        })
    if selected_findings and {key for mission in missions for key in mission.get("findings", [])} != selected_findings.keys():
        raise ValueError("Every selected finding needs at least one follow-up mission")
    _missions({"budget": raw["budget"], "missions": [_launch_item(mission, f"{i:032x}")
                                                   for i, mission in enumerate(missions, 1)]})
    if any(left.is_relative_to(right) or right.is_relative_to(left) for left, right in combinations(paths, 2)):
        raise ValueError("Mission checkout paths must be separate directories")
    graph = {mission["id"]: {**mission, "state": "pending"} for mission in missions}
    if any(dep not in graph for mission in missions for dep in mission["depends"]):
        raise ValueError("Prerequisites must name missions in this plan")
    for key, mission in graph.items():
        _validate_dependencies(graph, key, mission["depends"])
    BudgetLedger(tower.journal, workspace).status(raw["budget"])
    proposal = {"version": 1, "tower": tower.coordinator.id, "workspace": workspace,
                "target": target, "anchor": head, "at": state["through_seq"],
                "budget": raw["budget"], "missions": missions,
                **({"peer_messages": True} if peers else {}),
                **({"findings": selected_findings} if selected_findings else {})}
    digest = contract_digest(proposal)
    return _plan_id(tower, digest), proposal, digest


def _events(tower, identifier, *, allow_missing=False):
    if not _ID.fullmatch(identifier):
        raise ValueError("Supply a Tower plan ID")
    with tower.journal.transaction() as db:
        db.execute("BEGIN")
        record = db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND parent=? AND category=?",
                            (identifier, tower.workspace, tower.coordinator.id, _CATEGORY)).fetchone()
        if not record and allow_missing:
            return []
        if not record:
            raise ValueError("Unknown Tower plan in this repository")
        events = list(tower.journal.replay_in(db, tower.workspace, _CATEGORY, identifier))
    if (not events or events[0]["kind"] != _PUBLISHED or events[0]["body"].get("version") != 1
            or _plan_id(tower, contract_digest(events[0]["body"])) != identifier):
        raise ValueError("The Tower plan contract could not be verified")
    return events


def admit_plan(tower, path, digest):
    return admit_prepared_plan(tower, digest, lambda: preview_plan(tower, path))


def admit_prepared_plan(tower, digest, prepare, *, before_publish=None):
    if not _DIGEST.fullmatch(digest):
        raise ValueError("Use the exact digest from /tower plan FILE")
    identifier = _plan_id(tower, digest)
    with tower.coordinator.claim():
        if not _events(tower, identifier, allow_missing=True):
            _, proposal, observed = prepare()
            if observed != digest:
                raise ValueError("The Tower plan preview changed. Review /tower plan FILE again.")
            _append(tower, identifier, 0, "publish", _PUBLISHED, proposal, before_insert=before_publish)
    return plan_status(tower, identifier)


def _append(tower, identifier, at, command, kind, body, *, before_insert=None):
    return tower.journal.append(stream=identifier, workspace=tower.workspace, parent=tower.coordinator.id,
                                category=_CATEGORY, expected_tail=at, command=command, kind=kind, body=body,
                                before_insert=before_insert)


def _waves(events):
    waves = {}
    for event in events[1:]:
        body = event["body"]
        if event["kind"] == _OPENED:
            waves[body["number"]] = body.copy()
        elif event["kind"] == _BOUND:
            waves[body["number"]].update(body)
    return list(waves.values())


def _paused(events):
    return next((event["kind"] == _PAUSED for event in reversed(events)
                 if event["kind"] in {_PAUSED, _RESUMED}), False)


def set_paused(tower, identifier, paused=True):
    if not _ID.fullmatch(identifier):
        raise ValueError("Supply a Tower plan ID")
    lease = JournalWriter(tower.journal, tower.workspace, tower.coordinator.id, _CATEGORY, identifier)
    with lease.claim(wait_seconds=10):
        events = _events(tower, identifier)
        if _paused(events) != paused:
            at = events[-1]["seq"]
            _append(tower, identifier, at, f"pause:{at}", _PAUSED if paused else _RESUMED, {})
    return plan_status(tower, identifier)


def _ancestor(tower, older, newer):
    return bool(newer and _git(tower.worktrees.origin, "merge-base", "--is-ancestor", older, newer,
                               allowed=(0, 1)).returncode == 0)


def _landed(tower, assignment, progress, head, *, historical=False):
    row = progress.get(assignment)
    if row and row["state"] == "integrated":
        ref = f"refs/wairu/worktrees/{assignment}/landed/{row['digest']}"
        if (tower.worktrees._ref(ref) == row["head"] and _ancestor(tower, row["head"], head)
                and (historical or tower.worktrees._ref(f"refs/heads/wairu/assignments/{assignment}") == row["head"])):
            return {"head": row["head"], "ref": ref}
    return None


def _view(tower, identifier, events, *, historical_landings=False):
    plan = events[0]["body"]
    state, _ = tower._snapshot(include_owners=False)
    head = tower.worktrees._ref(plan["target"])
    paused = _paused(events)
    active = state["enabled"] and state["base"] == plan["target"] and _ancestor(tower, plan["anchor"], head)
    waves = _waves(events)
    rows = {mission["id"]: {**mission, "state": "waiting",
                           **({"assignment": _assignment(identifier, mission["id"])} if "path" in mission else {})}
            for mission in plan["missions"]}
    pending = None
    for wave in waves:
        batch = wave.get("batch")
        status = batch_status(tower, batch, workspace=plan["workspace"]) if batch else None
        launch, roster = status or (None, None)
        if status is None:
            pending = wave
        for ordinal, mission in enumerate(wave["missions"], 1):
            row = rows[mission]
            row.update(state="provisioning" if not batch else "queued", batch=batch, member=ordinal)
            if roster is None:
                continue
            worker = roster["members"][ordinal - 1]
            if row.get("kind") == "artifact" and worker.get("continued_as"):
                try:
                    current_batch, current_member = artifact_address(tower, row["assignment"], (batch, ordinal))
                except ValueError:
                    row["state"] = "assignment transferred"
                    continue
                _, revision = batch_status(tower, current_batch)
                worker = revision["members"][current_member - 1]
                row.update(batch=current_batch, member=current_member, revised_from=batch)
            row["state"] = worker["state"]
            if worker.get("retained_completion"):
                row["retained_completion"] = True
            if row.get("auto_rebase") and "stop_requested_at" in worker:
                row["stopped"] = True
            if commit := worker.get("auto_commit"):
                row["commit"] = commit
            if review := worker.get("auto_review"):
                row["review"] = review
            if row["state"] != "completed":
                continue
            if row.get("kind") == "survey":
                receipt = survey_report(launch, batch, worker)
                if receipt and _ancestor(tower, receipt[0]["head"], head):
                    row.update(state="survey complete", proof=receipt[0])
                else:
                    row["state"] = "report stale" if receipt else "report missing"
            else:
                row["state"] = "awaiting acceptance" if row.get("kind") == "artifact" else "awaiting review"
    progress = landing_progress(tower)
    for row in rows.values():
        assignment = row.get("assignment")
        if row["state"] in {"awaiting review", "awaiting acceptance"}:
            if proof := _landed(tower, assignment, progress, head, historical=historical_landings):
                row.update(state="landed", proof=proof)
                continue
            elif progress.get(assignment, {}).get("state") == "integrated":
                row["state"] = "landing changed"
                continue
            if row["state"] == "awaiting review" and not row.get("auto_rebase"):
                continue
            tip = tower.worktrees._ref(f"refs/heads/wairu/assignments/{assignment}")
            if tip and row["state"] == "awaiting acceptance" and (decision := changes_requested(tower, assignment, tip)):
                old_revision = row.get("revised_from") and (decision["batch"], decision["member"]) != (
                    row["batch"], row["member"],
                )
                row["state"] = "revision awaiting commit" if old_revision else "changes requested"
                continue
            if row.get("auto_rebase") and not row.get("stopped") and tip and head:
                diverged = not _ancestor(tower, head, tip) and not _ancestor(tower, tip, head)
                rebase = automatic_rebase_status(tower, assignment, _rebase_grant(identifier, row),
                                                 tip, head, diverged=diverged)
                if rebase:
                    row["rebase"] = rebase
    for row in rows.values():
        if row["state"] == "waiting":
            row["blocked_by"] = [key for key in row["depends"] if "proof" not in rows[key]]
            if not row["blocked_by"] and active and not paused:
                row["state"] = "ready"
    return {"id": identifier, "target": plan["target"], "workspace": plan["workspace"],
            "head": head, "active": active and not paused, "paused": paused, "missions": list(rows.values()),
            "waves": waves, "unfinished_wave": pending, "complete": all("proof" in row for row in rows.values()),
            **({"peer_messages": True} if plan.get("peer_messages") else {}),
            **({"findings": plan["findings"]} if "findings" in plan else {})}


def plan_status(tower, identifier):
    return _view(tower, identifier, _events(tower, identifier))


def _rebase_grant(identifier, row):
    return {"plan": identifier, "batch": row["batch"], "member": row["member"]}


def _rebase_mission(tower, identifier, mission, candidate, stop):
    lease = JournalWriter(tower.journal, tower.workspace, tower.coordinator.id, _CATEGORY, identifier)
    with lease.claim():
        view = plan_status(tower, identifier)
        row = next(row for row in view["missions"] if row["id"] == mission)
        if not view["active"] or row.get("rebase") != candidate:
            return None
        assignment = row["assignment"]
        grant = _rebase_grant(identifier, row)
        digest = candidate.get("digest")
        if digest is None:
            proposal, _ = preview_rebase(tower, assignment, automatic=grant)
            if proposal.get("automatic") != grant or (proposal["head"], proposal["onto"]) != (
                candidate["before"], candidate["onto"],
            ):
                return None
            digest = contract_digest(proposal)
        return apply_rebase(tower, assignment, digest, stop=stop, automatic=grant)


async def _advance_rebase(tower, identifier, mission, candidate):
    stop = Event()
    task = asyncio.create_task(asyncio.to_thread(_rebase_mission, tower, identifier, mission, candidate, stop))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        stop.set()
        with suppress(OSError, ValueError, sqlite3.Error):
            await task
        raise


async def _drive_rebases(tower, view, notify, errors):
    changed = False
    for row in view["missions"]:
        candidate = row.get("rebase", {})
        if candidate.get("state") not in _REBASE_CANDIDATES:
            continue
        mission = row["id"]
        key = (candidate["before"], candidate["onto"], candidate.get("digest"))
        failed_key, previous, retry_at = errors.get(mission, (None, "", 0))
        if failed_key == key and monotonic() < retry_at:
            continue
        try:
            result = await _advance_rebase(tower, view["id"], mission, candidate)
        except CoordinatorBusy:
            continue
        except (OSError, ValueError, sqlite3.Error) as exc:
            reason = str(exc)[:800]
            if (key, reason) != (failed_key, previous):
                notify(f"Tower automatic rebase for {mission} is waiting · {reason}")
            errors[mission] = (key, reason, monotonic() + 5)
        else:
            if not result:
                continue
            changed = True
            errors.pop(mission, None)
            if result["state"] == "conflict":
                notify(f"Tower automatic rebase found conflicts for {mission} · {', '.join(result['paths'])}")
            elif result["state"] == "rebased":
                action = "acceptance" if row["state"] == "awaiting acceptance" else "review"
                notify(f"Tower automatically rebased {mission} · {result['head']}. Fresh {action} required.")
    return changed


async def _watch_wave(tower, identifier, submission, config_path, notify, errors):
    launch = asyncio.create_task(launch_submission(tower, submission, config_path, notify))
    try:
        while not launch.done():
            done, _ = await asyncio.wait((launch,), timeout=0.70)
            if done:
                break
            view = await asyncio.to_thread(plan_status, tower, identifier)
            if not view["active"]:
                break
            await _drive_rebases(tower, view, notify, errors)
        return await launch
    finally:
        if not launch.done():
            launch.cancel()
            with suppress(asyncio.CancelledError):
                await launch


def finding_completion(tower, identifier, finding):
    events = _events(tower, identifier)
    plan = events[0]["body"]
    snapshot = plan.get("findings", {}).get(finding["id"])
    if (not snapshot or plan["target"] != finding["source"]["target"]
            or snapshot["report"]["source"] != finding["source"]):
        raise ValueError("Choose a Tower plan that selected this finding on its original target")
    view = _view(tower, identifier, events, historical_landings=True)
    linked = [mission for mission in view["missions"] if finding["id"] in mission.get("findings", [])]
    writers = [mission for mission in linked if mission.get("kind") != "survey"]
    if not writers:
        raise ValueError("A follow-up needs at least one linked build or artifact to resolve a finding")
    for mission in linked:
        if "proof" not in mission:
            raise ValueError(f"Follow-up mission {mission['id']} is {mission['state']}. Complete it before resolving.")
    # Tower landings fast-forward the original target. Select the linked commit that contains the rest.
    heads = {mission["proof"]["head"] for mission in writers}
    commit = next((head for head in sorted(heads) if all(_ancestor(tower, other, head) for other in heads)), None)
    if commit is None:
        raise ValueError("The linked landings do not share a final commit")
    return commit, view["head"], {
        "id": identifier, "finding_revision": snapshot["report"]["revision"], "finding_sha256": snapshot["sha256"],
        "missions": [{"id": row["id"], "kind": row.get("kind", "build"), "batch": row["batch"],
                      "member": row["member"], **({"assignment": row["assignment"]} if "assignment" in row else {}),
                      "proof": row["proof"]} for row in linked],
    }


def list_plans(tower):
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        rows = db.execute("""SELECT s.id, json_extract(e.body,'$.target') AS target,
            json_array_length(e.body,'$.missions') AS missions FROM streams s JOIN events e ON e.stream=s.id
            WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.seq=1 AND e.kind=?
            ORDER BY s.created DESC, s.id""", (tower.workspace, tower.coordinator.id, _CATEGORY, _PUBLISHED))
        return [dict(row) for row in rows]
    return []


def plan_retirement_blockers(tower, target: str, head: str | None, assignments: set[str]) -> dict[str, str]:
    """Keep plan worktrees until an exact landing satisfies their dependencies."""
    if not assignments:
        return {}
    missions = {}
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        rows = db.execute("""SELECT s.id,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind=? AND json_extract(e.body,'$.target')=?""",
                          (tower.workspace, tower.coordinator.id, _CATEGORY, _PUBLISHED, target))
        for row in rows:
            identifier, plan = row["id"], json.loads(row["body"])
            matched = {_assignment(identifier, mission["id"]): mission["id"]
                       for mission in plan["missions"] if "path" in mission}
            relevant = assignments.intersection(matched)
            if relevant and _plan_id(tower, contract_digest(plan)) != identifier:
                raise ValueError("The Tower plan contract could not be verified")
            for assignment in relevant:
                missions[assignment] = (identifier, matched[assignment])
    if not missions:
        return {}
    progress = landing_progress(tower)
    return {assignment: f"Mission {mission} in Tower plan {identifier} still needs this checkout"
            for assignment, (identifier, mission) in missions.items()
            if _landed(tower, assignment, progress, head) is None}


def plans_for_finding(tower, identifier):
    with tower.journal.transaction() as db:
        rows = db.execute("""SELECT s.id,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            JOIN json_each(e.body,'$.findings') f ON f.key=?
            WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
            ORDER BY s.created DESC,s.id DESC LIMIT 20""",
                          (identifier, tower.workspace, tower.coordinator.id, _CATEGORY, _PUBLISHED)).fetchall()
    plans = []
    for row in rows:
        plan = json.loads(row["body"])
        plans.append({"id": row["id"], "revision": plan["findings"][identifier]["report"]["revision"],
                      "missions": [mission["id"] for mission in plan["missions"] if identifier in mission.get("findings", [])]})
    return plans


def _provision(tower, mission, identifier, target, head):
    if mission.get("kind") == "survey":
        return None
    worktrees = tower.worktrees
    assignment = _assignment(identifier, mission["id"])
    with tower.journal.transaction() as db:
        existing = db.execute("SELECT category FROM streams WHERE id=? AND workspace=?",
                              (assignment, tower.workspace)).fetchone()
    if existing:
        if existing["category"] not in WORKTREE_CATEGORIES:
            raise ValueError("The planned assignment ID belongs to another operation")
        row = worktrees.show(assignment)
        if (row.get("tower_id"), row["target"], row["base"], row["path"], row["owned_paths"],
                row.get("verification_profile"), row.get("reviewer_profile")) != (
                tower.coordinator.id, target, head, mission["path"], mission["owns"],
                mission.get("verification"), mission.get("reviewers")):
            raise ValueError("The reserved worktree differs from the Tower mission")
        if row["state"] == "reserved":
            worktrees.retry(assignment)
    else:
        worktrees.create(Path(mission["path"]), target, mission["owns"],
                         verification_profile=mission.get("verification"), reviewer_profile=mission.get("reviewers"),
                         tower_id=tower.coordinator.id, reservation=(assignment, head))
    return assignment


def next_wave(tower, identifier):
    lease = JournalWriter(tower.journal, tower.workspace, tower.coordinator.id, _CATEGORY, identifier)
    with lease.claim(), tower.coordinator.claim():
        events = _events(tower, identifier)
        plan = events[0]["body"]
        if plan["workspace"] != str(Path.cwd().resolve()):
            raise ValueError(f"Run this plan from {plan['workspace']}")
        view = _view(tower, identifier, events)
        if view["paused"]:
            raise ValueError("The Tower plan is paused")
        if not view["active"]:
            raise ValueError("Enable Tower on the plan's branch at a descendant of its approved base")
        head = view["head"]
        wave, at = view["unfinished_wave"], events[-1]["seq"]
        rows = {mission["id"]: mission for mission in view["missions"]}
        if wave is None:
            ready = [key for key, row in rows.items() if row["state"] == "ready"]
            if not ready:
                return None
            dependencies = {key: rows[key]["proof"] for mission in ready for key in rows[mission]["depends"]}
            wave = {"number": len(view["waves"]) + 1, "head": head, "missions": ready,
                    "prerequisites": dependencies, "findings": FINDINGS_PROTOCOL}
            at = _append(tower, identifier, at, f"wave:{wave['number']}", _OPENED, wave)
        if head != wave["head"] or any(rows[key].get("proof") != value for key, value in wave["prerequisites"].items()):
            raise ValueError("The target or a prerequisite changed before dispatch. The reserved wave is retained.")
        missions = [_launch_item(rows[key], _provision(tower, rows[key], identifier, plan["target"], head))
                    for key in wave["missions"]]
        address = {"plan": identifier, "number": wave["number"]}
        specification = {"budget": plan["budget"], "missions": missions, "peer_messages": plan.get("peer_messages", False)}
        submission = _preview_launch(tower, specification, wave=address,
                                     findings=wave.get("findings"), survey_inputs=_survey_inputs(rows, wave),
                                     finding_inputs=_finding_inputs(plan, wave["missions"]))
        if submission.tower_plan["head"] != wave["head"]:
            raise ValueError("The target advanced before binding the Tower wave")
        if wave.get("batch") != submission.batch:
            _append(tower, identifier, at, f"bind:{wave['number']}:{submission.sha256}", _BOUND,
                    {"number": wave["number"], "batch": submission.batch, "sha256": submission.sha256})
        return submission


def require_wave_launch(db, batch, marker):
    plan = marker["tower"]
    identifier, number = plan["wave"]["plan"], plan["wave"]["number"]
    row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id
        WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=? AND e.kind=?
        AND json_extract(e.body,'$.number')=? ORDER BY e.seq DESC LIMIT 1""",
        (identifier, plan["repository"], _CATEGORY, plan["tower"], _BOUND, number)).fetchone()
    if not row or json.loads(row["body"]) != {"number": number, "batch": batch, "sha256": marker["sha256"]}:
        raise ValueError("The guarded batch differs from the admitted Tower wave")
    opened = db.execute("""SELECT e.body FROM events e WHERE e.stream=? AND e.kind=?
        AND json_extract(e.body,'$.number')=?""", (identifier, _OPENED, number)).fetchone()
    wave = json.loads(opened["body"]) if opened else None
    if not wave or wave.get("findings") != plan.get("findings"):
        raise ValueError("The guarded batch's finding grant differs from the reserved Tower wave")
    published = db.execute("SELECT body FROM events WHERE stream=? AND kind=? AND seq=1",
                           (identifier, _PUBLISHED)).fetchone()
    source_plan = json.loads(published["body"])
    if plan.get("peer_messages") != source_plan.get("peer_messages"):
        raise ValueError("The guarded batch's peer grant differs from the reviewed Tower plan")
    grants = {mission["id"]: mission.get("auto_commit", False) for mission in source_plan["missions"]
              if mission["id"] in wave["missions"]}
    if grants != {mission["id"]: mission.get("auto_commit", False) for mission in plan["missions"]}:
        raise ValueError("The automatic commit grants differ from the reviewed Tower plan")
    review_grants = {mission["id"]: {"verifier_profile_sha256": mission["verification"]["sha256"],
                                     "reviewer_profile_sha256": mission["reviewers"]["sha256"]}
                     for mission in source_plan["missions"] if mission["id"] in wave["missions"] and mission.get("auto_review")}
    if review_grants != plan.get("review_grants", {}):
        raise ValueError("The automatic review grants differ from the reviewed Tower plan")
    if _finding_inputs(source_plan, wave["missions"]) != plan.get("finding_inputs", {}):
        raise ValueError("The finding evidence differs from the reviewed Tower plan")
    if plan.get("survey_inputs") or any(pin.get("kind") == "survey" for pin in wave["prerequisites"].values()):
        source = {mission["id"]: mission for mission in source_plan["missions"]}
        if _survey_inputs(source, wave) != plan.get("survey_inputs", {}):
            raise ValueError("The survey reports differ from the reserved Tower wave")
        for pins in plan["survey_inputs"].values():
            for mission, pin in pins.items():
                report_in(db, plan["workspace"], plan["repository"], mission, pin)
    latest = db.execute("SELECT kind FROM events WHERE stream=? AND kind IN (?,?) ORDER BY seq DESC LIMIT 1",
                        (identifier, _PAUSED, _RESUMED)).fetchone()
    if latest and latest["kind"] == _PAUSED:
        raise ValueError("The Tower plan paused before its batch was admitted")


def check_wave_base(tower, plan):
    identifier, number = plan["wave"]["plan"], plan["wave"]["number"]
    events = _events(tower, identifier)
    if _paused(events):
        raise ValueError("The Tower plan is paused")
    waves = _waves(events)
    wave = next((wave for wave in waves if wave["number"] == number), None)
    if not wave:
        raise ValueError("The planned Tower wave is missing")
    head = tower.worktrees._ref(plan["base"])
    progress = landing_progress(tower)
    if head != plan["head"]:
        raise ValueError("The bound Tower wave's base or prerequisite changed before dispatch")
    with tower.journal.transaction() as db:
        db.execute("BEGIN")
        for key, expected in wave["prerequisites"].items():
            if expected.get("kind") == "survey" and _ancestor(tower, expected["head"], head):
                report_in(db, plan["workspace"], tower.workspace, key, expected)
            elif _landed(tower, _assignment(identifier, key), progress, head) != expected:
                raise ValueError("The bound Tower wave's base or prerequisite changed before dispatch")


def _survey_inputs(rows, wave):
    inputs = {}
    for key in wave["missions"]:
        reports = {dep: wave["prerequisites"][dep] for dep in rows[key]["depends"]
                   if wave["prerequisites"][dep].get("kind") == "survey"}
        if reports:
            inputs[key] = reports
    return inputs


def _finding_inputs(plan, missions):
    return {mission["id"]: {key: plan["findings"][key] for key in mission["findings"]}
            for mission in plan["missions"] if mission["id"] in missions and mission.get("findings")}


async def run_plan(tower, identifier, config_path, notify, *, watch=False):
    view = await asyncio.to_thread(plan_status, tower, identifier)
    if view["workspace"] != str(Path.cwd().resolve()):
        raise ValueError(f"Run this plan from {view['workspace']}")
    runner = uuid5(UUID(identifier), "driver").hex
    lease = JournalWriter(tower.journal, tower.workspace, tower.coordinator.id, _CATEGORY, runner)
    with lease.claim():
        if view["paused"] and not view["complete"]:
            await asyncio.to_thread(set_paused, tower, identifier, False)
        return await _run_plan(tower, identifier, config_path, notify, watch)


async def _run_plan(tower, identifier, config_path, notify, watch):
    from wairu.sessions.tower_auto_review import ACTIVE_REVIEW_STATES
    from wairu.sessions.tower_missions import _finish_missions

    last = None
    retry_blocked = True
    rebase_errors = {}
    while True:
        view = await asyncio.to_thread(plan_status, tower, identifier)
        if view["complete"] or not view["active"]:
            return view
        if await _drive_rebases(tower, view, notify, rebase_errors):
            continue
        commit_states = {"pending", "blocked", "committed"} if retry_blocked else {"pending"}
        review_states = ACTIVE_REVIEW_STATES | {"blocked"} if retry_blocked else ACTIVE_REVIEW_STATES
        pending = {}
        for row in view["missions"]:
            review = row.get("review", {})
            if "proof" not in row and (row.get("retained_completion") or row.get("commit", {}).get("state") in commit_states
                                       or (review.get("state") in review_states
                                           and (not row.get("rebase") or review.get("handoff")))):
                pending.setdefault(row["batch"], set()).add(row["member"])
        if pending:
            for batch, members in pending.items():
                await _finish_missions(tower, batch, config_path, notify, members=members, retry_blocked=retry_blocked)
            view = await asyncio.to_thread(plan_status, tower, identifier)
            if view["complete"] or not view["active"]:
                return view
        retry_blocked = False
        if view["unfinished_wave"] or any(row["state"] == "ready" for row in view["missions"]):
            try:
                submission = await asyncio.to_thread(next_wave, tower, identifier)
            except CoordinatorBusy:
                if not watch:
                    raise
                await asyncio.sleep(0.70)
                continue
            if submission is not None:
                if watch and any(row.get("auto_rebase") for row in view["missions"]):
                    await _watch_wave(tower, identifier, submission, config_path, notify, rebase_errors)
                else:
                    await launch_submission(tower, submission, config_path, notify)
                last = None
                if not watch:
                    return await asyncio.to_thread(plan_status, tower, identifier)
                continue
        if not watch:
            return view
        stamp = [(row["id"], row["state"]) for row in view["missions"]]
        if last != stamp:
            notify(f"Tower plan {identifier} is watching for ready missions")
            last = stamp
        await asyncio.sleep(0.70)
