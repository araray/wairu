"""Review and run a parallel set of Tower missions under native swarm receipts."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from wairu.sessions.journal import CoordinatorBusy, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_peers import peer_grant
from wairu.sessions.swarm_routes import MemberRoute, manifest_routes, split_route
from wairu.sessions.swarm_streams import GUARDED_PEER_EFFECTS
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
    operator_manifest,
    operator_parent,
    operator_swarm,
    read_manifest,
)
from wairu.sessions.tower import Tower, tower_configuration, tower_identity
from wairu.sessions.tower_artifacts import deliverables
from wairu.sessions.tower_findings import FINDINGS_PROTOCOL, valid_finding_selection
from wairu.sessions.tower_surveys import survey_scope, valid_report_pin

_ID = re.compile(r"[0-9a-f]{32}")
_HASH = re.compile(r"[0-9a-f]{64}")
_OBJECT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_MISSION_ID = re.compile(r"[a-z][a-z0-9-]*")


def _grant(route):
    if not isinstance(route, str) or ":" not in route:
        raise ValueError("Specify each mission's route as INSTANCE:MODEL")
    instance, model = route.split(":", 1)
    grant = f"{instance}/{model}"
    split_route(grant)
    return grant


def _peer_messages(document):
    enabled = document.get("peer_messages", False)
    if type(enabled) is not bool:
        raise ValueError("Set peer_messages to a JSON boolean")
    return enabled


def _missions(specification):
    from wairu.plugins.swarm import MAX_MEMBERS

    if (not isinstance(specification, dict) or set(specification) - {"peer_messages"} != {"budget", "missions"}
            or not isinstance(specification["budget"], str) or not _ID.fullmatch(specification["budget"])):
        raise ValueError("Supply a workspace budget ID and a missions array in the Tower manifest")
    _peer_messages(specification)
    missions = specification["missions"]
    if not isinstance(missions, list) or not 1 <= len(missions) <= MAX_MEMBERS:
        raise ValueError(f"Specify one to {MAX_MEMBERS} Tower missions")
    for mission in missions:
        if (not isinstance(mission, dict)
                or not all(isinstance(mission.get(key), str) and mission[key].strip()
                           for key in ("id", "objective", "route"))
                or not _MISSION_ID.fullmatch(mission["id"])):
            raise ValueError("Each mission needs a lowercase ID, objective, and INSTANCE:MODEL route")
        fields = {"id", "objective", "route"}
        if mission.get("kind") == "survey":
            if mission.keys() != fields | {"kind", "scope"}:
                raise ValueError("A survey needs explicit read scopes")
            survey_scope(mission["scope"])
        else:
            required = fields | {"assignment"}
            optional = {"kind", "deliverables"} if mission.get("kind") == "artifact" else set()
            if (not required <= mission.keys() or mission.keys() - required - optional - {"auto_commit", "auto_review"}
                    or not isinstance(mission["assignment"], str) or not _ID.fullmatch(mission["assignment"])):
                raise ValueError("A writable mission needs a managed worktree assignment ID")
            if type(mission.get("auto_commit", False)) is not bool:
                raise ValueError("Set auto_commit to a JSON boolean on a writable mission")
            if type(mission.get("auto_review", False)) is not bool or (mission.get("auto_review") and mission.get("kind") == "artifact"):
                raise ValueError("Set auto_review to a JSON boolean on a build mission")
            if mission.get("kind") == "artifact":
                deliverables(mission.get("deliverables", []))
        _grant(mission["route"])
        try:
            mission["objective"].encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("The Tower objective must contain valid Unicode") from exc
    assignments = [mission["assignment"] for mission in missions if "assignment" in mission]
    if len({mission["id"] for mission in missions}) != len(missions) or len(set(assignments)) != len(assignments):
        raise ValueError("Mission IDs and worktree assignments must be unique in the same launch")
    return missions


def launch_id(workspace: str, digest: str) -> str:
    return contract_digest({"tower_launch": digest, "parent": operator_parent(workspace)})[:32]


def _submission(plan):
    digest = contract_digest(plan)
    return OperatorSubmission(launch_id(plan["workspace"], digest), digest, plan)


def preview_launch(tower: Tower, path: Path) -> OperatorSubmission:
    specification = read_manifest(path, "Tower")
    return _preview_launch(tower, specification)


def _preview_launch(tower, specification, *, wave=None, findings=FINDINGS_PROTOCOL, survey_inputs=None,
                    finding_inputs=None):
    from wairu.sessions.tower_reviews import review_profile_pins

    missions = _missions(specification)
    state, members = tower._snapshot()
    if not state["enabled"]:
        raise ValueError("Enable Tower with /tower on before launching missions")
    base, head = tower.worktrees.target_branch(state["base"])
    workspace = str(Path.cwd().resolve())
    budget = specification["budget"]
    BudgetLedger(tower.journal, workspace).status(budget)
    worktrees, review_grants = [], {}
    for mission in missions:
        if mission.get("kind") == "survey":
            worktrees.append(None)
            continue
        assignment = mission["assignment"]
        if assignment not in members:
            raise ValueError(f"Mission {mission['id']} requires a Tower assignment. Enroll it with /tower enroll.")
        if members[assignment] is not None:
            raise ValueError(f"Mission {mission['id']} already has a swarm writer")
        try:
            binding = tower.worktrees.bind_worker(assignment, target=(base, head))
            if mission.get("kind") == "artifact":
                if tower.worktrees.reviewer_profile(assignment):
                    raise ValueError("Use an artifact assignment without a pinned council policy")
                deliverables(mission.get("deliverables", []), binding["owned_paths"])
            if mission.get("auto_review"):
                reserved = tower.worktrees._events(assignment)[0]["body"]
                review_grants[mission["id"]] = review_profile_pins(
                    reserved.get("verification_profile"), reserved.get("reviewer_profile"), workspace,
                )
            worktrees.append(binding)
        except ValueError as exc:
            raise ValueError(f"Mission {mission['id']}. {exc}") from exc
    return _submission({
        "version": 2 if wave else 1, "tower": tower.coordinator.id, "repository": tower.workspace,
        "workspace": workspace, "at": state["through_seq"], "base": base, "head": head,
        "budget": budget, "missions": missions, "worktrees": worktrees,
        **({"peer_messages": True} if _peer_messages(specification) else {}),
        **({"findings": findings} if findings is not None else {}),
        **({"wave": wave} if wave else {}),
        **({"survey_inputs": survey_inputs} if survey_inputs else {}),
        **({"finding_inputs": finding_inputs} if finding_inputs else {}),
        **({"review_grants": review_grants} if review_grants else {}),
    })


def _arguments(plan):
    missions = plan["missions"]
    peers = (", ".join(f"{ordinal}: {mission['id']}" for ordinal, mission in enumerate(missions, 1))
             if plan.get("peer_messages") and len(missions) > 1 else None)
    items = []
    for mission in missions:
        prompt = f"Mission {mission['id']}\n\n{mission['objective']}"
        if mission.get("kind") == "survey":
            prompt += ("\n\nThis is a read-only survey of a pinned Git commit. Use tower_survey_list and "
                       "tower_survey_read to examine the approved scope. Deliver a concise report with paths and "
                       "line numbers, and label any remaining uncertainties. Finish with GOAL_COMPLETE.")
        elif mission.get("kind") == "artifact":
            prompt += ("\n\nProduce the finished deliverables within the assignment's writable scope. "
                       "List the changed files in the final report. The operator will inspect the committed result.")
            if key_files := mission.get("deliverables"):
                prompt += "\nKey deliverables: " + ", ".join(key_files)
        if mission["id"] in plan.get("survey_inputs", {}):
            prompt += "\n\nUse tower_survey_reports to inspect the completed survey prerequisites."
        if mission["id"] in plan.get("finding_inputs", {}):
            prompt += "\n\nUse tower_plan_findings to inspect the findings linked to this mission."
        if peers:
            prompt += f"\n\nTower peer roster (member: mission): {peers}. Share observations within your mission scope."
        items.append(prompt)
    worktrees = [mission.get("assignment") for mission in missions]
    return {
        "description": "Tower missions",
        "prompt_template": "{{item}}",
        "items": items,
        "member_models": [_grant(mission["route"]) for mission in missions],
        **({"member_worktrees": worktrees} if any(worktrees) else {}),
    }


def validate_launch(opened, workspace, marker):
    """Validate the binding both at native swarm admission and on an offline read."""
    plan = marker.get("tower")
    fields = {"version", "tower", "repository", "workspace", "at", "base", "head", "budget", "missions", "worktrees"}
    if (set(marker) != {"version", "sha256", "tower"} or type(marker["version"]) is not int
            or not isinstance(plan, dict) or type(plan.get("version")) is not int or plan["version"] not in (1, 2)
            or set(plan) - {"findings", "survey_inputs", "finding_inputs", "peer_messages", "artifact_revision", "review_grants"} != (
                fields | {"wave"} if plan["version"] == 2 else fields
            )
            or ("findings" in plan and (type(plan["findings"]) is not int or plan["findings"] != FINDINGS_PROTOCOL))
            or ("peer_messages" in plan and plan["peer_messages"] is not True)
            or plan["workspace"] != workspace or not Path(workspace).is_absolute()
            or not isinstance(plan["repository"], str) or not Path(plan["repository"]).is_absolute()
            or plan["tower"] != tower_identity(plan["repository"])
            or type(plan["at"]) is not int or plan["at"] < 1
            or not isinstance(plan["base"], str) or not plan["base"].startswith("refs/heads/")
            or not isinstance(plan["head"], str) or not _OBJECT.fullmatch(plan["head"])
            or marker["sha256"] != contract_digest(plan)):
        raise ValueError("Invalid Tower launch record")
    if plan["version"] == 2:
        wave = plan["wave"]
        if (not isinstance(wave, dict) or set(wave) != {"plan", "number"}
                or not isinstance(wave["plan"], str) or not _ID.fullmatch(wave["plan"])
                or type(wave["number"]) is not int or wave["number"] < 1):
            raise ValueError("Invalid Tower wave address")
    missions = _missions({key: plan[key] for key in ("budget", "missions")})
    grants = plan.get("review_grants", {})
    if (not isinstance(grants, dict) or grants.keys() != {mission["id"] for mission in missions if mission.get("auto_review")}
            or any(not isinstance(pins, dict) or pins.keys() != {"verifier_profile_sha256", "reviewer_profile_sha256"}
                   or any(not isinstance(value, str) or not _HASH.fullmatch(value) for value in pins.values())
                   for pins in grants.values())):
        raise ValueError("Invalid automatic Tower review grants")
    revision = "artifact_revision" in plan
    if "finding_inputs" in plan:
        selected = plan["finding_inputs"]
        if (not (plan.get("wave") or revision) or not isinstance(selected, dict) or not selected
                or selected.keys() - {mission["id"] for mission in missions}
                or any(not valid_finding_selection(items, plan["repository"], plan["base"]) for items in selected.values())):
            raise ValueError("Invalid Tower plan findings")
    if "survey_inputs" in plan:
        inputs = plan["survey_inputs"]
        if (not (plan.get("wave") or revision) or not isinstance(inputs, dict) or not inputs
                or inputs.keys() - {mission["id"] for mission in missions}
                or any(not isinstance(pins, dict) or not pins
                       or any(not _MISSION_ID.fullmatch(key) or not valid_report_pin(pin) for key, pin in pins.items())
                       for pins in inputs.values())):
            raise ValueError("Invalid Tower survey prerequisites")
    peers = peer_grant(range(1, len(missions) + 1)) if plan.get("peer_messages") and len(missions) > 1 else None
    if (opened.get("peer_messages") != peers or opened.get("guarded_peer_effects") != (GUARDED_PEER_EFFECTS if peers else None)
            or (peers and opened.get("steering") != 1)):
        raise ValueError("The native peer grant differs from the reviewed Tower launch")
    if (opened.get("session_id") != operator_parent(workspace) or opened.get("budget_id") != plan["budget"]
            or not opened.get("worker_transport") or opened.get("member_control") != 1
            or ("continuations" in opened) != revision
            or any(field in opened for field in (
                "parent_effect", "fork", "peer_group", "task_board", "wake_request",
                "nested_reviewers", "worker_preset", "worker_checkpoint",
            ))):
        raise ValueError("Tower requires a native guarded swarm with independent worktree grants")
    args = _arguments(plan)
    routes = manifest_routes(opened)
    if (any(opened.get(key) != args[key] for key in ("description", "prompt_template"))
            or (not revision and opened.get("items") != args["items"])
            or not all(isinstance(route, MemberRoute) and route.destination_revision for route in routes)
            or [route.grant for route in routes] != args["member_models"]):
        raise ValueError("The swarm objectives or provider routes differ from the reviewed Tower plan")
    from wairu.sessions.swarm_worktrees import member_worktrees

    bindings = member_worktrees(opened) or [None] * len(missions)
    if (bindings != plan["worktrees"]
            or [binding and binding["assignment"] for binding in bindings] != [mission.get("assignment") for mission in missions]
            or any(binding and (binding["common"] != plan["repository"] or (not revision and binding["base"] != plan["head"]))
                   for binding in bindings)):
        raise ValueError("The writable roster differs from the reviewed Tower assignments")
    if revision:
        from wairu.sessions.tower_artifact_revision import validate_revision_launch

        validate_revision_launch(opened, plan)


def require_launch_admission(db, batch, marker):
    from wairu.sessions.tower_reviews import review_profile_pins

    plan = marker["tower"]
    if batch != launch_id(plan["workspace"], marker["sha256"]):
        raise ValueError("The Tower launch does not match its reviewed batch ID")
    state, members = tower_configuration(db, plan["repository"], plan["tower"])
    if not state["enabled"] or (state["base"], state["through_seq"]) != (plan["base"], plan["at"]):
        raise ValueError("Tower changed after the review. Preview the launch again.")
    if plan.get("wave"):
        from wairu.sessions.tower_plans import require_wave_launch

        require_wave_launch(db, batch, marker)
    if plan.get("artifact_revision"):
        from wairu.sessions.tower_artifact_revision import require_revision_admission

        require_revision_admission(db, batch, marker)
    for mission in plan["missions"]:
        if mission.get("kind") == "survey":
            continue
        assignment = mission["assignment"]
        if assignment not in members:
            raise ValueError("The reviewed roster includes an unenrolled Tower assignment")
        row = db.execute("""SELECT e.body FROM events e
            JOIN streams s ON s.id=e.stream WHERE s.workspace=? AND e.stream=? AND e.seq=1
            AND e.kind='worktree.reserved'""", (plan["repository"], assignment)).fetchone()
        reserved = json.loads(row["body"]) if row else {}
        if reserved.get("target") != plan["base"]:
            raise ValueError("A reviewed Tower assignment targets a different branch")
        if mission.get("auto_review") and plan["review_grants"][mission["id"]] != review_profile_pins(
            reserved.get("verification_profile"), reserved.get("reviewer_profile"), plan["workspace"],
        ):
            raise ValueError("The assignment profiles differ from the reviewed Tower grant")
        if mission.get("kind") == "artifact":
            if reserved.get("reviewer_profile"):
                raise ValueError("The artifact assignment has a pinned council policy")
            deliverables(mission.get("deliverables", []), reserved["owned_paths"])


def launch_workspace_in(db, tower, batch):
    if not _ID.fullmatch(batch):
        raise ValueError("Supply a Tower batch ID")
    row = db.execute("""SELECT s.workspace FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.id=? AND s.category='swarm' AND e.kind='batch.opened'
        AND json_extract(e.body,'$.operator_submission.tower.repository')=?""", (batch, tower.workspace)).fetchone()
    if not row:
        raise ValueError("Unknown Tower batch in this repository")
    return row["workspace"]


def launch_record(tower, batch):
    with tower.journal.transaction() as db:
        workspace = launch_workspace_in(db, tower, batch)
    return operator_manifest(tower.journal, workspace, batch)["operator_submission"]["tower"]


def batch_status(tower, batch, *, workspace=None):
    """Read a batch, allowing a planned wave in its known workspace to be unopened."""
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.tower_auto_commit import attach_commit_states
    from wairu.sessions.tower_auto_review import attach_review_states

    if workspace is None:
        plan = launch_record(tower, batch)
    else:
        opening = operator_manifest(tower.journal, workspace, batch)
        if opening is None:
            return None
        plan = opening["operator_submission"].get("tower")
        if not plan or plan["repository"] != tower.workspace:
            raise ValueError("Unknown Tower batch in this repository")
    roster = read_swarm(tower.journal, plan["workspace"], batch)
    attach_commit_states(tower, plan, roster)
    attach_review_states(tower, plan, roster)
    return plan, roster


async def _finish_commits(tower, batch, report=None, *, members=None, retry_blocked=False):
    from wairu.sessions.tower_auto_commit import publish_automatically

    if report is None:
        report = await asyncio.to_thread(batch_status, tower, batch)
    states = {"pending", "blocked"} if retry_blocked else {"pending"}
    selected = [row for row in report[1]["members"] if row.get("auto_commit")
                and (members is None or row["ordinal"] in members)]
    pending = [row["ordinal"] for row in selected if row["auto_commit"]["state"] in states]
    for member in pending:
        await publish_automatically(tower, batch, member)
    if pending:
        report = await asyncio.to_thread(batch_status, tower, batch)
    return report


async def _finish_missions(tower, batch, config_path, notify, report=None, *, members=None, retry_blocked=False):
    from wairu.sessions.tower_auto_review import ACTIVE_REVIEW_STATES, run_automatic_review

    if report is None:
        report = await asyncio.to_thread(batch_status, tower, batch)
    report = await _recover_mission_results(tower, *report)
    plan, roster = await _finish_commits(tower, batch, report, members=members, retry_blocked=retry_blocked)
    selected = [row for row in roster["members"] if (row.get("auto_commit") or row.get("auto_review"))
                and (members is None or row["ordinal"] in members)]
    active = ACTIVE_REVIEW_STATES | {"blocked"} if retry_blocked else ACTIVE_REVIEW_STATES
    reviews = [row["ordinal"] for row in selected if row.get("auto_review", {}).get("state") in active]
    if reviews:
        async with asyncio.TaskGroup() as jobs:
            for member in reviews:
                jobs.create_task(run_automatic_review(tower, batch, member, config_path, notify, retry_blocked=retry_blocked))
        return await asyncio.to_thread(batch_status, tower, batch)
    return plan, roster


def _can_close_completed(roster):
    return all(
        row.get("retained_completion") or (
            row["state"] == "completed" and "stop_requested_at" not in row and not row["result"].get("recovery_state")
        )
        for row in roster["members"]
    )


async def _recover_mission_results(tower, plan, roster):
    """Publish saved workers under the original batch lease before Tower follow-up actions."""
    from wairu.sessions.swarm_offline_settlement import commit_offline_swarm_settlement
    from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm

    if roster["state"] != "open" or "dispatch_paused_at" in roster or not (
        any(row.get("retained_completion") for row in roster["members"]) or _can_close_completed(roster)
    ):
        return plan, roster
    receipt = SwarmReceipts(tower.journal, plan["workspace"], roster["session_id"], roster["batch_id"])
    try:
        with receipt.claim():
            current = await asyncio.to_thread(read_swarm, tower.journal, receipt.workspace, receipt.id)
            if current["generation"] != roster["generation"]:
                raise ValueError(f"Stale generation {roster['generation']}. This Tower batch is on generation {current['generation']}")
            if current["state"] == "open" and "dispatch_paused_at" not in current:
                saved = [row for row in current["members"] if row.get("retained_completion")]
                state = "completed" if _can_close_completed(current) else "open"
                if saved or state == "completed":
                    receipt.generation, receipt.tail = current["generation"], current["through_seq"]
                    await tower.journal.run_write(commit_offline_swarm_settlement, receipt, state, saved, tower_plan=plan)
    except CoordinatorBusy:
        return plan, roster
    return await asyncio.to_thread(batch_status, tower, receipt.id)


async def launch(tower, path, digest, config_path, notify=None):
    if not _HASH.fullmatch(digest):
        raise ValueError("Use the exact digest from /tower launch FILE")
    workspace = str(Path.cwd().resolve())
    batch = launch_id(workspace, digest)
    specification = await asyncio.to_thread(read_manifest, path, "Tower")
    missions = _missions(specification)
    existing = await asyncio.to_thread(operator_manifest, tower.journal, workspace, batch)
    if existing is not None:
        plan = existing["operator_submission"].get("tower") or {}
        if (plan.get("repository"), plan.get("missions"), plan.get("budget"), plan.get("peer_messages", False)) != (
            tower.workspace, missions, specification["budget"], _peer_messages(specification),
        ):
            raise ValueError("The manifest differs from the original Tower launch")
        return await _finish_missions(tower, batch, config_path, notify, retry_blocked=True)
    submission = await asyncio.to_thread(_preview_launch, tower, specification)
    if submission.sha256 != digest:
        raise ValueError("The Tower launch preview changed. Review /tower launch FILE again.")
    return await launch_submission(tower, submission, config_path, notify)


async def launch_submission(tower, submission, config_path, notify=None):
    plan = submission.tower_plan
    batch = submission.batch
    if await asyncio.to_thread(operator_manifest, tower.journal, plan["workspace"], batch, submission=submission):
        return await _finish_missions(tower, batch, config_path, notify, retry_blocked=True)
    if plan.get("wave"):
        from wairu.sessions.tower_plans import check_wave_base

        await asyncio.to_thread(check_wave_base, tower, plan)
    if revision := plan.get("artifact_revision"):
        from wairu.sessions.tower_artifact_revision import arguments

        args = arguments(revision)
    else:
        args = _arguments(plan)
    if notify is not None:
        notify(f"Starting Tower batch {batch}")

    async def dispatch(swarm, completed):
        return await swarm.run(**args, _operator_submission=submission, _tower_completed=completed)

    result = await _coordinate(tower, plan, config_path, dispatch, notify)
    if "batch_id" not in result:
        raise ValueError(result.get("error", "Tower mission admission was refused"))
    return await _finish_missions(tower, batch, config_path, notify)


async def resume(tower, batch, generation, members, retry_unknown, config_path, notify=None):
    from wairu.sessions.swarm_retry import retry_candidate, select_retry_members

    plan, roster = await asyncio.to_thread(batch_status, tower, batch)
    if plan["workspace"] != str(Path.cwd().resolve()):
        raise ValueError(f"Resume this Tower launch from {plan['workspace']}")
    if roster["generation"] != generation:
        raise ValueError(f"Stale generation {generation}. This Tower batch is on generation {roster['generation']}")
    if members is not None and (len(set(members)) != len(members)
                                or any(type(member) is not int or not 1 <= member <= len(roster["members"]) for member in members)):
        raise ValueError("Select each existing Tower member ordinal at most once")
    plan, roster = await _recover_mission_results(tower, plan, roster)
    if any(row.get("retained_completion") for row in roster["members"]):
        if "dispatch_paused_at" in roster:
            raise ValueError(f"Dispatch is paused. Use /swarm continue {batch} --generation {generation} before recovery.")
        raise ValueError("Another Tower coordinator is publishing saved results. Inspect the batch before resuming.")
    settled = {row["ordinal"] for row in roster["members"] if row["state"] == "completed"
               and (members is None or row["ordinal"] in members)}
    if settled:
        remaining = None if members is None else [member for member in members if member not in settled]
        if remaining:
            select_retry_members(roster, remaining, retry_unknown)
        recovered = await _finish_missions(tower, batch, config_path, notify, (plan, roster), members=settled, retry_blocked=True)
        if remaining == [] or (remaining is None and not any(retry_candidate(row) for row in recovered[1]["members"])):
            return recovered
        members = remaining
        plan, roster = recovered
    if "dispatch_paused_at" in roster:
        raise ValueError(f"Dispatch is paused. Use /swarm continue {batch} --generation {generation} before recovery.")
    if notify is not None:
        notify(f"Resuming Tower batch {batch}")

    async def recover(swarm, completed):
        return await swarm.resume(batch, generation=generation, members=members, retry_unknown=retry_unknown,
                                  _tower_completed=completed)

    result = await _coordinate(tower, plan, config_path, recover, notify)
    if "batch_id" not in result:
        raise ValueError(result.get("error", "Tower mission recovery was refused"))
    return await _finish_missions(tower, batch, config_path, notify, members=members)


async def _coordinate(tower, plan, config_path, action, notify):
    from llmcore.exceptions import LLMCoreError

    from wairu.cli.main import _load_toml_config
    from wairu.sessions.goal_runner import goal_model_client
    from wairu.sessions.tower_auto_review import run_automatic_review

    args = _arguments(plan)
    instance, model = split_route(args["member_models"][0])
    config = await asyncio.to_thread(_load_toml_config, config_path)
    try:
        async with goal_model_client(config_path, instance, model) as client:
            swarm = await operator_swarm(
                client, tower.journal, plan["workspace"], config, None, routes=args["member_models"],
                budget=plan["budget"], roles=None,
                worktrees=[key for key in args.get("member_worktrees", []) if key],
                tower_survey_only="member_worktrees" not in args,
                allow_peers=plan.get("peer_messages", False),
            )
            if not plan.get("review_grants"):
                return await action(swarm, None)
            async with asyncio.TaskGroup() as jobs:
                def completed(batch, member):
                    jobs.create_task(run_automatic_review(tower, batch, member, config_path, notify))

                return await action(swarm, completed)
    except LLMCoreError as exc:
        raise ValueError("The Tower worker model client could not be initialized or recovered") from exc
