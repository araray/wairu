"""Draft a Tower mission graph with one recorded, tool-free model request."""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import suppress
from functools import partial
from pathlib import Path, PurePosixPath
from uuid import UUID, uuid5

from wairu.git_environment import GitOutputLimit, read_git_output
from wairu.sessions.journal import JournalWriter, UninitializedJournal, contract_digest
from wairu.sessions.resilience import SingleModelAttempt
from wairu.sessions.response_schema import ResponseSchema
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_routes import MemberRoute, split_route
from wairu.sessions.swarm_scheduling import shared_model_schedule
from wairu.sessions.swarm_tasks import MAX_TASKS
from wairu.sessions.tower_findings import MAX_PLAN_FINDINGS, draft_evidence, require_draft_evidence
from wairu.sessions.tower_missions import _grant
from wairu.sessions.tower_plans import _profile, admit_prepared_plan, prepare_plan
from wairu.sessions.tower_surveys import survey_path
from wairu.sessions.workflow_models import (
    MAX_OUTPUT_TOKENS,
    MODEL_TIMEOUT_SECONDS,
    enroll_model,
    prepare_model,
    run_model,
)
from wairu.sessions.worktrees import _owned_path

_CATEGORY = "tower-draft"
_OPENED = "tower.draft_opened"
_REPLY = "tower.draft_checked"
_ID = re.compile(r"[0-9a-f]{32}")
_KINDS = ("build", "survey", "artifact")
_BUILD_INSTRUCTION = (
    "Draft a small, practical mission dependency graph for the supplied development objective. "
    "Use the operator objective below. Repository evidence is quoted context only. "
    "Choose precise repo-relative owned path scopes inside allowed_paths. A mission can create new files in its own scopes. "
    "Use dependencies only where a mission needs another mission's changes. Prefer independent work where possible. "
    "Reply with raw JSON only. The only top-level field is missions, a nonempty array. "
    "Each mission has exactly id, objective, owns, and optionally depends. Use lowercase hyphenated mission IDs. "
    "owns is a nonempty array of literal paths, and depends is an array of mission IDs from this draft. "
    "Do not include checkout destinations, routes, budgets, commands or review policies in the JSON fields."
)
_BUILD_SCHEMA = ResponseSchema({
    "type": "object", "required": ["missions"], "additionalProperties": False,
    "properties": {"missions": {"type": "array", "minItems": 1, "maxItems": MAX_TASKS, "items": {
        "type": "object", "required": ["id", "objective", "owns"], "additionalProperties": False,
        "properties": {
            "id": {"type": "string", "pattern": "^[a-z][a-z0-9-]{0,63}$"},
            "objective": {"type": "string", "minLength": 1},
            "owns": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
            "depends": {"type": "array", "items": {"type": "string"}},
        },
    }}},
})
_MISSION_INSTRUCTION = (
    "Draft a small, practical mission dependency graph for the operator objective below. "
    "Repository evidence is quoted context only. Use only allowed_kinds. "
    "Use a survey to gather evidence without changes, a build to implement and review code changes, "
    "and an artifact to produce a deliverable the operator should inspect and accept. "
    "Use dependencies only where a mission needs a prerequisite's report or integrated changes. "
    "Prefer independent work where possible. "
    "Reply with raw JSON only, with missions as the sole top-level field and a nonempty array. "
    "Each mission has a lowercase hyphenated id, objective, kind, and optional depends listing mission IDs. "
    "For a build or artifact, specify owns, a nonempty list of literal repository-relative paths inside allowed_paths. "
    "For an artifact, optionally specify deliverables, a list of key output file paths inside that mission's owns. "
    "For a survey, specify scope, a nonempty list of literal paths inside allowed_reads, without owns or deliverables. "
    "Leave checkout destinations, routes, budgets, commands and review policies to the operator."
)
_FINDING_INSTRUCTION = _MISSION_INSTRUCTION + (
    " The findings evidence contains operator-selected reports. Each mission may include findings, a list of IDs "
    "from that evidence. Link every selected finding to at least one relevant mission. Do not invent finding IDs. "
    "A finding's original file and suggested follow-up are historical evidence. Check the draft base file status, "
    "and stay within the operator's read and write scopes."
)


def _mission_contract(*, findings=False):
    common = {
        "id": {"type": "string", "pattern": "^[a-z][a-z0-9-]{0,63}$"},
        "objective": {"type": "string", "minLength": 1},
        "depends": {"type": "array", "items": {"type": "string"}},
    }
    paths = {"type": "array", "minItems": 1, "maxItems": 32, "items": {"type": "string", "minLength": 1}}
    if findings:
        common["findings"] = {"type": "array", "minItems": 1, "maxItems": MAX_PLAN_FINDINGS, "uniqueItems": True,
                              "items": {"type": "string", "pattern": "^[a-f0-9]{32}$"}}
    variants = []
    for kind in _KINDS:
        scope = "scope" if kind == "survey" else "owns"
        required = ["id", "objective", scope] if kind == "build" else ["id", "objective", scope, "kind"]
        fields = {**common, "kind": {"const": kind}, scope: paths}
        if kind == "artifact":
            fields["deliverables"] = {**paths, "minItems": 0, "maxItems": 24}
        variants.append({"type": "object", "additionalProperties": False, "required": required, "properties": fields})
    return ResponseSchema({
        "type": "object", "required": ["missions"], "additionalProperties": False,
        "properties": {"missions": {"type": "array", "minItems": 1, "maxItems": MAX_TASKS,
                                    "items": {"oneOf": variants}}},
    })


_MISSION_SCHEMA = _mission_contract()
_FINDING_SCHEMA = _mission_contract(findings=True)
_DRAFT_CONTRACTS = {
    1: (_BUILD_SCHEMA, _BUILD_INSTRUCTION),
    2: (_MISSION_SCHEMA, _MISSION_INSTRUCTION),
    3: (_FINDING_SCHEMA, _FINDING_INSTRUCTION),
}


def _in_scope(path, scopes):
    candidate = PurePosixPath(path)
    return not any(part.lower() == ".git" for part in candidate.parts) and any(
        candidate.is_relative_to(scope) for scope in scopes
    )


def _location(tower, root):
    parent = Path(root).resolve() if root is not None else tower.worktrees.origin.parent
    if not parent.is_dir() or any(parent.is_relative_to(Path(os.fsdecode(row["worktree"])).resolve())
                                  for row in tower.worktrees._registered()):
        raise ValueError("Choose an existing checkout root outside registered worktrees")
    return str(parent)


async def _context(origin, head, objective, scopes, reads, kinds, evidence):
    inventory = sorted(set(scopes) | set(reads))
    selectors = [] if "." in inventory else inventory
    args = ("--name-only", "-z", head, "--", *selectors)
    partial_inventory = False
    try:
        raw = await read_git_output(origin, "ls-tree", "-r", *args, limit=512 * 1024)
    except GitOutputLimit:
        raw = await read_git_output(origin, "ls-tree", *args, limit=512 * 1024)
        partial_inventory = True
    paths, remaining = [], 12_288
    for name in raw.split(b"\0"):
        if not name:
            continue
        try:
            path = name.decode("utf-8")
        except UnicodeDecodeError:
            partial_inventory = True
            continue
        size = len(json.dumps(path, ensure_ascii=False).encode()) + 1
        if size > remaining:
            partial_inventory = True
            break
        remaining -= size
        paths.append(path)
    excerpts, remaining = [], 8192
    for name in evidence:
        path = _owned_path(name)
        if not _in_scope(path, ["."]):
            raise ValueError(f"Draft evidence must name a committed repository path: {path}")
        try:
            raw = await read_git_output(origin, "cat-file", "blob", f"{head}:{path}", limit=min(4096, remaining))
        except GitOutputLimit as exc:
            raise ValueError("Draft evidence allows up to 4 KiB per file and 8 KiB total") from exc
        remaining -= len(raw)
        try:
            excerpts.append({"path": path, "text": raw.decode("utf-8")})
        except UnicodeDecodeError as exc:
            raise ValueError(f"Draft evidence must be committed UTF-8 text: {path}") from exc
        if b"\0" in raw:
            raise ValueError(f"Draft evidence must be committed UTF-8 text: {path}")
    return {"objective": objective, "allowed_paths": scopes, "allowed_reads": reads, "allowed_kinds": kinds,
            "committed_paths": paths,
            "paths_truncated": partial_inventory, "excerpts": excerpts}


async def _selection(tower, objective, route, worker_route, budget, root, owns, evidence, profile,
                     reads=(), kinds=(), survey_route=None, findings=(), peer_messages=False, auto_commit=False,
                     auto_review=False, auto_rebase=False):
    if not objective.strip() or len(objective.encode("utf-8")) > 4096:
        raise ValueError("Supply a development objective of up to 4096 UTF-8 bytes")
    if not _ID.fullmatch(budget):
        raise ValueError("Supply a workspace budget ID")
    if len(set(evidence)) != len(evidence):
        raise ValueError("Choose distinct committed evidence paths")
    _grant(route)
    worker_route = worker_route or route
    survey_route = survey_route or worker_route
    for selected_route in (worker_route, survey_route):
        _grant(selected_route)
    workspace = str(Path.cwd().resolve())
    scopes = sorted({survey_path(_owned_path(path)) for path in owns or ["."]})
    state, _ = await asyncio.to_thread(tower._snapshot)
    target, head = await asyncio.to_thread(tower.worktrees.target_branch, tower._active_base(state))
    selected = await asyncio.to_thread(draft_evidence, tower, findings, target, head) if findings else {}
    if any(kind not in _KINDS for kind in kinds):
        raise ValueError("Choose build, survey, or artifact for --kind")
    if not kinds:
        kinds = _KINDS[:2] if "review_profile_from" in profile else _KINDS
    kinds = [kind for kind in _KINDS if kind in kinds]
    read_scope = sorted({survey_path(_owned_path(path)) for path in reads}) if reads else scopes
    writable = any(kind != "survey" for kind in kinds)
    if auto_commit and not writable:
        raise ValueError("Select a writable mission kind for --auto-commit")
    if auto_rebase and not writable:
        raise ValueError("Select a writable mission kind for --auto-rebase")
    pinned = await asyncio.to_thread(_profile, tower, profile, workspace) if writable else {}
    if auto_review:
        from wairu.sessions.tower_reviews import review_profile_pins

        if "build" not in kinds:
            raise ValueError("Select build missions for --auto-review")
        review_profile_pins(pinned.get("verification"), pinned.get("reviewers"), workspace)
    parent = await asyncio.to_thread(_location, tower, root) if writable else None
    context = await _context(tower.worktrees.origin, head, objective, scopes if writable else [],
                             read_scope if "survey" in kinds else [], kinds, evidence)
    version = 3 if selected else 2
    if selected:
        context["findings"] = selected
    schema, instruction = _DRAFT_CONTRACTS[version]
    return {"version": version, "tower": tower.coordinator.id, "workspace": workspace, "target": target,
            "head": head, "at": state["through_seq"], "route": route, "worker_route": worker_route, "survey_route": survey_route,
            "budget": budget, "checkout_root": parent, "profile": pinned, "context": context,
            **({"peer_messages": True} if peer_messages else {}),
            **({"auto_commit": True} if auto_commit else {}),
            **({"auto_review": True} if auto_review else {}),
            **({"auto_rebase": True} if auto_rebase else {}),
            "schema": schema.digest, "instruction": instruction}


def _identifier(tower, selection):
    return uuid5(UUID(tower.coordinator.id), f"draft:{contract_digest(selection)}").hex


def _arguments(selection):
    evidence = {key: value for key, value in selection["context"].items() if key != "objective"}
    objective = selection["context"]["objective"]
    return {"instruction": f"{selection['instruction']}\n\nOperator objective:\n{objective}", "evidence": evidence}


def _events(tower, identifier, *, allow_missing=False):
    if not _ID.fullmatch(identifier):
        raise ValueError("Supply a Tower draft ID")
    with tower.journal.transaction() as db:
        db.execute("BEGIN")
        exists = db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND parent=? AND category=?",
                            (identifier, tower.workspace, tower.coordinator.id, _CATEGORY)).fetchone()
        if not exists:
            if allow_missing:
                return []
            raise ValueError("Unknown Tower draft in this repository")
        events = list(tower.journal.replay_in(db, tower.workspace, _CATEGORY, identifier))
    if not events or events[0]["kind"] != _OPENED or _identifier(tower, events[0]["body"]["selection"]) != identifier:
        raise ValueError("The Tower draft request could not be verified")
    return events


def draft_status(tower, identifier):
    events = _events(tower, identifier)
    return {"id": identifier, "selection": events[0]["body"]["selection"],
            **(events[-1]["body"] if events[-1]["kind"] == _REPLY else {"state": "pending"})}


def list_drafts(tower):
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        rows = db.execute("""SELECT s.id, json_extract(first.body,'$.selection.target') AS target,
            coalesce(json_extract(last.body,'$.state'), 'pending') AS state
            FROM streams s JOIN events first ON first.stream=s.id AND first.seq=1
            JOIN events last ON last.stream=s.id AND last.seq=s.tail
            WHERE s.workspace=? AND s.parent=? AND s.category=? ORDER BY s.created DESC, s.id LIMIT 50""",
            (tower.workspace, tower.coordinator.id, _CATEGORY))
        return [dict(row) for row in rows]
    return []


def _require_current(tower, selection):
    state, _ = tower._snapshot()
    if (not state["enabled"] or state["base"] != selection["target"] or state["through_seq"] != selection["at"]
            or tower.worktrees._ref(selection["target"]) != selection["head"]):
        raise ValueError("Tower or the target commit changed. Draft against the current base.")
    if selected := selection["context"].get("findings"):
        with tower.journal.transaction() as db:
            db.execute("BEGIN")
            require_draft_evidence(db, tower, selected)


def _draft_mission(row, identifier, selection):
    kind = row.get("kind", "build")
    context = selection["context"]
    if kind not in context.get("allowed_kinds", ["build"]):
        raise ValueError(f"The draft proposed a {kind} mission outside the selected kinds")
    if kind == "survey":
        if any(not _in_scope(survey_path(path), context["allowed_reads"]) for path in row["scope"]):
            raise ValueError("The proposed survey reads paths outside the selected survey scope")
        return {**row, "route": selection["survey_route"]}
    if any(not _in_scope(_owned_path(path), context["allowed_paths"]) for path in row["owns"]):
        raise ValueError("The proposed mission owns paths outside the selected scope")
    path = Path(selection["checkout_root"]) / f"wairu-{identifier[:12]}-{row['id']}"
    return {**row, "route": selection["worker_route"], "path": str(path),
            **({"auto_commit": True} if selection.get("auto_commit") else {}),
            **({"auto_review": True} if kind == "build" and selection.get("auto_review") else {}),
            **({"auto_rebase": True} if selection.get("auto_rebase") else {})}


def _candidate(tower, identifier, selection, text):
    contract = _DRAFT_CONTRACTS.get(selection["version"])
    if contract is None or (contract[0].digest, contract[1]) != (selection["schema"], selection["instruction"]):
        raise ValueError("The recorded draft contract differs from this runtime")
    schema, _ = contract
    checked = schema.check(text)
    if checked.reason:
        raise ValueError(f"The model did not return a valid Tower mission draft ({checked.reason})")
    spec = {"budget": selection["budget"], "missions": [
        _draft_mission(row, identifier, selection) for row in checked.value["missions"]
    ]}
    if selection.get("peer_messages"):
        spec["peer_messages"] = True
    _require_current(tower, selection)
    plan_id, plan, digest = prepare_plan(tower, spec, pinned_profile=selection["profile"],
                                        selected_findings=selection["context"].get("findings"))
    if (plan["target"], plan["anchor"], plan["at"]) != (selection["target"], selection["head"], selection["at"]):
        raise ValueError("Tower or the target commit changed. Draft against the current base.")
    return {"state": "drafted", "plan_id": plan_id, "plan": plan, "sha256": digest, "specification": spec}


def accept_draft(tower, identifier, digest):
    view = draft_status(tower, identifier)
    if view["state"] != "drafted" or view["sha256"] != digest:
        raise ValueError("Use the reviewed digest from /tower draft show DRAFT")
    selection = view["selection"]
    selected = selection["context"].get("findings")
    if selection["workspace"] != str(Path.cwd().resolve()):
        raise ValueError(f"Apply this draft from {selection['workspace']}")

    def prepare():
        _require_current(tower, selection)
        return prepare_plan(tower, view["specification"], pinned_profile=selection["profile"], selected_findings=selected)

    return admit_prepared_plan(tower, digest, prepare,
                               before_publish=partial(require_draft_evidence, tower=tower, selected=selected)
                               if selected else None)


async def generate_draft(tower, config_path, notify, *, objective, route, worker_route, budget, root, owns, evidence, profile,
                         reads=(), kinds=(), survey_route=None, findings=(), peer_messages=False, auto_commit=False,
                         auto_review=False, auto_rebase=False):
    selection = await _selection(tower, objective, route, worker_route, budget, root, owns, evidence, profile,
                                 reads, kinds, survey_route, findings, peer_messages, auto_commit, auto_review, auto_rebase)
    return await _drive(tower, _identifier(tower, selection), config_path, notify, selection=selection)


async def resume_draft(tower, identifier, config_path, notify):
    return await _drive(tower, identifier, config_path, notify)


async def _drive(tower, identifier, config_path, notify, *, selection=None):
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.goal_runner import goal_model_client

    if not _ID.fullmatch(identifier):
        raise ValueError("Supply a Tower draft ID")
    writer = JournalWriter(tower.journal, tower.workspace, tower.coordinator.id, _CATEGORY, identifier)
    factory = partial(goal_model_client, config_path)
    with writer.claim():
        events = await asyncio.to_thread(_events, tower, identifier, allow_missing=selection is not None)
        recovering = bool(events)
        if events:
            opening = events[0]["body"]
            selection, request = opening["selection"], opening["request"]
            if request != prepare_model(_arguments(selection), request["model"], identifier):
                raise ValueError("The recorded Tower draft input changed")
            writer.tail = events[-1]["seq"]
            previous = events[-1]["body"] if events[-1]["kind"] == _REPLY else None
            if previous and previous["state"] in {"drafted", "invalid"}:
                return {"id": identifier, "selection": selection, **previous}
        else:
            previous = None
        if selection["workspace"] != str(Path.cwd().resolve()):
            raise ValueError(f"Resume this draft from {selection['workspace']}")
        ledger = BudgetLedger(tower.journal, selection["workspace"])
        if not events:
            await asyncio.to_thread(_require_current, tower, selection)
            route = _grant(selection["route"])
            try:
                async with factory(*split_route(route)) as client:
                    authority = await asyncio.to_thread(enroll_model, client, ledger, route, selection["budget"], MAX_OUTPUT_TOKENS)
            except LLMCoreError as exc:
                raise ValueError("The Tower planner route could not be initialized") from exc
            request = prepare_model(_arguments(selection), authority, identifier)
            await writer.record("open", _OPENED, {"selection": selection, "request": request})
        notify(f"Tower draft {identifier} · {'recovering' if recovering else 'requesting missions'}")
        model = request["model"]
        route = _grant(selection["route"])
        if (model["instance"], model["model"]) != split_route(route) or model["budget"] != selection["budget"]:
            raise ValueError("The recorded Tower draft route or budget changed")
        admitted = MemberRoute(route, model["provider"], model["instance"], model["destination_revision"])
        # Tower's stream belongs to the Git common directory. The request
        # spends and competes for slots in the admitted checkout.
        capacity = await shared_model_schedule(
            writer, model["instance"], model["model"], MODEL_TIMEOUT_SECONDS,
            recovering=recovering, workspace=ledger.workspace,
        )
        schedule = SingleModelAttempt(admitted, partial(_require_current, tower, selection), schedule=capacity)
        outcome = await run_model(factory, ledger, identifier, request, recovering=recovering,
                                  schedule=schedule, owner_scope="tower-draft")
        result = {key: value for key, value in outcome.items() if key != "value"}
        if outcome["state"] == "succeeded":
            try:
                result.update(await asyncio.to_thread(_candidate, tower, identifier, selection, outcome["value"]["text"]))
            except (OSError, ValueError) as exc:
                result.update(state="invalid", reason=str(exc))
        if result != previous:
            await writer.record(f"check:{contract_digest(result)}", _REPLY, result)
        return {"id": identifier, "selection": selection, **result}
