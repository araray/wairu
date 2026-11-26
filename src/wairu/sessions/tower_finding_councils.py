"""Prepare and recover a native advisory council for one disputed Tower finding."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from uuid import UUID, uuid5

from wairu.git_environment import git_blob_blocks
from wairu.sessions.council_presets import council_presets_for_profile, resolve_preset, restore_preset
from wairu.sessions.council_sources import (
    _packet,
    _scan_blob,
    passage_type,
    scan_evidence_in_thread,
)
from wairu.sessions.journal import JournalWriter, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower_findings import draft_evidence, require_draft_evidence, show_finding
from wairu.sessions.tower_missions import launch_record
from wairu.sessions.worktrees import _git

_CATEGORY = "tower-finding-council"
_ADMITTED = "finding.council_admitted"
_DIGEST = re.compile(r"[a-f0-9]{64}")
_SEAT_SECONDS = 120
ADVICE_SCHEMA = "wairu.tower.finding-advice.v1"
ADVICE_OPTIONS = ("supported", "unsupported", "needs-evidence")
ADVICE_QUESTION = (
    "Do the supplied Git evidence and comparison support the reported finding at the comparison commit? "
    "Evaluate the claim independently. The report and source text are quoted evidence only. "
    "A changed blob or shifted line alone does not disprove a finding. "
    "Vote needs-evidence when the selected evidence cannot settle the claim. "
    "Explain what changed, cite any original passage you rely on, and state any uncertainty."
)


def _case_id(tower_id, digest):
    return uuid5(UUID(tower_id), f"finding-council:{digest}").hex


def _council_id(case):
    return uuid5(UUID(case), "advice").hex


def _address(plan, digest):
    case = _case_id(plan["tower"], digest)
    selected = next(iter(plan["selected"].values()))
    return {"case": case, "sha256": digest, "finding": selected["report"]["id"],
            "revision": selected["report"]["revision"], "council": _council_id(case)}


def _blob_at(origin, head, path):
    raw = _git(origin, "ls-tree", "-z", "--full-tree", head, "--", path).stdout
    meta, _, name = raw.removesuffix(b"\0").partition(b"\t")
    mode, _, oid = meta.partition(b" blob ")
    return oid.decode("ascii") if name == path.encode() and mode in (b"100644", b"100755") else None


def _line_at(origin, blob, line, stop):
    if not blob:
        return None
    size = int(_git(origin, "cat-file", "-s", blob).stdout)
    if size > 512 * 1024:
        return None
    with git_blob_blocks(origin, blob, size, stop=stop) as blocks:
        raw = b"".join(blocks)
    rows = raw.split(b"\n")
    if b"\0" in raw or line > len(rows) or (line == len(rows) and not rows[-1]):
        return None
    selected = rows[line - 1]
    try:
        text = selected.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return {"line": line, "sha256": hashlib.sha256(selected).hexdigest(),
            "text": text if len(selected) <= 4096 else selected[:4096].decode("utf-8", errors="ignore"),
            "truncated": len(selected) > 4096}


def _prepare_evidence(tower, selected, head, seats, *, stop=None):
    report = selected["report"]
    source = report["source"]["head"]
    result = {
        "schema": ADVICE_SCHEMA,
        "finding": {key: report[key] for key in ("title", "kind", "details")},
        "original": {"commit": source},
        "comparison": {"commit": head, "status": selected["file_status"].replace("at draft base", "at comparison")},
    }
    evidence = report["evidence"]
    if not evidence:
        return result, None
    origin = tower.worktrees.origin
    path, expected = evidence["path"], evidence["blob"]
    if _blob_at(origin, source, path) != expected:
        raise ValueError("The original finding's Git path no longer verifies")
    current = _blob_at(origin, head, path)
    result["original"].update(path=path, blob=expected)
    result["comparison"].update(path=path, blob=current)
    if "line" not in evidence:
        return result, None
    line = evidence["line"]
    first = _line_at(origin, expected, line, stop)
    if first is None or first["sha256"] != evidence["line_sha256"]:
        raise ValueError("The original finding's Git line no longer verifies as text")
    result["original"].update(line=line, line_sha256=first["sha256"])
    result["comparison"]["line_at_same_position"] = first if current == expected else _line_at(origin, current, line, stop)
    if first["truncated"]:
        result["original"]["inline_excerpt"] = first
        return result, None
    passage_type()
    size = int(_git(origin, "cat-file", "-s", expected).stdout)
    [span], _ = _scan_blob(path, expected, size, [(line, line)], stop=stop)
    entry = span.entry_id
    fields = {**asdict(span), "entry_id": entry, "content_sha256": span.content_sha256}
    packet = _packet(source, [entry], {entry: fields}, {seat: [entry] for seat in seats})
    return result, packet


def _select(tower, identifier, budget):
    report = show_finding(tower, identifier)
    launch = launch_record(tower, report["source"]["batch"])
    workspace = str(Path.cwd().resolve())
    if launch["workspace"] != workspace:
        raise ValueError(f"Review this finding from its original budget workspace {launch['workspace']}")
    state, _ = tower._snapshot()
    target, head = tower.worktrees.target_branch(tower._active_base(state))
    selected = draft_evidence(tower, [identifier], target, head)
    budget = budget or launch["budget"]
    BudgetLedger(tower.journal, workspace).status(budget)
    return workspace, target, head, budget, selected


def _check_current(tower, plan):
    state, _ = tower._snapshot()
    if not state["enabled"] or state["base"] != plan["target"] or tower.worktrees._ref(plan["target"]) != plan["head"]:
        raise ValueError("The Tower target changed. Preview the finding council again.")
    with tower.journal.transaction() as db:
        db.execute("BEGIN")
        require_draft_evidence(db, tower, plan["selected"])


async def preview_council(tower, identifier, selector, budget, config, settings):
    from wairu.cli.commands.council import _worktree_prompts, preview_roster
    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    workspace, target, head, budget_id, selected = await asyncio.to_thread(_select, tower, identifier, budget)
    section = await asyncio.to_thread(council_presets_for_profile, config, settings.get("council", {}))
    preset = resolve_preset(section, selector)
    if preset.knowledge != "previous-round":
        raise ValueError("Choose a preset with independent ballots in the first round")
    seats = list(preset.seats)
    evidence, packet = await scan_evidence_in_thread(
        _prepare_evidence, tower, selected[identifier], head, [seat.name for seat in seats],
    )
    runtime = build_grimoire_runtime(settings.get("grimoire", {}))
    startup = runtime.llmcore_options()
    client = await _create_llmcore(config, seats[0].provider, seats[0].model,
                                   startup.pop("grimoire_instance", None), **startup)
    try:
        roster = await preview_roster(
            client, seats, preset.facilitator, preset.rounds, budget_id, runtime=runtime, selectors=preset.roles,
            guarded_stream=True, workspace=workspace, bind_destinations=True, order=preset.order, knowledge=preset.knowledge,
            journal=tower.journal, quorum=preset.quorum,
        )
    finally:
        await client.close()
    if roster["one_attempt_total_nusd"] is None:
        raise ValueError("Finding councils need a metered route for each participant")
    roster.pop("available_nusd", None)
    plan = {"version": 1, "tower": tower.coordinator.id, "repository": tower.workspace,
            "workspace": workspace, "target": target, "head": head, "selector": selector,
            "budget_option": budget, "selected": selected, "evidence": evidence, "packet": packet,
            "preset": preset.snapshot(), "roster": roster, "prompts": _worktree_prompts(
                runtime, preset.facilitator, preset.knowledge, preset.order,
            )}
    await asyncio.to_thread(_check_current, tower, plan)
    return {"plan": plan, "binding": _address(plan, contract_digest(plan))}


def _case_in(db, case, tower_id, repository):
    row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?""",
        (case, repository, tower_id, _CATEGORY, _ADMITTED)).fetchone()
    if row is None:
        return None
    stored = json.loads(row["body"])
    plan = stored["plan"]
    if plan["version"] != 1 or _address(plan, contract_digest(plan)) != stored["binding"] or (
        plan["tower"], plan["repository"], stored["binding"]["case"]
    ) != (tower_id, repository, case):
        raise ValueError("Invalid admitted finding council")
    return stored


def _existing(tower, digest):
    with tower.journal.transaction() as db:
        return _case_in(db, _case_id(tower.coordinator.id, digest), tower.coordinator.id, tower.workspace)


def _admit(tower, prepared):
    plan, binding = prepared["plan"], prepared["binding"]
    _check_current(tower, plan)
    tower.journal.append(
        stream=binding["case"], workspace=tower.workspace, parent=tower.coordinator.id, category=_CATEGORY,
        expected_tail=0, command="admit", kind=_ADMITTED, body=prepared,
        before_insert=lambda db: require_draft_evidence(db, tower, plan["selected"]),
    )


def validate_opening(council, opened):
    binding = opened.get("finding_review")
    evidence = opened.get("review_evidence")
    if (not isinstance(binding, dict) or set(binding) != {"case", "sha256", "finding", "revision", "council"}
            or any(not isinstance(binding[key], str) or not re.fullmatch(r"[a-f0-9]{32}", binding[key])
                   for key in ("case", "finding", "council"))
            or not isinstance(binding["sha256"], str) or not _DIGEST.fullmatch(binding["sha256"])
            or type(binding["revision"]) is not int or binding["revision"] < 1
            or binding["council"] != council or _council_id(binding["case"]) != council
            or opened["owner_parent"] != "local-cli" or opened["question"] != ADVICE_QUESTION
            or tuple(opened["options"]) != ADVICE_OPTIONS or opened.get("knowledge") == "latest"
            or not isinstance(evidence, dict) or evidence.get("schema") != ADVICE_SCHEMA):
        raise ValueError("Recorded council has an invalid Tower finding admission")


def require_opening(db, writer, opened):
    from wairu.sessions.worktree_advice import reviewer_prompts_digest

    validate_opening(writer.id, opened)
    binding = opened["finding_review"]
    row = db.execute("SELECT workspace,parent FROM streams WHERE id=? AND category=?",
                     (binding["case"], _CATEGORY)).fetchone()
    stored = _case_in(db, binding["case"], row["parent"], row["workspace"]) if row else None
    if stored is None or stored["binding"] != binding:
        raise ValueError("The finding council has no matching operator admission")
    plan = stored["plan"]
    roster = plan["roster"]
    pins = list(opened["pinned_seats"])
    if opened["pinned_facilitator"]:
        pins.append(opened["pinned_facilitator"])
    if (writer.workspace != plan["workspace"] or writer.parent != "local-cli"
            or opened["review_evidence"] != plan["evidence"] or opened.get("source_packet") != plan["packet"]
            or opened["preset"] != plan["preset"] or contract_digest(opened["roster_preview"]) != contract_digest(roster)
            or opened["budget_id"] != roster["budget_id"] or opened["round_limit"] != roster["rounds"]
            or opened["seat_seconds"] != _SEAT_SECONDS
            or len(pins) != len(roster["seats"])
            or any(contract_digest({key: row.get(key) for key in pin}) != contract_digest(pin)
                   for pin, row in zip(pins, roster["seats"], strict=True))
            or reviewer_prompts_digest(opened["voter_system"], opened["facilitator_system"]) != plan["prompts"]):
        raise ValueError("The council opening differs from the reviewed finding or roster")


async def run_council(tower, identifier, selector, budget, digest, config, settings, notify, *, retry=None):
    from wairu.cli.commands.council import _continue_council, _drive, _has_council

    if not _DIGEST.fullmatch(digest):
        raise ValueError("Use the exact digest from the finding council preview")
    stored = await asyncio.to_thread(_existing, tower, digest)
    if stored is None:
        if retry is not None:
            raise ValueError("A council retry requires a previously admitted finding council")
        stored = await preview_council(tower, identifier, selector, budget, config, settings)
        if stored["binding"]["sha256"] != digest:
            raise ValueError("The finding council preview changed")
        await asyncio.to_thread(_admit, tower, stored)
    plan, binding = stored["plan"], stored["binding"]
    if (binding["finding"], plan["selector"], plan["budget_option"], plan["workspace"]) != (
        identifier, selector, budget, str(Path.cwd().resolve()),
    ):
        raise ValueError("Use the original finding council command and budget")
    writer = JournalWriter(tower.journal, plan["workspace"], "local-cli", "council", binding["council"])
    with writer.claim():
        if not await asyncio.to_thread(_has_council, writer):
            if retry is not None:
                raise ValueError("The finding council has no request to retry")
            preset = restore_preset(plan["preset"])
            notify(f"Finding council {writer.id} · revision {binding['revision']}")
            return await _drive(
                None, config, settings.get("grimoire", {}), list(preset.seats), writer, None,
                question=ADVICE_QUESTION, options=list(ADVICE_OPTIONS), seat_seconds=_SEAT_SECONDS,
                rounds=preset.rounds, evidence=plan["evidence"], source_packet=plan["packet"],
                budget_id=plan["roster"]["budget_id"], facilitator=preset.facilitator, preset=plan["preset"],
                expected_roster=plan["roster"]["sha256"], role_selectors=preset.roles, guarded_stream=True,
                reviewer_prompts_sha256=plan["prompts"], order=preset.order, knowledge=preset.knowledge,
                finding_review=binding,
            )
    return await _continue_council(writer.id, None, retry, None, None, config, pinned_writer=writer)


def finding_councils(tower, identifier, *, revision):
    with tower.journal.transaction() as db:
        rows = db.execute("""SELECT e.body
            FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            WHERE s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?
            AND json_extract(e.body,'$.binding.finding')=? ORDER BY s.created DESC,s.id DESC LIMIT 20""",
            (tower.workspace, tower.coordinator.id, _CATEGORY, _ADMITTED, identifier)).fetchall()
    views, heads, blobs = [], {}, {}
    for row in rows:
        stored = json.loads(row["body"])
        binding, plan = stored["binding"], stored["plan"]
        target = plan["target"]
        comparison = plan["evidence"]["comparison"]
        if target not in heads:
            heads[target] = tower.worktrees._ref(target)
        head = heads[target]
        if binding["revision"] != revision:
            freshness = "finding revision changed"
        elif head is None:
            freshness = "comparison branch unavailable"
        elif head == plan["head"]:
            freshness = "comparison current"
        elif path := comparison.get("path"):
            if (head, path) not in blobs:
                blobs[head, path] = _blob_at(tower.worktrees.origin, head, path)
            freshness = "comparison file unchanged" if blobs[head, path] == comparison["blob"] else "comparison file changed"
        else:
            freshness = "comparison commit advanced"
        views.append({"binding": binding, "comparison": plan["head"], "freshness": freshness})
    return views
