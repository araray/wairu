"""Project a Tower mission's durable lifecycle without loading prompt or file contents."""

import json
import shlex
import sqlite3
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.swarm_submissions import operator_admission
from wairu.sessions.tower_commits import (
    COMMIT_ADMITTED,
    COMMIT_CATEGORY,
    COMMIT_SETTLED,
    commit_stream_id,
)
from wairu.sessions.tower_missions import launch_id, launch_workspace_in
from wairu.sessions.tower_surveys import survey_report
from wairu.sessions.worktrees import WORKTREE_CATEGORIES

_LABELS = {
    "tower.mission_admitted": "Mission admitted",
    "tower.survey_report": "Survey report sealed",
    COMMIT_ADMITTED: "Worker commit admitted",
    COMMIT_SETTLED: "Worker commit published",
    "finding.filed": "Finding filed",
    "finding.triaged": "Finding decision recorded",
    "tower.rebase_admitted": "Rebase admitted",
    "tower.rebase_started": "Rebase checkout update started",
    "tower.rebase_staged": "Rebase checkout sealed",
    "tower.rebase_settled": "Rebase published",
    "tower.rebase_conflict": "Rebase conflicts recorded",
    "tower.rebase_aborted": "Rebase aborted",
    "tower.reviewed_candidate": "Candidate linked to review",
    "handoff.started": "Verification started",
    "handoff.verified": "Verifier receipts recorded",
    "handoff.retried": "Review retried",
    "handoff.disposition": "Review disposition recorded",
    "handoff.reviewed": "Council review sealed",
    "worktree.reviewed": "Owner decision recorded",
    "worktree.prepared": "Approved candidate prepared",
    "worktree.retired": "Assignment retired",
    "artifact.changes_requested": "Artifact changes requested",
    "tower.land_admitted": "Landing admitted",
    "tower.land_checkout_started": "Landing checkout update started",
    "tower.land_settled": "Landing published",
    "tower.land_aborted": "Landing aborted",
}


def _entry(row, stream, ordinal, mission, **facts):
    return {"kind": row["kind"], "at": row["at"], "stream": stream, "sequence": row["seq"],
            "member": ordinal, "mission": mission["id"], **_subset(mission, "assignment"), **facts}


def _subset(body, *fields):
    return {field: body[field] for field in fields if field in body and body[field] is not None}


def _worker_result(results, batch, ordinal, source):
    if (source.get("batch"), source.get("member")) != (batch, ordinal):
        return None
    row = results.get((ordinal, source.get("generation")))
    if not row or row["body"]["result"].get("ok") is not True:
        return None
    if "checkpoint" in source and row["body"]["result"].get("worktree_checkpoint") != source["checkpoint"]:
        return None
    return row["seq"]


def _checks(verification):
    return [_subset(check, "name", "state", "seq") for check in verification.get("checks", ())]


def _review_entries(db, receipt, plan, mission, ordinal, results):
    rows = db.execute("""SELECT s.id,e.seq,e.at,e.kind,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.workspace=? AND s.parent=? AND s.category='tower-review' AND e.kind='tower.reviewed_candidate'
          AND json_extract(e.body,'$.proposal.source.member')=?""", (plan["repository"], receipt.id, ordinal))
    for row in rows:
        body = json.loads(row["body"])
        proposal, job = body["proposal"], body["handoff"]
        pins, source = proposal["pins"], proposal["source"]
        if (proposal["tower"], proposal["target"], source["workspace"], pins["assignment"]) != (
            plan["tower"], plan["base"], receipt.workspace, mission["assignment"],
        ) or not (result := _worker_result(results, receipt.id, ordinal, source)):
            continue
        digest = contract_digest(proposal)
        if row["id"] != uuid5(NAMESPACE_URL, f"wairu:tower-review:{plan['tower']}:{digest}").hex:
            continue
        if not db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND parent=? AND category='worktree-handoff'",
                          (job, plan["repository"], mission["assignment"])).fetchone():
            continue
        events = list(receipt.journal.replay_in(db, plan["repository"], "worktree-handoff", job))
        if not events or events[0]["kind"] != "handoff.opened" or any(
            events[0]["body"].get(key) != value for key, value in pins.items()
        ):
            continue
        facts = {**_subset(pins, "base", "head"), "handoff": job, "generation": source["generation"],
                 "worker_result": result}
        if rebase := proposal.get("rebase"):
            facts["rebased_from"] = rebase["before"]
        yield _entry(row, row["id"], ordinal, mission, **facts)
        for event in events[1:]:
            entry = event["body"]
            if event["kind"] == "handoff.verified":
                detail = {"state": entry["state"], "checks": _checks(entry)}
            elif event["kind"] == "handoff.reviewed":
                detail = {"council": entry["id"], "recommendation": entry["recommendation"],
                          "council_sequence": entry["seq"]}
            else:
                detail = _subset(entry, "state")
                if event["kind"] == "handoff.disposition":
                    detail.update(_subset(entry.get("block", {}), "council"))
                    if verification := entry.get("verification"):
                        detail["checks"] = _checks(verification)
            if event["kind"] in _LABELS:
                yield _entry(event, job, ordinal, mission, **facts, **detail)


def _assignment_entries(db, receipt, plan, mission, ordinal, results, opened_at):
    assignment = mission["assignment"]
    # A generic continuation can transfer the same assignment to a different batch.
    transferred = None
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_continuations' AND type='table'").fetchone():
        transferred = db.execute("""SELECT e.at FROM swarm_continuations c JOIN events e ON e.stream=c.destination
            AND e.seq=1 WHERE c.source=? AND c.member=?""", (receipt.id, ordinal)).fetchone()
    end = transferred["at"] if transferred else None
    streams = db.execute("""SELECT s.id,s.category FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.workspace=? AND s.parent=? AND s.category IN ('tower-rebase','tower-landing','tower-artifact-disposition',?)
          AND e.at>=? AND (?5 IS NULL OR e.at<?5)""", (plan["repository"], assignment, COMMIT_CATEGORY, opened_at, end))
    for stream in streams:
        key, category = stream["id"], stream["category"]
        events = list(receipt.journal.replay_in(db, plan["repository"], category, key))
        if not events:
            continue
        opening = events[0]["body"]
        if category == "tower-rebase":
            proposal = opening.get("proposal", {})
            if (proposal.get("tower"), proposal.get("target"), proposal.get("assignment")) != (
                plan["tower"], plan["base"], assignment,
            ):
                continue
            if key != uuid5(NAMESPACE_URL, f"wairu:tower-rebase:{plan['tower']}:{contract_digest(proposal)}").hex:
                continue
            source = proposal.get("writer") or proposal.get("source")
            facts = {"before": proposal["head"], "onto": proposal["onto"],
                     **_subset(opening.get("publication", {}), "head")}
            if automatic := proposal.get("automatic"):
                facts["plan"] = automatic["plan"]
        elif category == "tower-landing":
            if (opening.get("tower"), opening.get("target"), opening.get("assignment")) != (
                plan["tower"], plan["base"], assignment,
            ):
                continue
            if key != uuid5(NAMESPACE_URL, f"wairu:tower-land:{plan['tower']}:{contract_digest(opening)}").hex:
                continue
            source = opening.get("artifact")
            facts = _subset(opening, "base", "head", "review")
            if handoff := opening.get("handoff"):
                source = handoff["source"]
                facts.update(handoff=handoff["id"], council=handoff["council"]["id"],
                             council_sequence=handoff["council"]["seq"], checks=handoff["checks"],
                             decision=handoff["decision"])
        elif category == COMMIT_CATEGORY:
            if (opening.get("assignment") != assignment
                    or key != commit_stream_id(plan["tower"], receipt.id, ordinal)):
                continue
            source = opening["source"]
            facts = _subset(opening, "before", "head")
        else:
            if (opening.get("batch"), opening.get("member")) != (receipt.id, ordinal):
                continue
            source, facts = None, _subset(opening, "base", "head")
        if source:
            if not (result := _worker_result(results, receipt.id, ordinal, source)):
                continue
            facts.update(generation=source["generation"], worker_result=result)
        for event in events:
            if event["kind"] not in _LABELS or (end and event["at"] >= end and category != COMMIT_CATEGORY):
                continue
            body = event["body"]
            detail = _subset(body, "head", "ref", "state")
            if event["kind"] == COMMIT_ADMITTED:
                detail.pop("ref", None)
            if event["kind"] == "tower.rebase_conflict":
                detail["conflicts"] = len(body["paths"])
            yield _entry(event, key, ordinal, mission, **(facts | detail))

    row = db.execute("SELECT category FROM streams WHERE id=? AND workspace=? AND parent=?",
                     (assignment, plan["repository"], plan["base"])).fetchone()
    if row and row["category"] in WORKTREE_CATEGORIES:
        events = receipt.journal.replay_in(db, plan["repository"], row["category"], assignment)
        for event in events:
            if event["kind"] in {"worktree.reviewed", "worktree.prepared", "worktree.retired"} and (
                event["at"] >= opened_at and (end is None or event["at"] < end)
            ):
                body = event["body"]
                facts = _subset(body, "base", "head", "decision", "review_seq", "verifications", "request_seq")
                advice = body.get("council")
                if advice:
                    facts["council"] = advice["id"]
                yield _entry(event, assignment, ordinal, mission, **facts)


def _finding_entries(db, receipt, plan, mission, ordinal):
    rows = db.execute("""SELECT s.id FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='finding.filed'
        WHERE s.workspace=? AND s.parent=? AND s.category='tower-finding'
          AND json_extract(e.body,'$.source.batch')=? AND json_extract(e.body,'$.source.member')=?""",
        (plan["repository"], plan["tower"], receipt.id, ordinal))
    for row in rows:
        identifier = row["id"]
        for event in receipt.journal.replay_in(db, plan["repository"], "tower-finding", identifier):
            if event["kind"] == "finding.filed":
                body = event["body"]
                facts = {**_subset(body, "severity"), **_subset(body["source"], "generation", "head", "turn", "step")}
            elif event["kind"] == "finding.triaged":
                body = event["body"]["disposition"]
                resolution = body.get("resolution") or {}
                facts = {**_subset(body, "state"), **_subset(resolution, "commit", "target_head")}
                if followup := resolution.get("plan"):
                    facts["plan"] = followup["id"]
            else:
                continue
            yield _entry(event, identifier, ordinal, mission, finding=identifier, **facts)


def tower_timeline_in(db, receipt, manifest, rows, member):
    marker = manifest.get("operator_submission") or {}
    if marker.get("version") != 2:
        return None
    plan = operator_admission(manifest, receipt.workspace)["tower"]
    if launch_id(receipt.workspace, marker["sha256"]) != receipt.id:
        raise ValueError("The Tower launch does not match its batch receipt")
    results = {(row["body"]["ordinal"], row["body"]["generation"]): row
               for row in rows if row["kind"] == "member.result"}
    opening = {**rows[0], "kind": "tower.mission_admitted"}
    events = []
    for ordinal, mission in enumerate(plan["missions"], 1):
        if member is not None and ordinal != member:
            continue
        facts = {"route": mission["route"], "mission_kind": mission.get("kind", "build"),
                 "base": plan["head"], "target": plan["base"], **plan.get("wave", {})}
        if manifest.get("peer_messages"):
            facts["peer_messages"] = "enabled"
        if mission.get("auto_review"):
            facts["automatic_review"] = "enabled"
        if revision := plan.get("artifact_revision"):
            facts["revision_source"] = "/".join(map(str, revision["source"]))
            facts["before"] = revision["head"]
        events.append(_entry(opening, receipt.id, ordinal, mission, **facts))
        events.extend(_finding_entries(db, receipt, plan, mission, ordinal))
        if "assignment" in mission:
            events.extend(_review_entries(db, receipt, plan, mission, ordinal, results))
            events.extend(_assignment_entries(db, receipt, plan, mission, ordinal, results, opening["at"]))
        else:
            for (result_member, _), row in results.items():
                if result_member == ordinal and (sealed := survey_report(plan, receipt.id, row["body"])):
                    pin, _ = sealed
                    events.append(_entry({**row, "kind": "tower.survey_report"}, receipt.id, ordinal, mission,
                                         **_subset(pin, "head", "generation", "sha256"), worker_result=row["seq"]))
    events.sort(key=lambda item: (item["at"], item["stream"], item["sequence"], item["member"]))
    return events


def format_tower_event(entry):
    lines = [f"Tower member {entry['member']} · {entry['mission']} · {_LABELS[entry['kind']]}",
             f"  {entry['at']} · journal {entry['stream']} #{entry['sequence']}"]
    for key, label in (("generation", "Generation"), ("worker_result", "Worker result #"), ("assignment", "Assignment"),
                       ("mission_kind", "Kind"), ("route", "Route"), ("plan", "Plan"), ("number", "Wave"),
                       ("peer_messages", "Peer observations"),
                       ("automatic_review", "Automatic review"),
                       ("revision_source", "Artifact revision source"),
                       ("target", "Target"), ("base", "Base"), ("head", "Head"), ("before", "Before"), ("onto", "Onto"),
                       ("rebased_from", "Rebased from"), ("conflicts", "Conflicts"), ("handoff", "Handoff"),
                       ("council", "Council"), ("council_sequence", "Council seal #"), ("recommendation", "Recommendation"),
                       ("decision", "Decision"), ("review_seq", "Owner review #"), ("review", "Owner review #"),
                       ("request_seq", "Retirement request #"),
                       ("state", "State"), ("ref", "Git proof"), ("finding", "Finding"), ("severity", "Severity"),
                       ("turn", "Worker turn"), ("step", "Step"), ("commit", "Resolution"), ("target_head", "Target head"),
                       ("sha256", "Report SHA-256")):
        if key in entry:
            lines.append(f"  {label} {entry[key]}")
    lines.extend(f"  Check {check['name']} · {check['state']} · assignment #{check['seq']}"
                 for check in entry.get("checks", ()) if {"name", "state", "seq"} <= check.keys())
    if receipts := entry.get("verifications"):
        lines.append("  Verifier receipts " + ", ".join(f"#{sequence}" for sequence in receipts))
    return "\n".join(lines)


def inspect_tower_timeline(tower, batch, member=None):
    from wairu.sessions.swarm_timeline import swarm_reader, swarm_timeline_in

    try:
        with tower.journal.transaction() as db:
            db.execute("BEGIN")
            workspace = launch_workspace_in(db, tower, batch)
            receipt = swarm_reader(tower.journal, db, workspace, batch)
            return swarm_timeline_in(db, receipt, member, {})
    except (FileNotFoundError, sqlite3.Error) as exc:
        raise ValueError("Recorded Tower journal unavailable in this repository") from exc


def inspect_tower_timeline_command(args):
    from wairu.sessions.tower import Tower
    from wairu.sessions.worktrees import Worktrees

    fields = shlex.split(args)
    if not 1 <= len(fields) <= 2 or (len(fields) == 2 and (not fields[1].isascii() or not fields[1].isdecimal())):
        raise ValueError("Use /tower timeline BATCH [MEMBER]")
    tower = Tower(Worktrees(default_journal(), Path.cwd()))
    return inspect_tower_timeline(tower, fields[0], int(fields[1]) if len(fields) == 2 else None)
