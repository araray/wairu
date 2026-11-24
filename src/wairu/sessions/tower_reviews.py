"""Bind a settled Tower writer to the native worktree verification and review queue."""

from __future__ import annotations

import asyncio
import json
import re
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_worktrees import worker_settlement
from wairu.sessions.tower_missions import batch_status
from wairu.sessions.worktree_handoffs import WorktreeHandoffs
from wairu.sessions.worktree_retirement import require_active_assignment, worktree_owner

_CATEGORY = "tower-review"


def review_profile_pins(verifier, reviewers, workspace):
    if not verifier or not reviewers or reviewers.get("version") != 2 or reviewers.get("workspace") != workspace:
        raise ValueError("Automatic Tower review requires pinned checks and a destination-bound council in this workspace")
    return {"verifier_profile_sha256": verifier["sha256"], "reviewer_profile_sha256": reviewers["sha256"]}


def _review_subject(plan, roster, member):
    if not 1 <= member <= len(roster["members"]):
        raise ValueError("Choose a member ordinal from /tower batch BATCH")
    if plan["missions"][member - 1].get("kind") == "artifact":
        raise ValueError("Use /tower artifact BATCH MEMBER to inspect and accept the deliverables")
    row = roster["members"][member - 1]
    if row["state"] != "completed" or row.get("continued_as"):
        raise ValueError("Choose a completed Tower writer with its original assignment")
    binding = plan["worktrees"][member - 1]
    if binding is None:
        raise ValueError("Inspect a survey result with /tower survey BATCH MEMBER")
    checkpoint = worker_settlement(binding, row["result"])
    return binding["assignment"], {
        "batch": roster["batch_id"], "member": member, "generation": row.get("generation", 1),
        "workspace": plan["workspace"], "checkpoint": checkpoint,
    }


def _check_source(db, assignment, source):
    batch, member, generation = (source[key] for key in ("batch", "member", "generation"))
    require_active_assignment(db, assignment)
    if worktree_owner(db, assignment) != (batch, member):
        raise ValueError("The Tower worktree now belongs to another worker")
    event = db.execute("""SELECT e.body FROM events e JOIN streams s ON s.id=e.stream
        WHERE e.stream=? AND s.workspace=? AND s.category='swarm' AND e.kind='member.result' AND e.command=?""",
        (batch, source["workspace"], f"{generation}:result-{member}")).fetchone()
    receipt = json.loads(event["body"]) if event else {}
    if (receipt.get("generation"), receipt.get("ordinal")) != (generation, member) or (
        receipt.get("result", {}).get("worktree_checkpoint") != source["checkpoint"]
    ):
        raise ValueError("The Tower writer's checkout receipt changed")


def _submission(tower, assignment, source):
    from wairu.sessions.tower_rebase import rebased_submission

    rebase = rebased_submission(tower, assignment, source)
    if not rebase:
        return source["checkpoint"], {}
    proof = {key: rebase[key] for key in ("before", "onto", "head", "ref", "retained")}
    return rebase["checkpoint"], {"rebase": proof}


def _proposal(tower, source, pins, details, evidence):
    return {"version": 1, "tower": tower.coordinator.id, "source": source, "pins": pins, **details, **evidence}


def preview_review(tower, batch, member):
    assignment, source = _review_subject(*batch_status(tower, batch), member)
    checkpoint, evidence = _submission(tower, assignment, source)
    with tower.worktrees.handoff_submission(assignment, checkpoint) as (pins, details):
        with tower.journal.transaction() as db:
            db.execute("BEGIN")
            _check_source(db, assignment, source)
        proposal = _proposal(tower, source, pins, details, evidence)
    return proposal, contract_digest(proposal)


def admit_review(tower, batch, member, digest):
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Use the exact digest from /tower review BATCH MEMBER")
    stream = uuid5(NAMESPACE_URL, f"wairu:tower-review:{tower.coordinator.id}:{digest}").hex
    queue = WorktreeHandoffs(tower.worktrees)

    with tower.journal.transaction() as db:
        row = db.execute("""SELECT e.body FROM events e JOIN streams s ON s.id=e.stream
            WHERE s.id=? AND s.workspace=? AND s.category=? AND e.seq=1 AND e.kind='tower.reviewed_candidate'""",
            (stream, tower.workspace, _CATEGORY)).fetchone()
    if row:
        receipt = json.loads(row["body"])
        proposal = receipt["proposal"]
        source = proposal["source"]
        if (source["batch"], source["member"]) != (batch, member) or contract_digest(proposal) != digest:
            raise ValueError("The reviewed handoff belongs to a different Tower member")
        return queue.show(receipt["handoff"])

    assignment, source = _review_subject(*batch_status(tower, batch), member)
    checkpoint, evidence = _submission(tower, assignment, source)
    with tower.worktrees.handoff_submission(assignment, checkpoint) as (pins, details):
        proposal = _proposal(tower, source, pins, details, evidence)
        if contract_digest(proposal) != digest:
            raise ValueError("The Tower review preview changed. Run /tower review BATCH MEMBER again.")
        with tower.journal.transaction(write=True) as db:
            job = _enqueue_review(tower, db, queue, proposal)
    return queue.show(job)


def _enqueue_review(tower, db, queue, proposal):
    source, pins = proposal["source"], proposal["pins"]
    _check_source(db, pins["assignment"], source)
    job = queue.enqueue_pinned(db, pins)
    digest = contract_digest(proposal)
    stream = uuid5(NAMESPACE_URL, f"wairu:tower-review:{tower.coordinator.id}:{digest}").hex
    tower.journal.append_in_transaction(
        db, stream=stream, workspace=tower.workspace, parent=source["batch"], category=_CATEGORY,
        expected_tail=0, command="handoff", kind="tower.reviewed_candidate",
        body={"proposal": proposal, "handoff": job},
    )
    return job


async def run_review(tower, batch, member, digest, config_path, notify):
    job = await asyncio.to_thread(admit_review, tower, batch, member, digest)
    return await run_handoff(tower, job, config_path, notify)


async def run_handoff(tower, job, config_path, notify=None):
    from wairu.cli.commands.worktree_handoff import review_handoff

    if notify is not None:
        notify(f"Tower handoff {job['id']} · {job['state']}")

    async def review(state, receipts):
        return await review_handoff(state, receipts, config_path)

    return await WorktreeHandoffs(tower.worktrees).run(job["id"], review)
