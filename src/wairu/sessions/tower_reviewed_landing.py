"""Bind one operator landing approval to a build's checks and council memo."""

import json
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.tower_missions import batch_status
from wairu.sessions.tower_reviews import _check_source, _review_subject, _submission
from wairu.sessions.worktree_advice import council_advice
from wairu.sessions.worktree_handoffs import WorktreeHandoffs
from wairu.sessions.worktrees import _check_verifiers

HANDOFF_REVIEW = "handoff"


def _require_link(tower, assignment, source, handoff, pins, rebase, paths, touched, target):
    with tower.journal.transaction() as db:
        db.execute("BEGIN")
        _check_source(db, assignment, source)
        matches = db.execute("""SELECT s.id,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            WHERE s.workspace=? AND s.parent=? AND s.category='tower-review' AND e.kind='tower.reviewed_candidate'
              AND json_extract(e.body,'$.handoff')=? AND json_extract(e.body,'$.proposal.source.member')=?""",
            (tower.workspace, source["batch"], handoff, source["member"])).fetchall()
    for row in matches:
        proposal = json.loads(row["body"])["proposal"]
        expected = {"tower": tower.coordinator.id, "source": source, "pins": pins, "target": target,
                    "paths": paths, "touched_paths": touched}
        if any(proposal.get(key) != value for key, value in expected.items()) or proposal.get("rebase") != rebase:
            continue
        digest = contract_digest(proposal)
        if row["id"] != uuid5(NAMESPACE_URL, f"wairu:tower-review:{tower.coordinator.id}:{digest}").hex:
            continue
        return row["id"]
    raise ValueError(f"Review this Tower candidate with /tower review {source['batch']} {source['member']}")


def reviewed_candidate(tower, assignment, owner):
    """Read a reviewed candidate under the existing Tower and worktree leases."""
    if owner is None:
        raise ValueError("Choose a completed Tower build with a passing check and council handoff")
    batch, member = owner
    plan, roster = batch_status(tower, batch)
    observed, source = _review_subject(plan, roster, member)
    if observed != assignment or "stop_requested_at" in roster["members"][member - 1]:
        raise ValueError("Choose a settled writer of this Tower assignment")

    worktrees = tower.worktrees
    events = worktrees._events(assignment)
    manifest = events[0]["body"]
    checkpoint, provenance = _submission(tower, assignment, source)
    base, head, paths, touched = worktrees._committed_submission(manifest, checkpoint)
    pins = worktrees._handoff_pins(manifest, base, head)
    queue = WorktreeHandoffs(worktrees)
    identifier = queue._queue_id(assignment, base, head, None)
    link = _require_link(tower, assignment, source, identifier, pins, provenance.get("rebase"), paths, touched, manifest["target"])
    job = queue.show(identifier)
    if any(job.get(key) != value for key, value in pins.items()) or job["state"] != "reviewed":
        raise ValueError(f"Finish the current checks and council review from /tower review {batch} {member}")
    if job["council"].get("recommendation") != "approve":
        raise ValueError("The pinned council must recommend approval for this landing")

    previous = next((event for event in reversed(events) if event["kind"] == "worktree.reviewed"), None)
    if previous:
        decision = previous["body"]
        if (decision["base"], decision["head"], decision["decision"]) == (base, head, "changes-requested"):
            raise ValueError("The owner requested changes on this commit. Inspect the native worktree review.")
    verification = job["verification"]
    sequences = [check["seq"] for check in verification["checks"]]
    runs = _check_verifiers(events, base, head, sequences, required=True, approving=True)
    if verification["state"] != "passed" or any(run["round"] != job["verifier_round"] for run in runs):
        raise ValueError("The handoff's checks differ from the passing verifier round")
    profile = manifest["reviewer_profile"]
    packet = worktrees._council_evidence(assignment, base, head, paths, touched, runs, profile)
    advice = council_advice(tower.journal, job["council"]["id"], None, packet, "approve", profile)
    if any(job["council"].get(key) != advice[key] for key in ("id", "seq", "evidence_sha256")):
        raise ValueError("The council memo differs from the handoff's recorded advice")
    evidence_ref = f"refs/wairu/worktrees/{assignment}/advice/{packet['sha256']}"
    if worktrees._ref(evidence_ref) != head:
        raise ValueError("The Git reference for the council's evidence changed")

    return {"assignment": assignment, "review": HANDOFF_REVIEW, "target": manifest["target"], "base": base, "head": head,
            "pins": [manifest["branch"], evidence_ref], "paths": paths,
            "handoff": {"id": identifier, "link": link, "through_seq": job["through_seq"], "source": source,
                        "previous_review": previous["seq"] if previous else None, "council": advice, "decision": "approve",
                        "checks": [{"name": run["check"], "state": run["state"], "seq": run["seq"]} for run in runs]}}
