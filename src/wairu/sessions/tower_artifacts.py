"""Select and inspect exact committed deliverables from a settled Tower mission."""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from uuid import NAMESPACE_URL, uuid5

from wairu.git_environment import git_blob_blocks
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_tasks import _text
from wairu.sessions.swarm_worktrees import worker_settlement
from wairu.sessions.tower_surveys import survey_path
from wairu.sessions.worktree_retirement import worktree_owner
from wairu.sessions.worktrees import (
    _check_committed_content,
    _check_verifiers,
    _git,
    _profile_verification,
    verifier_runs,
)

ARTIFACT_REVIEW = "artifact"
_DISPOSITION = "tower-artifact-disposition"
_DIGEST = re.compile(r"[0-9a-f]{64}")


def deliverables(paths, scopes=None):
    if not isinstance(paths, list) or len(paths) > 24:
        raise ValueError("Choose up to 24 key deliverable paths")
    normalized = [survey_path(path) for path in paths]
    if (len(set(normalized)) != len(paths) or "." in normalized
            or (scopes is not None and any(not any(PurePosixPath(path).is_relative_to(scope) for scope in scopes)
                                           for path in normalized))):
        raise ValueError("Key deliverables must be distinct files inside their writable assignment")
    return normalized


def artifact_member(tower, batch, member):
    from wairu.sessions.tower_missions import launch_record

    plan = launch_record(tower, batch)
    if not 1 <= member <= len(plan["missions"]) or plan["missions"][member - 1].get("kind") != "artifact":
        raise ValueError("Choose an artifact member from /tower batch BATCH")
    return plan["missions"][member - 1]["assignment"]


def artifact_origin(tower, assignment):
    """Keep an artifact's authority even if another owner later takes the worktree."""
    with tower.journal.transaction() as db:
        row = db.execute("""SELECT e.stream AS batch, CAST(m.key AS INTEGER)+1 AS member
            FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
            JOIN json_each(e.body,'$.operator_submission.tower.missions') m
            WHERE s.category='swarm' AND e.kind='batch.opened'
              AND json_extract(e.body,'$.operator_submission.tower.repository')=?
              AND json_type(e.body,'$.operator_submission.tower.artifact_revision') IS NULL
              AND json_extract(m.value,'$.assignment')=? AND json_extract(m.value,'$.kind')='artifact'""",
            (tower.workspace, assignment)).fetchone()
    return (row["batch"], row["member"]) if row else None


def artifact_address(tower, assignment, origin):
    from wairu.sessions.tower_missions import launch_record

    with tower.journal.transaction() as db:
        owner = worktree_owner(db, assignment)
    if owner == origin:
        return origin
    if owner and owner[1] == 1:
        try:
            revision = launch_record(tower, owner[0]).get("artifact_revision")
        except ValueError:
            revision = None
        if revision and tuple(revision["origin"]) == origin:
            return owner
    raise ValueError("The artifact worktree now belongs to another worker")


def _verifications(events, manifest, base, head):
    if not manifest.get("require_verification"):
        return []
    if profile := manifest.get("verification_profile"):
        summary = _profile_verification(events, profile, base, head)
        if summary["state"] != "passed":
            raise ValueError("Run the assignment verifier profile for this exact artifact base and head")
        chosen = [check["seq"] for check in summary["checks"] if check["state"] == "passed"]
    else:
        latest = {}
        for run in verifier_runs(events).values():
            if (run["base"], run["head"]) == (base, head):
                latest[tuple(run["argv"])] = run
        chosen = [run["seq"] for run in latest.values() if run["state"] == "passed"]
    return [run["seq"] for run in _check_verifiers(events, base, head, chosen, required=True)]


def artifact_candidate(tower, assignment, source):
    from wairu.sessions.tower_missions import batch_status

    source = artifact_address(tower, assignment, source)
    batch, member = source
    launch, roster = batch_status(tower, batch)
    mission, row = launch["missions"][member - 1], roster["members"][member - 1]
    binding = launch["worktrees"][member - 1]
    if (mission.get("kind") != "artifact" or mission["assignment"] != assignment
            or row["state"] != "completed" or row.get("continued_as")):
        raise ValueError("The artifact mission must finish in its original assignment")
    checkpoint = worker_settlement(binding, row["result"])
    worktrees = tower.worktrees
    with tower.journal.transaction() as db:
        if worktree_owner(db, assignment) != source:
            raise ValueError("The artifact worktree now belongs to another worker")
    events = worktrees._events(assignment)
    manifest = events[0]["body"]
    if manifest.get("reviewer_profile"):
        raise ValueError("Artifact missions require an assignment without a pinned council policy")
    base = worktrees._ref(manifest["target"])
    _, head, _ = worktrees._live_tree(manifest, status=False)
    if not base or not head:
        raise ValueError("The artifact assignment or target has no current commit")
    worktrees._check_revisions(manifest, base, head)
    worktrees._check_ancestry(manifest, base, head)
    paths, touched = worktrees._changed_paths(manifest, base, head)
    _check_committed_content(Path(manifest["path"]), head)
    verifications = _verifications(events, manifest, base, head)
    return {
        "assignment": assignment, "review": ARTIFACT_REVIEW, "target": manifest["target"], "base": base,
        "head": head, "pins": [manifest["branch"]], "paths": paths,
        "artifact": {"batch": batch, "member": member, "generation": row.get("generation", 1),
                     "mission": mission["id"], "checkpoint": checkpoint, "declared": mission.get("deliverables", []),
                     "touched_paths": touched, "verifications": verifications},
    }


def bind_manifest(candidate, entries):
    artifact = candidate["artifact"]
    regular = [path for path, entry in entries.items() if entry["head"][0] in {"100644", "100755"}]
    declared = artifact["declared"]
    if set(declared) - set(regular):
        raise ValueError("Every key deliverable must be a changed regular file at the candidate commit")
    if not regular:
        raise ValueError("The artifact commit needs at least one changed regular file")
    artifact["key_paths"] = declared or regular[:12]


def _decision_id(tower_id, assignment, head):
    return uuid5(NAMESPACE_URL, f"wairu:tower-artifact:{tower_id}:{assignment}:{head}").hex


def changes_requested_in(db, repository, tower_id, assignment, head):
    row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.kind='artifact.changes_requested'""",
        (_decision_id(tower_id, assignment, head), repository, assignment, _DISPOSITION)).fetchone()
    return json.loads(row["body"]) if row else None


def changes_requested(tower, assignment, head):
    with tower.journal.transaction() as db:
        return changes_requested_in(db, tower.workspace, tower.coordinator.id, assignment, head)


def request_changes(tower, assignment, digest, reason, *, stop=None):
    from wairu.sessions.tower_landing import _plan, _require_idle_target

    if not _DIGEST.fullmatch(digest):
        raise ValueError("Use the digest from this artifact preview")
    reason = _text(reason, "an artifact revision request", 2000)
    with tower.coordinator.claim(), tower.worktrees.coordinator.claim():
        plan = _plan(tower, assignment, ARTIFACT_REVIEW, standalone=False)
        prior = changes_requested(tower, assignment, plan["head"])
        if prior and (prior["digest"], prior["reason"]) == (digest, reason):
            return prior
        if prior or contract_digest(plan) != digest:
            raise ValueError("The artifact preview changed or already has requested changes")
        _require_idle_target(tower, plan["target"])
        if stop is not None and stop.is_set():
            raise ValueError("Artifact decision cancelled")
        decision = {"head": plan["head"], "base": plan["base"], "digest": digest, "reason": reason,
                    "batch": plan["artifact"]["batch"], "member": plan["artifact"]["member"]}
        tower.journal.append(
            stream=_decision_id(tower.coordinator.id, assignment, plan["head"]), workspace=tower.workspace, parent=assignment,
            category=_DISPOSITION, expected_tail=0, command="request", kind="artifact.changes_requested", body=decision,
        )
        return decision


def preview_file(tower, plan, path):
    if path not in plan["entries"]:
        raise ValueError("Choose a file from the changed-file manifest")
    mode, oid = plan["entries"][path]["head"]
    if mode not in {"100644", "100755"}:
        raise ValueError("The candidate does not contain a regular file at this path")
    origin = tower.worktrees.origin
    size = int(_git(origin, "cat-file", "-s", oid).stdout)
    preview = b""
    if size <= 16_384:
        with git_blob_blocks(origin, oid, size) as blocks:
            preview = b"".join(blocks)
    try:
        text = preview.decode("utf-8") if b"\0" not in preview else ""
    except UnicodeDecodeError:
        text = ""
    return {"path": path, "head": plan["head"], "oid": oid, "size": size,
            "text": text}
