"""Turn an exact owner change request into a recoverable Tower writer continuation."""

import asyncio
import json
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_continuations import continuation_records
from wairu.sessions.swarm_submissions import operator_admission, operator_manifest, operator_parent
from wairu.sessions.tower_artifacts import (
    ARTIFACT_REVIEW,
    artifact_member,
    artifact_origin,
    changes_requested,
    changes_requested_in,
)
from wairu.sessions.worktree_retirement import worktree_owner

_CATEGORY = "tower-artifact-revision"
_ADMITTED = "artifact.revision_admitted"
_ID = re.compile(r"[0-9a-f]{32}")
_OID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _stream(tower_id, assignment, decision):
    return uuid5(NAMESPACE_URL, f"wairu:tower-artifact-revision:{tower_id}:{assignment}:{decision}").hex


def _prompt(revision):
    return (f"Revise your Tower artifact at {revision['head']} in the same assigned checkout. "
            "Keep the approved mission and writable scope. Report the revised deliverables for fresh acceptance.\n\n"
            f"Requested changes from the operator:\n{revision['reason']}")


def arguments(revision):
    batch, member = revision["source"]
    return {"description": "Tower missions", "prompt_template": "{{item}}",
            "resume_agent_ids": {f"{batch}/{member}": _prompt(revision)}}


def _evidence_inputs(plan, mission):
    return {field: {mission: plan[field][mission]} for field in ("survey_inputs", "finding_inputs")
            if mission in plan.get(field, {})}


def _valid_address(address):
    return (isinstance(address, list) and len(address) == 2 and isinstance(address[0], str)
            and _ID.fullmatch(address[0]) and type(address[1]) is int and address[1] > 0)


def validate_revision_launch(opened, plan):
    revision = plan["artifact_revision"]
    if (not isinstance(revision, dict)
            or set(revision) != {"origin", "source", "generation", "item", "decision", "head", "reason"}
            or not all(_valid_address(revision[key]) for key in ("origin", "source"))
            or type(revision["generation"]) is not int or revision["generation"] < 1
            or not all(isinstance(revision[key], str) and revision[key].strip() for key in ("item", "decision", "head", "reason"))
            or not _DIGEST.fullmatch(revision["decision"]) or not _OID.fullmatch(revision["head"])
            or plan["version"] != 1 or plan.get("peer_messages") or len(plan["missions"]) != 1
            or plan["missions"][0].get("kind") != "artifact"):
        raise ValueError("Invalid Tower artifact revision record")
    sources = continuation_records(opened)
    if (len(sources) != 1 or sources[0]["source_id"] != "/".join(map(str, revision["source"]))
            or sources[0]["generation"] != revision["generation"] or sources[0]["authority"] != "grant"
            or opened.get("items") != [revision["item"]] or opened.get("member_prompts") != [_prompt(revision)]
            or plan["worktrees"][0].get("checkpoint", {}).get("head") != revision["head"]):
        raise ValueError("The artifact continuation differs from the reviewed change request")


def require_revision_admission(db, batch, marker):
    plan = marker["tower"]
    revision, assignment = plan["artifact_revision"], plan["missions"][0]["assignment"]
    stream = _stream(plan["tower"], assignment, revision["decision"])
    row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category=? AND e.kind=?""",
        (stream, plan["repository"], assignment, _CATEGORY, _ADMITTED)).fetchone()
    if row is None or json.loads(row["body"]) != {"batch": batch, "marker": marker}:
        raise ValueError("The artifact continuation has no matching operator admission")
    source_batch, member = revision["source"]
    decision = changes_requested_in(db, plan["repository"], plan["tower"], assignment, revision["head"])
    if decision != {"head": revision["head"], "base": plan["head"], "digest": revision["decision"],
                    "reason": revision["reason"], "batch": source_batch, "member": member}:
        raise ValueError("The artifact continuation differs from the recorded rejection")
    if worktree_owner(db, assignment) != (source_batch, member):
        raise ValueError("The rejected artifact's worker changed before continuation")
    source = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='batch.opened'
        WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'""",
        (source_batch, plan["workspace"], operator_parent(plan["workspace"]))).fetchone()
    opened = json.loads(source["body"]) if source else {}
    prior = (operator_admission(opened, plan["workspace"]) or {}).get("tower")
    mission = plan["missions"][0]
    if (not prior or prior["repository"] != plan["repository"] or prior["budget"] != plan["budget"]
            or prior["base"] != plan["base"] or not 1 <= member <= len(prior["missions"])
            or prior["missions"][member - 1] != mission or opened["items"][member - 1] != revision["item"]
            or prior.get("findings") != plan.get("findings")
            or _evidence_inputs(prior, mission["id"]) != _evidence_inputs(plan, mission["id"])
            or (prior.get("artifact_revision", {}).get("origin") or revision["source"]) != revision["origin"]):
        raise ValueError("The artifact continuation moved outside the original mission")


def _prepare_revision(tower, assignment, digest):
    from wairu.sessions.tower_landing import _plan, _require_idle_target
    from wairu.sessions.tower_missions import _submission, launch_record

    candidate = _plan(tower, assignment, ARTIFACT_REVIEW, standalone=False)
    decision = changes_requested(tower, assignment, candidate["head"])
    artifact = candidate["artifact"]
    source = [artifact["batch"], artifact["member"]]
    if (not decision or decision["digest"] != digest or contract_digest(candidate) != digest
            or [decision["batch"], decision["member"]] != source):
        raise ValueError("Request changes on the exact current artifact preview before revising")
    _require_idle_target(tower, candidate["target"])
    batch, member = source
    launch = launch_record(tower, batch)
    if launch["workspace"] != str(Path.cwd().resolve()):
        raise ValueError(f"Revise this artifact from {launch['workspace']}")
    opened = operator_manifest(tower.journal, launch["workspace"], batch)
    binding = tower.worktrees.continue_worker(launch["worktrees"][member - 1], artifact["checkpoint"])
    if binding["checkpoint"]["head"] != candidate["head"]:
        raise ValueError("The artifact checkout advanced after its rejected preview")
    state, _ = tower._snapshot()
    if not state["enabled"]:
        raise ValueError("Enable Tower before revising an artifact")
    revision = {"origin": list(artifact_origin(tower, assignment)), "source": source, "generation": artifact["generation"],
                "item": opened["items"][member - 1], "decision": digest, "head": candidate["head"], "reason": decision["reason"]}
    mission = launch["missions"][member - 1]
    return _submission({"version": 1, "tower": launch["tower"], "repository": launch["repository"],
                        "workspace": launch["workspace"], "at": state["through_seq"], "base": candidate["target"],
                        "head": candidate["base"], "budget": launch["budget"], "missions": [mission],
                        "worktrees": [binding], "artifact_revision": revision,
                        **_evidence_inputs(launch, mission["id"]),
                        **({"findings": launch["findings"]} if "findings" in launch else {})})


def _admit_revision(tower, batch, member, digest):
    from wairu.sessions.tower_missions import _submission

    if not _DIGEST.fullmatch(digest):
        raise ValueError("Use the digest of the rejected artifact preview")
    assignment = artifact_member(tower, batch, member)
    stream = _stream(tower.coordinator.id, assignment, digest)
    with tower.coordinator.claim(), tower.worktrees.coordinator.claim():
        with tower.journal.transaction() as db:
            row = db.execute("""SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind=?
                WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=?""",
                (_ADMITTED, stream, tower.workspace, _CATEGORY, assignment)).fetchone()
        if row:
            body = json.loads(row["body"])
            submission = _submission(body["marker"]["tower"])
            if body != {"batch": submission.batch, "marker": submission.record()}:
                raise ValueError("The saved artifact revision changed")
            return submission
        submission = _prepare_revision(tower, assignment, digest)
        tower.journal.append(stream=stream, workspace=tower.workspace, parent=assignment, category=_CATEGORY,
                             expected_tail=0, command="revise", kind=_ADMITTED,
                             body={"batch": submission.batch, "marker": submission.record()})
        return submission


async def revise_artifact(tower, batch, member, digest, config_path, notify):
    from wairu.sessions.tower_missions import launch_submission

    submission = await asyncio.to_thread(_admit_revision, tower, batch, member, digest)
    plan = submission.tower_plan
    if str(Path.cwd().resolve()) != plan["workspace"]:
        raise ValueError(f"Revise this artifact from {plan['workspace']}")
    admitted = await asyncio.to_thread(operator_manifest, tower.journal, plan["workspace"], submission.batch)
    if not admitted and (await asyncio.to_thread(tower.worktrees._ref, plan["base"])) != plan["head"]:
        raise ValueError("The target advanced after the artifact revision was admitted")
    return await launch_submission(tower, submission, config_path, notify)
