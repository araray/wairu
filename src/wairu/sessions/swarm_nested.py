"""Admission and evidence for a read-only batch delegated by a recorded worker."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_evidence import ranges_within, validate_nested_read_targets
from wairu.sessions.swarm_findings import (
    COMPACT_FINDING_PROMPT_VERSION,
    MAX_EXCERPT_BYTES,
    bind_nested_findings,
    finding_summary,
    member_finding_policy,
    validate_member_findings,
)
from wairu.sessions.swarm_routes import read_member_route

TOOL = "delegate_review"
MAX_NESTED_REVIEWERS = 16
MAX_NESTED_DEPTH = 3
NESTED_COMPACTION_VERSION = 1
NESTED_PEER_VERSION = 1
NESTED_WAKE_VERSION = 1
NESTED_WORKER_GUIDANCE_VERSION = 1


def validate_nested_read_policy(policy):
    if not isinstance(policy, str) or policy not in {"off", "optional", "required"}:
        raise ValueError("Use off, optional or required for the nested Swarm read policy")
    return policy


def nested_read_targets_from_config(settings, read_policy):
    enabled = settings.get("nested_read_targets", True)
    if type(enabled) is not bool:
        raise ValueError("nested_read_targets must be a boolean.")
    return enabled and read_policy == "required"


def validate_nested_findings_policy(policy, read_policy):
    if (read_policy not in {"optional", "required"} or not isinstance(policy, dict)
            or policy.keys() - {"allow_surrounding_prose"} != {"prompt_version", "require_opening_read",
                                                               "correction_excerpt_bytes", "synthesis_excerpt_bytes"}
            or type(policy["prompt_version"]) is not int or policy["prompt_version"] != COMPACT_FINDING_PROMPT_VERSION
            or type(policy["require_opening_read"]) is not bool
            or type(policy.get("allow_surrounding_prose", False)) is not bool
            or any(type(policy[key]) is not int or not 0 <= policy[key] <= MAX_EXCERPT_BYTES
                   for key in ("correction_excerpt_bytes", "synthesis_excerpt_bytes"))):
        raise ValueError("Nested findings need source ranges, a supported prompt and bounded excerpt settings")
    return policy


def nested_findings_from_config(settings, read_policy, protocol):
    from wairu.sessions.findings_source_guidance import DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES
    from wairu.sessions.turn_findings import DEFAULT_FINDINGS_REPAIR_EXCERPT_BYTES

    enabled = settings.get("nested_findings", True)
    if type(enabled) is not bool:
        raise ValueError("wairu.subagents.nested_findings must be a boolean")
    if not enabled or read_policy not in {"optional", "required"}:
        return None
    return validate_nested_findings_policy({
        "prompt_version": COMPACT_FINDING_PROMPT_VERSION,
        "allow_surrounding_prose": settings.get("nested_findings_allow_prose", True),
        "require_opening_read": settings.get("nested_findings_opening_read", protocol.get("required_read_tool_opening", True)),
        "correction_excerpt_bytes": settings.get("nested_findings_repair_excerpt_bytes", DEFAULT_FINDINGS_REPAIR_EXCERPT_BYTES),
        "synthesis_excerpt_bytes": settings.get("nested_findings_synthesis_excerpt_bytes", DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES),
    }, read_policy)


def nested_worker_system_from_config(settings, runtime):
    from wairu.subagents import subagent_system_prompt

    guidance = settings.get("nested_worker_guidance", True)
    if type(guidance) is not bool:
        raise ValueError("wairu.subagents.nested_worker_guidance must be a boolean")
    return subagent_system_prompt(nested_reviews=True, runtime=runtime) if guidance else None


def nested_review_feedback(result, checks):
    """Expose verified child findings and check statuses to the delegating model."""
    if not checks or "members" not in result:
        return result
    from wairu.sessions.swarm_evidence import MISSING_FOREGROUND_READS

    members = []
    for member in result["members"]:
        ordinal = member["ordinal"]
        if checks[ordinal - 1]:
            member = dict(member)
            member.pop("transcript", None)
            if report := member.pop("finding_evidence", None):
                member["summary"] = finding_summary(report)
                member["finding_evidence"] = {"findings": [row for row in report["findings"] if "issue" not in row]}
            elif member.get("summary") != MISSING_FOREGROUND_READS:
                member["summary"] = "Required findings were not verified."
        members.append(member)
    return {**result, "members": members}


def validate_nested_limit(value):
    if type(value) is not int or not 1 <= value <= MAX_NESTED_REVIEWERS:
        raise ValueError(f"Nested reviewer limit must be between 1 and {MAX_NESTED_REVIEWERS}")
    return value


def validate_nested_depth(value):
    if type(value) is not int or not 1 <= value <= MAX_NESTED_DEPTH:
        raise ValueError(f"Nested depth must be between 1 and {MAX_NESTED_DEPTH}")
    return value


def nested_effect(turn, step, call):
    worker = turn.worker
    batch = uuid5(NAMESPACE_URL, f"wairu:nested-review:{turn.id}:{step}:{call['id']}").hex
    return {
        "batch": batch, "root_batch": worker.nested_parent["root_batch"] if worker.nested_parent else worker.batch,
        "member": worker.member, "origin": worker.origin, "iteration": turn.iteration, "turn": turn.id, "step": step,
        "call_id": call["id"], "arguments_sha256": contract_digest(call["arguments"]),
        **({"parent_batch": worker.batch, "depth": worker.review_depth + 1} if worker.nested_depth is not None else {}),
    }


def nested_binding(opened):
    from wairu.sessions.swarm_peer_wakes import GUARDED_WAKE_TOOLS

    readers = opened.get("nested_reader_catalog")
    effect = opened.get("parent_effect") or {}
    grant = {}
    if "nested_reviewers" in opened:
        grant["nested_reviewers"] = validate_nested_limit(opened["nested_reviewers"])
    if "nested_depth" in opened:
        if not grant:
            raise ValueError("Nested depth requires a root reviewer allowance")
        grant["nested_depth"] = validate_nested_depth(opened["nested_depth"])
    inherited = {}
    if "nested_read_policy" in opened:
        if not grant and "root_batch" not in effect:
            raise ValueError("A nested read policy requires a nested review grant")
        inherited["nested_read_policy"] = validate_nested_read_policy(opened["nested_read_policy"])
    if "nested_read_targets" in opened:
        if not grant or "root_batch" in effect or inherited.get("nested_read_policy") != "required":
            raise ValueError("Source targets require a root Swarm grant with required nested reads.")
        inherited["nested_read_targets"] = validate_nested_read_targets(opened["nested_read_targets"])
    if "root_batch" in effect and "member_required_reads" in opened:
        inherited["member_required_reads"] = opened["member_required_reads"]
    if "nested_findings_policy" in opened:
        if not grant and "root_batch" not in effect:
            raise ValueError("A nested findings policy requires a nested review grant")
        inherited["nested_findings_policy"] = validate_nested_findings_policy(
            opened["nested_findings_policy"], inherited.get("nested_read_policy"),
        )
    if "root_batch" in effect and "member_required_findings" in opened:
        if "nested_findings_policy" not in inherited:
            raise ValueError("Nested findings require the root findings policy")
        inherited["member_required_findings"] = validate_member_findings(
            opened["member_required_findings"], inherited.get("member_required_reads"), admitted=True,
        )
    if "nested_worker_system" in opened:
        system = opened["nested_worker_system"]
        if not grant or "root_batch" in effect or not isinstance(system, str) or not system.strip():
            raise ValueError("Nested worker guidance needs a root reviewer grant and rendered instructions")
        inherited["nested_worker_system"] = system
    if "nested_worker_guidance" in opened:
        version = opened["nested_worker_guidance"]
        if type(version) is not int or version != NESTED_WORKER_GUIDANCE_VERSION or "nested_worker_system" not in inherited:
            raise ValueError("Invalid nested worker guidance version")
        inherited["nested_worker_guidance"] = version
    if "nested_compaction" in opened:
        version = opened["nested_compaction"]
        if (type(version) is not int or version != NESTED_COMPACTION_VERSION
                or not opened.get("worker_compaction") or (not grant and "root_batch" not in effect)):
            raise ValueError("Invalid nested compaction policy")
        inherited.update(nested_compaction=version, worker_compaction=contract_digest(opened["worker_compaction"]))
    if "nested_peers" in opened:
        version = opened["nested_peers"]
        if type(version) is not int or version != NESTED_PEER_VERSION or (not grant and "root_batch" not in effect):
            raise ValueError("Invalid nested peer policy")
        inherited["nested_peers"] = version
    if "nested_peer_group" in opened:
        group = opened["nested_peer_group"]
        if (not isinstance(group, str) or not group or group != opened.get("peer_group")
                or (not grant and "root_batch" not in effect) or "wake_request" in opened):
            raise ValueError("Invalid nested peer group policy")
        inherited["nested_peer_group"] = group
        expected_wakes = GUARDED_WAKE_TOOLS if opened.get("nested_peer_wakes") == NESTED_WAKE_VERSION else None
        if opened.get("peer_wake_tools") != expected_wakes:
            raise ValueError("Nested review has the wrong peer wake catalog")
    if "nested_peer_wakes" in opened:
        version = opened["nested_peer_wakes"]
        if type(version) is not int or version != NESTED_WAKE_VERSION or "nested_peer_group" not in inherited:
            raise ValueError("Invalid nested peer wake policy")
        inherited["nested_peer_wakes"] = version
    if "root_batch" in effect:
        explicit_depth = "depth" in effect
        if (explicit_depth != ("parent_batch" in effect) or explicit_depth != ("nested_depth" in grant)
                or (not explicit_depth and grant)):
            raise ValueError("Invalid nested review policy version")
        return contract_digest({"effect": effect, "readers": readers, **grant, **inherited})
    return contract_digest({"readers": readers, **grant, **inherited}) if grant else None


def _batch_manifest(db, receipt, batch):
    row = db.execute(
        """SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='batch.opened'
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'""",
        (batch, receipt.workspace, receipt.parent),
    ).fetchone()
    return json.loads(row["body"]) if row else None


def has_nested_worker_guidance(receipt, root):
    """Distinguish system prompts pinned by the root from legacy launch defaults."""
    with receipt.journal.transaction() as db:
        opening = _batch_manifest(db, receipt, root)
    return opening is not None and opening.get("nested_worker_guidance") == NESTED_WORKER_GUIDANCE_VERSION


def nested_reader_grant(worker, root):
    """Read the original parent reader grant and the approved root assignment bounds."""
    with worker.journal.transaction() as db:
        db.execute("BEGIN")
        opened = _batch_manifest(db, worker, root)
        effect = (opened or {}).get("parent_effect") or {}
        turn = db.execute(
            """SELECT e.body FROM events e JOIN streams s ON s.id=e.stream
               WHERE e.stream=? AND e.seq=1 AND s.workspace=?""", (effect.get("turn"), worker.workspace),
        ).fetchone()
    if turn is None:
        raise ValueError("The nested review has no original parent reader grant")
    return json.loads(turn["body"])["swarm_scope"].get("review_readers"), opened.get("nested_read_targets")


def require_nested_read_targets(member_reads, targets):
    if targets is not None and not ranges_within((row for member in member_reads for row in member), targets):
        raise ValueError(f"Child source ranges must stay inside the approved nested_read_targets: {json.dumps(targets)}")


def require_live_wake_root(db, journal, workspace, parent, root):
    from wairu.sessions.swarm_inbox import _scope
    from wairu.sessions.swarm_parent import require_parent_effect

    receipt = SimpleNamespace(id=root, journal=journal, workspace=workspace, parent=parent)
    opening = _batch_manifest(db, receipt, root)
    if not opening or opening.get("nested_peer_wakes") != NESTED_WAKE_VERSION:
        raise ValueError("The original review root did not admit peer wakes")
    active = _scope(db, workspace, parent, root)
    if time.time() >= active["generation_deadline"] or db.execute(
        "SELECT 1 FROM events WHERE stream=? AND command=? AND kind='batch.closed'",
        (root, f"{active['generation']}:close"),
    ).fetchone():
        raise ValueError("The original review root has closed")
    require_parent_effect(db, receipt, opening["parent_effect"], opened=opening)


def _worker(db, receipt, effect, *, current, retry_unknown=False):
    from wairu.sessions.swarm_inbox import _scope
    from wairu.sessions.swarm_parent import coding_parent_start, require_parent_effect
    from wairu.sessions.swarm_streams import (
        GUARDED_PEER_EFFECTS,
        GUARDED_WAKE_INPUTS,
        GUARDED_WORKER_INPUTS,
        RecordedWorker,
    )

    root = effect["root_batch"]
    parent_batch = effect.get("parent_batch", root)
    depth = validate_nested_depth(effect.get("depth", 1))
    if root == receipt.id or parent_batch == receipt.id or effect["batch"] != receipt.id or (parent_batch == root) != (depth == 1):
        raise ValueError("Nested review has an invalid batch identity")
    root_manifest = _batch_manifest(db, receipt, root) or {}
    grant = root_manifest.get("nested_reviewers")
    if not grant or "root_batch" in (root_manifest.get("parent_effect") or {}):
        raise ValueError("Nested review has no matching root grant")
    inherited_compaction = root_manifest.get("nested_compaction")
    inherited_peers = root_manifest.get("nested_peers")
    inherited_group = root_manifest.get("nested_peer_group")
    inherited_wakes = root_manifest.get("nested_peer_wakes")
    read_policy = root_manifest.get("nested_read_policy")
    findings_policy = root_manifest.get("nested_findings_policy")
    if ({"nested_compaction", "nested_peers", "nested_peer_group", "nested_read_policy"} & root_manifest.keys()
            and nested_binding(root_manifest) != root_manifest.get("nested_binding")):
        raise ValueError("The root's nested review binding changed")
    depth_limit = root_manifest.get("nested_depth")
    if depth > (depth_limit or 1) or ("depth" in effect) != (depth_limit is not None):
        raise ValueError("Nested review exceeds its recorded depth grant")
    parent = SimpleNamespace(id=root, workspace=receipt.workspace, parent=receipt.parent)
    if current:
        require_parent_effect(db, parent, root_manifest["parent_effect"], opened=root_manifest)
    else:
        coding_parent_start(db, parent, root_manifest["parent_effect"], opened=root_manifest)
    manifest = root_manifest
    ancestry = None
    if parent_batch != root:
        manifest = _batch_manifest(db, receipt, parent_batch) or {}
        ancestry = manifest.get("parent_effect") or {}
        if (
            ancestry.get("root_batch") != root or ancestry.get("depth") != depth - 1
            or manifest.get("nested_depth") != depth_limit or manifest.get("nested_reviewers") != grant
            or manifest.get("budget_id") != root_manifest["budget_id"]
            or manifest.get("nested_compaction") != inherited_compaction
            or manifest.get("nested_peers") != inherited_peers
            or manifest.get("nested_peer_group") != inherited_group
            or manifest.get("nested_peer_wakes") != inherited_wakes
            or manifest.get("nested_read_policy") != read_policy
            or manifest.get("nested_findings_policy") != findings_policy
            or manifest.get("worker_compaction") != (root_manifest.get("worker_compaction") if inherited_compaction else None)
        ):
            raise ValueError("Nested review has no matching immediate parent")
        if not current:
            owner = SimpleNamespace(id=parent_batch, workspace=receipt.workspace,
                                    parent=receipt.parent, journal=receipt.journal)
            nested_parent_start(db, owner, ancestry)
    member, origin, iteration = (effect[name] for name in ("member", "origin", "iteration"))
    if (
        type(member) is not int or not 1 <= member <= len(manifest["items"])
        or type(origin) is not int or origin < 1 or type(iteration) is not int or iteration < 0
    ):
        raise ValueError("Invalid delegating worker coordinates")
    roles = manifest.get("member_roles")
    if roles and manifest.get("role_bindings", {}).get(roles[member - 1], {}).get("reader_tools"):
        raise ValueError("A worker with a scoped reader role cannot delegate")
    active = _scope(db, receipt.workspace, receipt.parent, parent_batch, require_steering=False) if current else None
    if retry_unknown and (not active or active.get("retry_unknown") is not True):
        raise ValueError("Retry the unknown child request through the original operator-approved root retry")
    generation = active["generation"] if active else origin
    requirements = manifest.get("member_required_reads")
    source = RecordedWorker(
        receipt.journal, receipt.workspace, receipt.parent, parent_batch, member, generation, origin,
        manifest["budget_id"], read_member_route(manifest["member_routes"][member - 1]),
        retry_unknown=retry_unknown,
        forked=bool(manifest.get("fork") or member <= len(manifest.get("continuations", ()))),
        steering=manifest.get("guarded_inputs") == GUARDED_WORKER_INPUTS,
        peer_effects=manifest.get("guarded_peer_effects") == GUARDED_PEER_EFFECTS,
        wake_inputs=manifest.get("guarded_wake_inputs") == GUARDED_WAKE_INPUTS,
        compaction=manifest.get("worker_compaction"),
        nested_reviewers=grant,
        nested_depth=depth_limit,
        nested_parent=ancestry,
        nested_compaction=inherited_compaction,
        nested_peers=inherited_peers,
        nested_peer_group=inherited_group,
        nested_peer_wakes=inherited_wakes,
        nested_read_policy=read_policy,
        nested_findings_policy=findings_policy,
        required_reads=tuple(requirements[member - 1]) if requirements else (),
        finding_policy=member_finding_policy(manifest, member),
        task_board=manifest.get("task_board"),
    )
    if source.turn_id(iteration) != effect["turn"]:
        raise ValueError("Nested review belongs to a different worker turn")
    if current:
        source.require_current(db)
    return source, root_manifest


def fence_nested_owner(db, worker):
    receipt = SimpleNamespace(workspace=worker.workspace, parent=worker.parent, id=worker.batch, journal=worker.journal)
    source, _ = _worker(db, receipt, worker.nested_parent, current=True, retry_unknown=worker.retry_unknown)
    if (worker.nested_compaction != source.nested_compaction
            or worker.compaction != (source.compaction if source.nested_compaction else None)):
        raise ValueError("The nested worker's compaction policy differs from its parent")
    if (worker.nested_peers, worker.nested_peer_group) != (source.nested_peers, source.nested_peer_group):
        raise ValueError("The nested worker's peer policy differs from its parent")
    if worker.nested_peer_wakes != source.nested_peer_wakes:
        raise ValueError("The nested worker's wake policy differs from its parent")
    _require_pending(db, worker.nested_parent)


def require_nested_message_target(db, journal, batch):
    """Reject new instructions whose delegating invocation has lost authority."""
    from wairu.sessions.swarm_control import StopBeforeDispatch

    row = db.execute(
        """SELECT s.workspace,s.parent,json_extract(e.body,'$.parent_effect') AS effect,
                  json_extract(e.body,'$.wake_ancestry.root_batch') AS wake_root
           FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='batch.opened'
           WHERE s.id=? AND s.category='swarm' AND (json_type(e.body,'$.parent_effect.root_batch') IS NOT NULL
             OR json_type(e.body,'$.wake_ancestry.native_group')='text')""",
        (batch,),
    ).fetchone()
    if row is None:
        return
    if row["wake_root"]:
        require_live_wake_root(db, journal, row["workspace"], row["parent"], row["wake_root"])
        return
    receipt = SimpleNamespace(id=batch, journal=journal, workspace=row["workspace"], parent=row["parent"])
    try:
        nested_parent_start(db, receipt, json.loads(row["effect"]), current=True)
    except StopBeforeDispatch:
        raise ValueError("A delegating reviewer has stopped") from None


def _require_pending(db, effect):
    key = f"{effect['step']}/{effect['call_id']}"
    if db.execute(
        "SELECT 1 FROM events WHERE stream=? AND (command=? OR kind='turn.closed')",
        (effect["turn"], f"tool.result/{key}"),
    ).fetchone():
        raise ValueError("Nested review is outside the active worker invocation")


def nested_parent_start(db, receipt, effect, opened=None, *, current=False, retry_unknown=False):
    """Verify the exact native worker call with optional live ancestor fencing."""
    source, root = _worker(db, receipt, effect, current=current, retry_unknown=retry_unknown)
    turn = source.turn(effect["iteration"])
    key = f"{effect['step']}/{effect['call_id']}"
    rows = db.execute(
        """SELECT e.seq, e.kind, e.body FROM streams s JOIN events e ON e.stream=s.id
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
             AND (e.seq=1 OR (e.kind IN ('attempt.settled','attempt.reconciled')
             AND json_extract(e.body,'$.step')=?) OR e.command=?) ORDER BY e.seq""",
        (turn.id, source.workspace, source.parent, effect["step"], f"effect.started/{key}"),
    ).fetchall()
    if len(rows) != 3 or [row["kind"] for row in rows] not in (
        ["turn.opened", "attempt.settled", "effect.started"], ["turn.opened", "attempt.reconciled", "effect.started"],
    ):
        raise ValueError("Nested review has no matching settled worker invocation")
    opening, reply, start = (json.loads(row["body"]) for row in rows)
    calls = [call for call in reply["calls"] if call["name"] == TOOL and call["id"] == effect["call_id"]]
    if (
        opening.get("worker") != source.turn_identity(effect["iteration"], None)
        or opening.get("budget_id") != source.budget
        or len(calls) != 1 or start.get("proof") != {"nested_review": effect}
        or nested_effect(turn, effect["step"], calls[0]) != effect
    ):
        raise ValueError("Nested review differs from the admitted worker invocation")
    if current:
        _require_pending(db, effect)
    if opened is not None:
        from wairu.sessions.swarm_evidence import validate_foreground_reads
        from wairu.sessions.spending import BudgetLedger
        from wairu.sessions.swarm_peers import peer_grant

        turn.load_in(db)
        turn.check_spend(BudgetLedger(receipt.journal, source.workspace), reply["spend"], db=db)
        args = calls[0]["arguments"]
        items = args["items"]
        if "member_required_reads" in args:
            approved = validate_foreground_reads(args["member_required_reads"], len(items))
            pinned = validate_foreground_reads(opened.get("member_required_reads"), len(items), admitted=True)
            selectors = [[{key: row[key] for key in ("path", "start", "end")} for row in rows] for rows in pinned]
            if source.nested_read_policy not in {"optional", "required"} or selectors != approved:
                raise ValueError("Nested required reads differ from the recorded assignment")
            require_nested_read_targets(approved, root.get("nested_read_targets"))
        elif source.nested_read_policy == "required" or "member_required_reads" in opened:
            raise ValueError("Nested reviewers need the source ranges from the recorded assignment")
        findings = (bind_nested_findings(args["member_required_findings"], opened.get("member_required_reads"),
                                         source.nested_findings_policy) if "member_required_findings" in args else None)
        if opened.get("member_required_findings") != findings:
            raise ValueError("Nested finding checks differ from the recorded assignment")
        peers = peer_grant(range(1, len(items) + 1)) if source.nested_peers and len(items) > 1 else None
        if (
            any(opened.get(key) != args[key] for key in ("description", "prompt_template", "items"))
            or opened.get("budget_id") != source.budget or opened.get("policy") != root["policy"]
            or opened.get("member_routes") != [source.route.record()] * len(items)
            or opened.get("nested_system") != opening["system_prompt"]
            or opened.get("nested_reader_catalog") != root["nested_reader_catalog"]
            or opened.get("nested_depth") != source.nested_depth
            or opened.get("nested_reviewers") != (source.nested_reviewers if source.nested_depth is not None else None)
            or opened.get("nested_compaction") != source.nested_compaction
            or opened.get("worker_compaction") != (source.compaction if source.nested_compaction else None)
            or opened.get("nested_peers") != source.nested_peers
            or opened.get("nested_peer_group") != source.nested_peer_group
            or opened.get("nested_peer_wakes") != source.nested_peer_wakes
            or opened.get("nested_read_policy") != source.nested_read_policy
            or opened.get("nested_findings_policy") != source.nested_findings_policy
            or opened.get("peer_group") != source.nested_peer_group
            or opened.get("peer_messages") != peers
            or any(name in opened for name in (
                "fork", "continuations", "member_worktrees", "task_board",
                "wake_request",
            ))
        ):
            raise ValueError("Nested review differs from the delegating worker's scope")
        used = db.execute(
            """SELECT coalesce(sum(json_array_length(body,'$.items')),0) FROM events
               WHERE kind='batch.opened' AND stream<>? AND json_extract(body,'$.parent_effect.root_batch')=?""",
            (receipt.id, effect["root_batch"]),
        ).fetchone()[0]
        if used + len(items) > root["nested_reviewers"]:
            raise ValueError("Nested reviewer capacity exhausted for this root batch")
    return {
        "kind": "worker", "root_batch": effect["root_batch"], "member": source.member, "origin": source.origin,
        "turn_id": turn.id, "step": effect["step"], "start_sequence": rows[-1]["seq"],
        **({"parent_batch": source.batch, "depth": effect["depth"]} if "depth" in effect else {}),
    }


def nested_child_in(db, parent, effect, *, member, origin, turn, start):
    """Resolve a child link in the same snapshot as its worker receipt."""
    row = db.execute(
        """SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='batch.opened'
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'""",
        (effect["batch"], parent.workspace, parent.parent),
    ).fetchone()
    if row is None:
        return None
    child = SimpleNamespace(workspace=parent.workspace, parent=parent.parent, id=effect["batch"], journal=parent.journal)
    if json.loads(row["body"]).get("parent_effect") != effect:
        raise ValueError("Nested review child has a different invocation")
    link = nested_parent_start(db, child, effect)
    if (link.get("parent_batch", link["root_batch"]), link["member"], link["origin"], link["turn_id"], link["start_sequence"]) != (
        parent.id, member, origin, turn, start,
    ):
        raise ValueError("Nested review child differs from the worker receipt")
    return child.id
