"""Admission and evidence for a read-only batch delegated by a recorded worker."""

from __future__ import annotations

import json
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_routes import read_member_route

TOOL = "delegate_review"
MAX_NESTED_REVIEWERS = 16


def validate_nested_limit(value):
    if type(value) is not int or not 1 <= value <= MAX_NESTED_REVIEWERS:
        raise ValueError(f"Nested reviewer limit must be between 1 and {MAX_NESTED_REVIEWERS}")
    return value


def nested_effect(turn, step, call):
    batch = uuid5(NAMESPACE_URL, f"wairu:nested-review:{turn.id}:{step}:{call['id']}").hex
    return {
        "batch": batch, "root_batch": turn.worker.batch, "member": turn.worker.member,
        "origin": turn.worker.origin, "iteration": turn.iteration, "turn": turn.id, "step": step,
        "call_id": call["id"], "arguments_sha256": contract_digest(call["arguments"]),
    }


def nested_binding(opened):
    readers = opened.get("nested_reader_catalog")
    if "nested_reviewers" in opened:
        validate_nested_limit(opened["nested_reviewers"])
        return contract_digest({"nested_reviewers": opened["nested_reviewers"], "readers": readers})
    effect = opened.get("parent_effect") or {}
    return contract_digest({"effect": effect, "readers": readers}) if "root_batch" in effect else None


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
    if root == receipt.id or effect["batch"] != receipt.id:
        raise ValueError("Nested review has an invalid batch identity")
    row = db.execute(
        """SELECT e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='batch.opened'
           WHERE s.id=? AND s.workspace=? AND s.parent=? AND s.category='swarm'""",
        (root, receipt.workspace, receipt.parent),
    ).fetchone()
    manifest = json.loads(row["body"]) if row else {}
    grant = manifest.get("nested_reviewers")
    if not grant:
        raise ValueError("Nested review has no matching root grant")
    parent = SimpleNamespace(id=root, workspace=receipt.workspace, parent=receipt.parent)
    if current:
        require_parent_effect(db, parent, manifest["parent_effect"])
    else:
        coding_parent_start(db, parent, manifest["parent_effect"])
    member, origin, iteration = (effect[name] for name in ("member", "origin", "iteration"))
    if (
        type(member) is not int or not 1 <= member <= len(manifest["items"])
        or type(origin) is not int or origin < 1 or type(iteration) is not int or iteration < 0
    ):
        raise ValueError("Invalid delegating worker coordinates")
    active = _scope(db, receipt.workspace, receipt.parent, root, require_steering=False) if current else None
    if retry_unknown and (not active or active.get("retry_unknown") is not True):
        raise ValueError("Retry the unknown child request through the original operator-approved root retry")
    generation = active["generation"] if active else origin
    source = RecordedWorker(
        receipt.journal, receipt.workspace, receipt.parent, root, member, generation, origin,
        manifest["budget_id"], read_member_route(manifest["member_routes"][member - 1]),
        forked=bool(manifest.get("fork") or member <= len(manifest.get("continuations", ()))),
        steering=manifest.get("guarded_inputs") == GUARDED_WORKER_INPUTS,
        peer_effects=manifest.get("guarded_peer_effects") == GUARDED_PEER_EFFECTS,
        wake_inputs=manifest.get("guarded_wake_inputs") == GUARDED_WAKE_INPUTS,
        compaction=manifest.get("worker_compaction"),
        nested_reviewers=grant,
    )
    if source.turn_id(iteration) != effect["turn"]:
        raise ValueError("Nested review belongs to a different worker turn")
    if current:
        source.require_current(db)
    return source, manifest


def fence_nested_owner(db, worker):
    receipt = SimpleNamespace(workspace=worker.workspace, parent=worker.parent, id=worker.batch, journal=worker.journal)
    _worker(db, receipt, worker.nested_parent, current=True)
    _require_pending(db, worker.nested_parent)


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
        from wairu.sessions.spending import BudgetLedger

        for event in receipt.journal.replay_in(db, source.workspace, "swarm-turn", turn.id):
            turn._apply(event["kind"], event["body"], event["seq"])
        turn.check_spend(BudgetLedger(receipt.journal, source.workspace), reply["spend"], db=db)
        args = calls[0]["arguments"]
        items = args["items"]
        if (
            any(opened.get(key) != args[key] for key in ("description", "prompt_template", "items"))
            or opened.get("budget_id") != source.budget or opened.get("policy") != root["policy"]
            or opened.get("member_routes") != [source.route.record()] * len(items)
            or opened.get("nested_system") != opening["system_prompt"]
            or opened.get("nested_reader_catalog") != root["nested_reader_catalog"]
            or any(name in opened for name in (
                "nested_reviewers", "peer_group", "peer_messages", "fork", "continuations", "member_worktrees",
                "wake_request", "worker_compaction",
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
        "kind": "worker", "root_batch": source.batch, "member": source.member, "origin": source.origin,
        "turn_id": turn.id, "step": effect["step"], "start_sequence": rows[-1]["seq"],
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
    if (link["root_batch"], link["member"], link["origin"], link["turn_id"], link["start_sequence"]) != (
        parent.id, member, origin, turn, start,
    ):
        raise ValueError("Nested review child differs from the worker receipt")
    return child.id
