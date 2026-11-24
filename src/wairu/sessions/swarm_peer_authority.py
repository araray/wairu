"""Review and commit exact peer permissions through the workspace host."""

import json

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_peer_groups import (
    _enrolled_head,
    _group,
    _insert_group,
    _insert_link,
    require_link_scope,
)
from wairu.sessions.swarm_peer_wakes import (
    _insert_wake_grant,
    _require_wake_link,
    _validate_grant_limits,
    _wake_grant_basis,
)
from wairu.sessions.swarm_wake import _member_admission

PEER_AUTHORITY_PLAN = "wairu.swarm.peer.plan.v1"


def validate_peer_request(request):
    if not isinstance(request, dict):
        raise ValueError("Choose a peer permission to review")
    action = request.get("action")
    fields = {"action"}
    if action in ("link", "wake"):
        fields.update(("sender", "recipient"))
    if action == "wake":
        fields.update(("activation_limit", "ttl_seconds"))
    if action not in ("create_group", "link", "wake") or request.keys() != fields:
        raise ValueError("Invalid peer permission request")
    if action in ("link", "wake"):
        member_ref(request["sender"])
        member_ref(request["recipient"])
        if request["sender"] == request["recipient"]:
            raise ValueError("Choose two distinct stable workers")
    if action == "wake":
        _validate_grant_limits(request["activation_limit"], request["ttl_seconds"])


def _anchor(db, workspace, batch):
    row = db.execute(
        """SELECT s.parent, json_extract(e.body,'$.peer_group') AS peer_group
           FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='batch.opened'
           WHERE s.id=? AND s.workspace=? AND s.category='swarm'""",
        (batch, workspace),
    ).fetchone()
    if row is None or not row["parent"].strip():
        raise ValueError("Unknown swarm in this workspace")
    return row


def _head(db, workspace, parent, group, worker):
    batch, ordinal, _ = _enrolled_head(db, workspace, parent, group, worker)
    admission = _member_admission(db, batch, ordinal)
    return {
        "worker_id": worker, "target": f"{batch}/{ordinal}",
        "generation": json.loads(admission["body"])["generation"],
    }


def _plan(db, workspace, batch, anchor, request):
    parent, action = anchor["parent"], request["action"]
    plan = {"schema": PEER_AUTHORITY_PLAN, "batch_id": batch, "parent": parent, "request": request}
    seal = None
    if action != "create_group":
        group = anchor["peer_group"]
        if group is None:
            raise ValueError("Choose a batch already enrolled in the peer group")
        _group(db, workspace, parent, group, active=True)
        sender, recipient = request["sender"], request["recipient"]
        if action == "wake":
            _require_wake_link(db, group, sender, recipient)
        plan.update(
            group_id=group,
            sender=_head(db, workspace, parent, group, sender),
            recipient=_head(db, workspace, parent, group, recipient),
        )
        require_link_scope(db, group, member_ref(plan["sender"]["target"])[0],
                           member_ref(plan["recipient"]["target"])[0], anchor=batch)
        if action == "wake":
            plan["budget_id"], seal = _wake_grant_basis(db, workspace, parent, group, sender, recipient)
        else:
            plan["already_linked"] = db.execute(
                "SELECT 1 FROM swarm_peer_links WHERE group_id=? AND sender=? AND recipient=?",
                (group, sender, recipient),
            ).fetchone() is not None
    return {**plan, "digest": contract_digest({"workspace": workspace, "plan": plan, "source_seal": seal})}


def preview_peer_authority(journal, workspace, batch, request):
    validate_peer_request(request)
    with journal.transaction() as db:
        db.execute("BEGIN")
        return _plan(db, workspace, batch, _anchor(db, workspace, batch), request)


def apply_peer_authority(journal, workspace, batch, request, expected, command_id):
    validate_peer_request(request)
    binding = contract_digest({"batch": batch, "request": request, "expected": expected})
    with journal.transaction(write=True) as db:
        anchor = _anchor(db, workspace, batch)
        parent = anchor["parent"]
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_commands (
            workspace TEXT NOT NULL, parent TEXT NOT NULL, id TEXT NOT NULL,
            binding TEXT NOT NULL, receipt TEXT NOT NULL, PRIMARY KEY(workspace,parent,id))""")
        key = (workspace, parent, command_id)
        prior = db.execute(
            "SELECT binding,receipt FROM swarm_peer_commands WHERE workspace=? AND parent=? AND id=?", key,
        ).fetchone()
        if prior is not None:
            if prior["binding"] != binding:
                raise JournalConflict("Command ID already binds a different peer permission")
            return json.loads(prior["receipt"])

        try:
            plan = _plan(db, workspace, batch, anchor, request)
        except ValueError as exc:
            raise JournalConflict("Peer permission changed since review. Open a new review.") from exc
        if plan["digest"] != expected:
            raise JournalConflict("Peer permission changed since review. Open a new review.")
        action = request["action"]
        if action == "create_group":
            result = {"group_id": _insert_group(db, workspace, parent)}
        elif action == "link":
            result = _insert_link(db, plan["group_id"], request["sender"], request["recipient"])
        else:
            result = _insert_wake_grant(
                db, plan["group_id"], request["sender"], request["recipient"], plan["budget_id"],
                request["activation_limit"], request["ttl_seconds"],
            )
        receipt = {"action": action, "digest": expected, **result}
        db.execute(
            "INSERT INTO swarm_peer_commands VALUES(?,?,?,?,?)",
            (*key, binding, json.dumps(receipt, separators=(",", ":"))),
        )
        return receipt


def format_peer_authority(plan):
    request = plan["request"]
    action = request["action"]
    lines = [f"Parent {plan['parent']}", f"Attached batch {plan['batch_id']}"]
    if action == "create_group":
        lines.extend(("Create an empty peer group for this parent.", "Use its ID when admitting future batches."))
        return "\n".join(lines)
    lines.append(f"Group {plan['group_id']}")
    for role in ("sender", "recipient"):
        head = plan[role]
        lines.extend((
            f"{role.capitalize()} {head['worker_id']}",
            f"Current {head['target']} · generation {head['generation']}",
        ))
    if action == "link":
        lines.append("Allow the sender to message the recipient.")
        if plan["already_linked"]:
            lines.append("This direction is already linked.")
    else:
        lines.extend((
            f"Allow {request['activation_limit']} wake activations",
            f"Lifetime {request['ttl_seconds']} seconds from granting",
            f"Recipient budget {plan['budget_id']}",
        ))
    return "\n".join(lines)
