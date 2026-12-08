"""Review and commit exact peer permissions through the workspace host."""

import json
from itertools import islice

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_continuations import continuation_records, member_ref
from wairu.sessions.swarm_peer_groups import (
    _enrolled_head,
    _group,
    _insert_group,
    _insert_link,
    _live,
    peer_tree,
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
PEER_CANDIDATES = "wairu.swarm.peer.candidates.v1"
PEER_CANDIDATE_PAGE = 32


def validate_peer_request(request):
    if not isinstance(request, dict):
        raise ValueError("Choose a peer permission to review")
    action = request.get("action")
    fields = {"action"}
    if action in ("link", "wake"):
        fields.update(("sender", "recipient"))
    if action == "wake":
        fields.update(("activation_limit", "ttl_seconds"))
    if action == "link" and "heads" in request:
        fields.add("heads")
        heads = request["heads"]
        if not isinstance(heads, dict) or heads.keys() != {"sender", "recipient"}:
            raise ValueError("Choose the two live peer head positions")
        for head in heads.values():
            if (not isinstance(head, dict) or head.keys() != {"target", "generation"}
                    or type(head["generation"]) is not int or head["generation"] < 1):
                raise ValueError("Invalid observed peer head")
            member_ref(head["target"])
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


def _live_candidates(db, journal, workspace, parent, group, root, after, exclude):
    after_batch, after_member = member_ref(after) if after is not None else ("", 0)
    exclude_batch = member_ref(exclude)[0] if exclude is not None else ""
    rows = db.execute(
        """SELECT s.id, o.body AS opening, a.body AS admission
           FROM streams s JOIN events o ON o.stream=s.id AND o.seq=1 AND o.kind='batch.opened'
           JOIN events a ON a.stream=s.id AND a.seq=(SELECT max(seq) FROM events
               WHERE stream=s.id AND kind IN ('batch.opened','batch.resumed','batch.closed'))
           WHERE s.workspace=? AND s.parent=? AND s.category='swarm' AND s.id>=? AND s.id<>?
             AND a.kind<>'batch.closed' AND json_extract(a.body,'$.steering')=1
             AND json_extract(o.body,'$.peer_group')=?
             AND (CASE WHEN json_extract(o.body,'$.nested_peer_group')=?
                   THEN coalesce(json_extract(o.body,'$.parent_effect.root_batch'), s.id)
                   WHEN json_extract(o.body,'$.wake_ancestry.native_group')=?
                   THEN json_extract(o.body,'$.wake_ancestry.root_batch') END) IS ?
           ORDER BY s.id""",
        (workspace, parent, after_batch, exclude_batch, group, group, group, root),
    )
    for row in rows:
        batch = row["id"]
        opened, admission = json.loads(row["opening"]), json.loads(row["admission"])
        sources = continuation_records(opened)
        generation = admission["generation"]
        for member, item in enumerate(opened["items"], 1):
            if batch == after_batch and member <= after_member:
                continue
            target = f"{batch}/{member}"
            worker = sources[member - 1]["agent_id"] if member <= len(sources) else target
            try:
                head, ordinal, _ = _enrolled_head(db, workspace, parent, group, worker)
                if (head, ordinal) != (batch, member):
                    continue
                _live(db, journal, batch, member, generation, admission)
            except ValueError:
                continue
            yield {"worker_id": worker, "target": target, "generation": generation, "item": item[:96]}


def peer_candidates(journal, workspace, batch, *, after=None, exclude=None):
    with journal.transaction() as db:
        db.execute("BEGIN")
        anchor = _anchor(db, workspace, batch)
        group = anchor["peer_group"]
        if group is None:
            raise ValueError("Choose a batch already enrolled in the peer group")
        _group(db, workspace, anchor["parent"], group, active=True)
        root = peer_tree(db, batch, group)
        available = _live_candidates(db, journal, workspace, anchor["parent"], group, root, after, exclude)
        candidates = list(islice(available, PEER_CANDIDATE_PAGE + 1))
        more = len(candidates) > PEER_CANDIDATE_PAGE
        if more:
            candidates.pop()
        return {
            "schema": PEER_CANDIDATES, "batch_id": batch, "group_id": group, "root_batch": root,
            "candidates": candidates, "next_after": candidates[-1]["target"] if more else None,
        }


def _require_observed_heads(db, journal, workspace, plan, heads):
    if member_ref(heads["sender"]["target"])[0] == member_ref(heads["recipient"]["target"])[0]:
        raise ValueError("Choose reviewers in different batches")
    for side, expected in heads.items():
        actual = plan[side]
        if any(expected[key] != actual[key] for key in expected):
            raise ValueError("The selected peer head changed")
        batch, ordinal, admission = _enrolled_head(db, workspace, plan["parent"], plan["group_id"], actual["worker_id"])
        _live(db, journal, batch, ordinal, actual["generation"], admission)


def _plan(db, journal, workspace, batch, anchor, request):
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
            plan["budget_id"], seal = _wake_grant_basis(db, journal, workspace, parent, group, sender, recipient)
        else:
            if "heads" in request:
                _require_observed_heads(db, journal, workspace, plan, request["heads"])
            plan["already_linked"] = db.execute(
                "SELECT 1 FROM swarm_peer_links WHERE group_id=? AND sender=? AND recipient=?",
                (group, sender, recipient),
            ).fetchone() is not None
    return {**plan, "digest": contract_digest({"workspace": workspace, "plan": plan, "source_seal": seal})}


def preview_peer_authority(journal, workspace, batch, request):
    validate_peer_request(request)
    with journal.transaction() as db:
        db.execute("BEGIN")
        return _plan(db, journal, workspace, batch, _anchor(db, workspace, batch), request)


def _command_binding(batch, request, expected):
    return contract_digest({"batch": batch, "request": request, "expected": expected})


def _saved_peer_command(db, key, binding):
    prior = db.execute(
        "SELECT binding,receipt FROM swarm_peer_commands WHERE workspace=? AND parent=? AND id=?", key,
    ).fetchone()
    if prior is None:
        return None
    if prior["binding"] != binding:
        raise JournalConflict("Command ID already binds a different peer permission")
    return json.loads(prior["receipt"])


def read_peer_authority_receipt(journal, workspace, batch, request, expected, command_id):
    """Find an exact prior acknowledgment without applying a permission."""
    validate_peer_request(request)
    with journal.transaction() as db:
        db.execute("BEGIN")
        anchor = _anchor(db, workspace, batch)
        if db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='swarm_peer_commands'"
        ).fetchone() is None:
            return None
        return _saved_peer_command(
            db, (workspace, anchor["parent"], command_id), _command_binding(batch, request, expected),
        )


def apply_peer_authority(journal, workspace, batch, request, expected, command_id):
    validate_peer_request(request)
    binding = _command_binding(batch, request, expected)
    with journal.transaction(write=True) as db:
        anchor = _anchor(db, workspace, batch)
        parent = anchor["parent"]
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_commands (
            workspace TEXT NOT NULL, parent TEXT NOT NULL, id TEXT NOT NULL,
            binding TEXT NOT NULL, receipt TEXT NOT NULL, PRIMARY KEY(workspace,parent,id))""")
        key = (workspace, parent, command_id)
        if (prior := _saved_peer_command(db, key, binding)) is not None:
            return prior

        try:
            plan = _plan(db, journal, workspace, batch, anchor, request)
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
