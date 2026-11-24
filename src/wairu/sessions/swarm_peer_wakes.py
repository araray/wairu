"""Bounded native requests to activate a parked reviewer under its original budget."""

from __future__ import annotations

import json
import time
from uuid import UUID, uuid4

from wairu.sessions.journal import JournalConflict, UninitializedJournal, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_peer_groups import (
    PENDING_LIMIT,
    SENDER_LIMIT,
    _enrolled_head,
    _group,
    _sender_head,
    peer_tree,
    require_link_scope,
)
from wairu.sessions.swarm_wake import (
    _initialize as initialize_wakes,
)
from wairu.sessions.swarm_wake import (
    _member_admission,
    _observed_head,
    _queue,
    _receipt,
    _settled,
    _source_manifest,
    validate_wake_address,
)

WAKE_PEER_TOOL = "wake_peer_worker"
BUFFERED_WAKE_TOOLS = 1
GUARDED_WAKE_TOOLS = 2


def _exists(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_peer_wakes'"
    ).fetchone() is not None


def _initialize(db):
    from wairu.sessions.swarm_inbox import enable_inbox

    enable_inbox(db)
    initialize_wakes(db)
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_wake_grants (
        id TEXT PRIMARY KEY, group_id TEXT NOT NULL, sender TEXT NOT NULL, recipient TEXT NOT NULL,
        budget TEXT NOT NULL REFERENCES budgets(id), activation_limit INTEGER NOT NULL,
        expires_at REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY(group_id,sender,recipient) REFERENCES swarm_peer_links(group_id,sender,recipient))""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_peer_wake_directions
                  ON swarm_peer_wake_grants(group_id,sender,recipient)""")
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_peer_wakes (
        wake INTEGER PRIMARY KEY REFERENCES swarm_wakes(sequence),
        grant_id TEXT NOT NULL REFERENCES swarm_peer_wake_grants(id),
        invocation TEXT NOT NULL UNIQUE, digest TEXT NOT NULL,
        sender_batch TEXT NOT NULL REFERENCES streams(id), sender_member INTEGER NOT NULL,
        sender_generation INTEGER NOT NULL)""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_peer_wake_sender
                  ON swarm_peer_wakes(sender_batch,sender_member,sender_generation)""")
    db.execute("""CREATE INDEX IF NOT EXISTS swarm_peer_wake_grant ON swarm_peer_wakes(grant_id)""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_native_wake_provenance
        BEFORE UPDATE OF destination ON swarm_wakes WHEN NEW.destination IS NOT NULL AND EXISTS(
          SELECT 1 FROM swarm_peer_wakes p WHERE p.wake=NEW.sequence AND NOT EXISTS(
            SELECT 1 FROM swarm_cross_peer_messages m WHERE m.message=NEW.message
              AND m.invocation=p.invocation))
        BEGIN SELECT RAISE(ABORT,'This wake requires native peer provenance'); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_native_wake_resume BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND coalesce(json_extract(NEW.body,'$.wake_protocol'),0)!=1
        AND EXISTS(SELECT 1 FROM swarm_wakes w JOIN swarm_peer_wakes p ON p.wake=w.sequence
                   WHERE w.destination=NEW.stream)
        BEGIN SELECT RAISE(ABORT,'This wake requires native peer recovery'); END""")


def require_wake_tools_on_resume(db):
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_wake_tools BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND coalesce(json_extract(NEW.body,'$.peer_wake_tools'),0)!=1
        AND EXISTS(SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.kind='batch.opened'
                   AND json_extract(e.body,'$.peer_wake_tools')=1)
        BEGIN SELECT RAISE(ABORT,'This batch requires its original native wake tools'); END""")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_guarded_wake_tools BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND coalesce(json_extract(NEW.body,'$.peer_wake_tools'),0)!=2
        AND EXISTS(SELECT 1 FROM events e WHERE e.stream=NEW.stream AND e.kind='batch.opened'
                   AND json_extract(e.body,'$.peer_wake_tools')=2)
        BEGIN SELECT RAISE(ABORT,'This batch requires its original guarded wake tools'); END""")


def next_peer_wake(journal, workspace, parent, group, *, guarded_transport):
    try:
        with journal.transaction() as db:
            if not _exists(db):
                return None
            row = db.execute(
                """SELECT w.id,g.budget,json_extract(e.body,'$.worker_transport') AS transport
                   FROM swarm_wakes w JOIN swarm_peer_wakes p ON p.wake=w.sequence
                   JOIN swarm_peer_wake_grants g ON g.id=p.grant_id
                   JOIN events e ON e.stream=w.source AND e.kind='batch.opened'
                   JOIN events sender ON sender.stream=p.sender_batch AND sender.seq=1 AND sender.kind='batch.opened'
                   WHERE w.workspace=? AND w.parent=? AND g.group_id=? AND w.destination IS NULL AND w.detail IS NULL
                   AND json_extract(sender.body,'$.nested_peer_group') IS NULL
                   AND json_extract(sender.body,'$.wake_ancestry.native_group') IS NULL
                   AND (json_extract(e.body,'$.worker_transport') IS NULL
                        OR json_extract(e.body,'$.worker_transport') = ?)
                   ORDER BY w.sequence LIMIT 1""",
                (workspace, parent, group, guarded_transport),
            ).fetchone()
            return dict(row) if row else None
    except (FileNotFoundError, UninitializedJournal):
        return None


def _used(db, grant):
    return db.execute(
        """SELECT COUNT(DISTINCT w.destination) FROM swarm_peer_wakes p
           JOIN swarm_wakes w ON w.sequence=p.wake WHERE p.grant_id=?""",
        (grant,),
    ).fetchone()[0]


def _public_grant(db, row):
    return {
        "id": row["id"], "group_id": row["group_id"], "sender": row["sender"],
        "recipient": row["recipient"], "budget_id": row["budget"],
        "activation_limit": row["activation_limit"], "activations": _used(db, row["id"]),
        "expires_at": row["expires_at"], "expired": time.time() >= row["expires_at"], "revoked": bool(row["revoked"]),
    }


def _check_grant(db, workspace, parent, grant, now, *, require_capacity=True):
    _group(db, workspace, parent, grant["group_id"], active=True)
    if grant["revoked"]:
        raise ValueError("Peer wake grant has been revoked")
    if now >= grant["expires_at"]:
        raise ValueError("Peer wake grant has expired")
    if require_capacity and _used(db, grant["id"]) >= grant["activation_limit"]:
        raise ValueError("Peer wake activation limit has been reached")


def _target_budget(db, workspace, batch):
    opened = db.execute(
        "SELECT body FROM events WHERE stream=? AND kind='batch.opened'", (batch,),
    ).fetchone()
    budget = json.loads(opened["body"]).get("budget_id")
    if budget and db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='budgets'"
    ).fetchone() and db.execute(
        "SELECT 1 FROM budgets WHERE id=? AND workspace=? AND cap>0 AND output_limit>0", (budget, workspace),
    ).fetchone():
        return budget
    raise ValueError("A native wake requires the reviewer's original finite spending budget")


def _validate_grant_limits(activation_limit, ttl_seconds):
    for value in (activation_limit, ttl_seconds):
        if type(value) is not int or not 1 <= value <= 2**63 - 1:
            raise ValueError("Wake activation count and lifetime must be positive integers")


def grant_peer_wake(journal, workspace, parent, group, sender, recipient, activation_limit, ttl_seconds):
    _validate_grant_limits(activation_limit, ttl_seconds)
    with journal.transaction(write=True) as db:
        group = _group(db, workspace, parent, group, active=True)["id"]
        _require_wake_link(db, group, sender, recipient)
        budget, _ = _wake_grant_basis(db, journal, workspace, parent, group, sender, recipient)
        return _insert_wake_grant(db, group, sender, recipient, budget, activation_limit, ttl_seconds)


def _require_wake_link(db, group, sender, recipient):
    if not db.execute(
        "SELECT 1 FROM swarm_peer_links WHERE group_id=? AND sender=? AND recipient=?",
        (group, sender, recipient),
    ).fetchone():
        raise ValueError("Link these reviewers before granting wake authority")


def _require_wake_scope(db, journal, workspace, parent, group, sender_batch, recipient_batch, recipient):
    require_link_scope(db, group, sender_batch, recipient_batch)
    if root := peer_tree(db, sender_batch, group):
        from wairu.sessions.swarm_nested import require_live_wake_root

        if _source_manifest(db, sender_batch).get("peer_wake_tools") != GUARDED_WAKE_TOOLS:
            raise ValueError("This sender's review admission did not grant peer wakes")
        birth = _source_manifest(db, member_ref(recipient)[0])
        if (birth.get("parent_effect") or {}).get("root_batch") != root:
            raise ValueError("A review tree wake requires an originally delegated recipient")
        require_live_wake_root(db, journal, workspace, parent, root)


def _wake_grant_basis(db, journal, workspace, parent, group, sender, recipient):
    sender_batch, _, _ = _enrolled_head(db, workspace, parent, group, sender)
    recipient_batch, _, _ = _enrolled_head(db, workspace, parent, group, recipient)
    _require_wake_scope(db, journal, workspace, parent, group, sender_batch, recipient_batch, recipient)
    batch, _, _, seal = _settled(db, workspace, parent, recipient)
    budget = _target_budget(db, workspace, batch)
    if _exists(db) and db.execute(
        """SELECT 1 FROM swarm_peer_wake_grants WHERE group_id=? AND sender=? AND recipient=?
           AND revoked=0 AND expires_at>?""",
        (group, sender, recipient, time.time()),
    ).fetchone():
        raise ValueError("Revoke the current wake grant before replacing it")
    return budget, seal


def _insert_wake_grant(db, group, sender, recipient, budget, activation_limit, ttl_seconds):
    _initialize(db)
    grant = uuid4().hex
    db.execute(
        """INSERT INTO swarm_peer_wake_grants
           (id,group_id,sender,recipient,budget,activation_limit,expires_at) VALUES(?,?,?,?,?,?,?)""",
        (grant, group, sender, recipient, budget, activation_limit, time.time() + ttl_seconds),
    )
    return _public_grant(db, db.execute("SELECT * FROM swarm_peer_wake_grants WHERE id=?", (grant,)).fetchone())


def group_wake_grants(db, group):
    if not _exists(db):
        return []
    return [_public_grant(db, row) for row in db.execute(
        """SELECT * FROM swarm_peer_wake_grants WHERE group_id=? ORDER BY sender,recipient,expires_at""", (group,),
    )]


def revoke_peer_wake(journal, workspace, parent, group, grant):
    with journal.transaction(write=True) as db:
        group = _group(db, workspace, parent, group)["id"]
        row = None
        if _exists(db):
            row = db.execute(
                "SELECT * FROM swarm_peer_wake_grants WHERE id=? AND group_id=?", (UUID(grant).hex, group),
            ).fetchone()
        if row is None:
            raise ValueError("Unknown wake grant in this peer group")
        db.execute("UPDATE swarm_peer_wake_grants SET revoked=1 WHERE id=?", (row["id"],))
        db.execute(
            """UPDATE swarm_wakes SET detail='Peer wake grant has been revoked'
               WHERE destination IS NULL AND sequence IN (SELECT wake FROM swarm_peer_wakes WHERE grant_id=?)""",
            (row["id"],),
        )
        return {**_public_grant(db, row), "revoked": True}


def block_revoked_group_wakes(db, group):
    if _exists(db):
        db.execute(
            """UPDATE swarm_wakes SET detail='Peer group has been revoked' WHERE destination IS NULL
               AND sequence IN (SELECT p.wake FROM swarm_peer_wakes p JOIN swarm_peer_wake_grants g
                                ON g.id=p.grant_id WHERE g.group_id=?)""",
            (group,),
        )


def _sender_grants(db, group, worker):
    if not _exists(db):
        return ()
    return db.execute(
        """SELECT * FROM swarm_peer_wake_grants WHERE group_id=? AND sender=?
           AND revoked=0 AND expires_at>? ORDER BY recipient""",
        (group, worker, time.time()),
    )


def discover_parked_peers(source, group, worker, *, guarded=None):
    with source.journal.transaction() as db:
        db.execute("BEGIN")
        if guarded:
            guarded.require_spend(db)
            if guarded.generation != source.generation:
                raise ValueError("Discover parked peers in the current generation")
        _group(db, source.workspace, source.parent, group, active=True)
        _sender_head(db, source, group, worker)
        targets = []
        for grant in _sender_grants(db, group, worker):
            if _used(db, grant["id"]) >= grant["activation_limit"]:
                continue
            recipient = grant["recipient"]
            try:
                _enrolled_head(db, source.workspace, source.parent, group, recipient)
                batch, member, generation, _ = _settled(db, source.workspace, source.parent, recipient)
                _require_wake_scope(db, source.journal, source.workspace, source.parent, group, source.batch, batch, recipient)
                if _target_budget(db, source.workspace, batch) != grant["budget"]:
                    continue
            except ValueError:
                continue
            targets.append({"worker_id": recipient, "target": f"{batch}/{member}", "generation": generation})
        return {"group_id": group, "recipients": targets}


def _actor(db, sequence):
    if not _exists(db):
        return None
    return db.execute(
        """SELECT g.*,p.invocation,p.digest,p.sender_batch,p.sender_member,p.sender_generation
           FROM swarm_peer_wakes p JOIN swarm_peer_wake_grants g ON g.id=p.grant_id WHERE p.wake=?""",
        (sequence,),
    ).fetchone()


def _provenance(actor):
    return {
        "grant_id": actor["id"],
        "sender": {"kind": "peer", "worker_id": actor["sender"], "batch_id": actor["sender_batch"],
                   "member": actor["sender_member"], "generation": actor["sender_generation"],
                   "group_id": actor["group_id"]},
    }


def actor_receipt(db, sequence):
    actor = _actor(db, sequence)
    return _provenance(actor) if actor is not None else {}


def pending_wakes_from(db, workspace, parent, batch):
    if not _exists(db):
        return ()
    rows = db.execute(
        """SELECT w.id,w.sequence,w.worker,w.source,w.member,w.generation,w.client_id,w.detail,
                  p.sender_member,p.sender_generation,g.group_id
           FROM swarm_peer_wakes p JOIN swarm_wakes w ON w.sequence=p.wake
           JOIN swarm_peer_wake_grants g ON g.id=p.grant_id
           WHERE p.sender_batch=? AND w.workspace=? AND w.parent=? AND w.destination IS NULL
           ORDER BY w.sequence""",
        (batch, workspace, parent),
    )
    return [(row["sender_member"], {
        "wake_id": row["id"], "wake_sequence": row["sequence"], "worker_id": row["worker"],
        "batch_id": row["source"], "member": row["member"], "generation": row["sender_generation"],
        "target_generation": row["generation"], "group_id": row["group_id"], "sequence": None,
        "message_id": row["client_id"], "state": "blocked" if row["detail"] else "queued",
        **({"detail": row["detail"]} if row["detail"] else {}),
    }) for row in rows]


def _queued_receipt(wake, actor):
    return {
        **_receipt(wake), **_provenance(actor), "state": "queued",
        "destination": None, "message_sequence": None, "detail": None,
    }


def queue_peer_wake(source, group, worker, request, wire_id, arguments, enabled, *, guarded=None):
    recipient, target, generation, text = (
        arguments[key] for key in ("worker", "target", "generation", "text")
    )
    validate_wake_address(recipient, target, generation, text)
    identity = contract_digest({
        "tool": WAKE_PEER_TOOL, "group": group, "worker": worker, "batch": source.batch,
        "member": source.member, "generation": guarded.generation if guarded else source.generation,
        "request": request, "call": wire_id,
    })
    digest = contract_digest(arguments)
    with source.journal.transaction(write=True) as db:
        if guarded:
            guarded.require_spend(db)
        else:
            _require_live_sender(db, source, group, worker, enabled)
        if not _exists(db):
            raise ValueError("Recipient is outside the directed wake grant")
        prior = db.execute(
            "SELECT w.* FROM swarm_wakes w JOIN swarm_peer_wakes p ON w.sequence=p.wake WHERE p.invocation=?",
            (identity,),
        ).fetchone()
        if prior:
            actor = _actor(db, prior["sequence"])
            if actor["digest"] != digest:
                raise JournalConflict("Conflicting replay of a native wake invocation")
            if guarded:
                return _queued_receipt(prior, actor)
            _check_grant(db, source.workspace, source.parent, actor, time.time(), require_capacity=False)
            return {**_receipt(prior), **_provenance(actor)}
        if guarded:
            if guarded.generation != source.generation:
                raise ValueError("The wake proposal belongs to an earlier generation")
            _require_live_sender(db, source, group, worker, enabled)
        grant = next((g for g in _sender_grants(db, group, worker) if g["recipient"] == recipient), None)
        if grant is None:
            raise ValueError("Recipient is outside the directed wake grant")
        _check_grant(db, source.workspace, source.parent, grant, time.time())
        _enrolled_head(db, source.workspace, source.parent, group, recipient)
        observed = _observed_head(db, source.workspace, source.parent, recipient, target, generation)
        _require_wake_scope(db, source.journal, source.workspace, source.parent, group, source.batch, observed[0], recipient)
        if _target_budget(db, source.workspace, observed[0]) != grant["budget"]:
            raise ValueError("The parked worker's budget differs from its wake grant")
        sent = db.execute(
            "SELECT COUNT(*) FROM swarm_peer_wakes WHERE sender_batch=? AND sender_member=? AND sender_generation=?",
            (source.batch, source.member, source.generation),
        ).fetchone()[0]
        pending = db.execute(
            """SELECT COUNT(*) FROM swarm_peer_wakes p JOIN swarm_wakes w ON w.sequence=p.wake
               WHERE w.source=? AND w.member=? AND w.generation=? AND w.destination IS NULL AND w.detail IS NULL""",
            observed[:3],
        ).fetchone()[0]
        if sent >= SENDER_LIMIT or pending >= PENDING_LIMIT:
            raise ValueError("Native wake message quota has been reached")
        wake = _queue(db, source.workspace, source.parent, recipient, "peer-wake:" + identity, observed, text)
        db.execute(
            """INSERT INTO swarm_peer_wakes
               (wake,grant_id,invocation,digest,sender_batch,sender_member,sender_generation) VALUES(?,?,?,?,?,?,?)""",
            (wake["sequence"], grant["id"], identity, digest, source.batch, source.member, source.generation),
        )
        actor = _actor(db, wake["sequence"])
        if guarded:
            db.execute("""CREATE TABLE IF NOT EXISTS swarm_guarded_peer_wakes (
                wake INTEGER PRIMARY KEY REFERENCES swarm_peer_wakes(wake),
                spend TEXT NOT NULL)""")
            db.execute(
                "INSERT INTO swarm_guarded_peer_wakes VALUES(?,?)",
                (wake["sequence"], json.dumps(guarded.spend)),
            )
            return _queued_receipt(wake, actor)
        return {**_receipt(wake), **_provenance(actor)}


def _require_live_sender(db, source, group, worker, enabled):
    _group(db, source.workspace, source.parent, group, active=True)
    if not enabled():
        raise ValueError("Peer group is inactive in this coordinator")
    _sender_head(db, source, group, worker)


def _guarded_wake_spend(db, sequence):
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_guarded_peer_wakes'"
    ).fetchone():
        row = db.execute("SELECT spend FROM swarm_guarded_peer_wakes WHERE wake=?", (sequence,)).fetchone()
        if row is not None:
            return json.loads(row["spend"])
    return None


def _check_pending_sender(db, journal, wake, actor, budget, now):
    from wairu.sessions.coding_pool import CodingPool
    from wairu.sessions.swarm_inbox import _stopped
    from wairu.sessions.swarm_nested import require_nested_message_target
    from wairu.sessions.swarm_routes import read_member_route

    workspace, parent = wake["workspace"], wake["parent"]
    _check_grant(db, workspace, parent, actor, now)
    if actor["budget"] != budget or wake["worker"] != actor["recipient"]:
        raise ValueError("The parked worker differs from its original wake grant")
    batch, member, _ = _enrolled_head(db, workspace, parent, actor["group_id"], actor["sender"])
    generation = actor["sender_generation"]
    if (batch, member) != (actor["sender_batch"], actor["sender_member"]):
        raise ValueError("The native wake sender moved after queueing")
    _require_wake_scope(db, journal, workspace, parent, actor["group_id"], batch, wake["source"], wake["worker"])
    require_nested_message_target(db, journal, batch)
    admission = json.loads(_member_admission(db, batch, member)["body"])
    if _stopped(db, batch, member, admission["generation"]):
        raise ValueError("The native wake sender's admitted attempt changed or stopped")
    source_manifest = _source_manifest(db, batch)
    if source_manifest.get("peer_wake_tools") == GUARDED_WAKE_TOOLS:
        spend = _guarded_wake_spend(db, wake["sequence"])
        if not spend or spend["budget"] != source_manifest["budget_id"] or admission["generation"] < generation:
            raise ValueError("The guarded wake sender has no matching spending proof")
        owner = f"swarm/{batch}/generation/{generation}/member/{member}"
        usage = {key: spend[key] for key in ("prompt_tokens", "completion_tokens")}
        route = read_member_route(source_manifest["member_routes"][member - 1])
        quote = None
        if isinstance(route, CodingPool):
            if not isinstance(key := spend.get("completion_key"), str):
                raise ValueError("The guarded wake sender has no pooled completion key")
            route.require_spend(spend, key)
            quote = route.quote(spend)
        BudgetLedger(journal, workspace).check_settled(
            db, spend["budget"], owner, spend["attempt"], spend["model"], usage, quote=quote,
        )
        return
    if admission["generation"] != generation:
        raise ValueError("The native wake sender's admitted attempt changed or stopped")
    result = db.execute(
        "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.result'",
        (batch, f"{generation}:result-{member}"),
    ).fetchone()
    if result and not json.loads(result["body"])["result"].get("ok"):
        raise ValueError("The native wake sender did not finish normally")


def activation_cohort(db, journal, pending, selected, budget, *, tree=None):
    now = time.time()
    eligible = []
    for wake in pending:
        actor = _actor(db, wake["sequence"])
        if actor is not None:
            root = peer_tree(db, actor["sender_batch"], actor["group_id"])
            if root != (tree["root_batch"] if tree else None):
                if wake["sequence"] == selected:
                    raise ValueError("The wake activation differs from the sender's review tree")
                continue
            try:
                _check_pending_sender(db, journal, wake, actor, budget, now)
            except ValueError as exc:
                if wake["sequence"] == selected:
                    raise
                db.execute("UPDATE swarm_wakes SET detail=? WHERE sequence=?", (str(exc), wake["sequence"]))
                continue
        eligible.append((wake, actor))
    return eligible


def record_native_delivery(db, inbox, wake, actor):
    db.execute(
        "INSERT INTO swarm_cross_peer_messages VALUES(?,?,?,?,?,?,?,?,?)",
        (inbox, actor["group_id"], actor["invocation"], actor["digest"], actor["sender"],
         actor["sender_batch"], actor["sender_member"], actor["sender_generation"], wake["worker"]),
    )
