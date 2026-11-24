"""Join a saved worker query in a handoff to its original inbox delivery."""

import json
from collections import Counter

from wairu.sessions.coding_handoff import POLICY, _event
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_continuations import continuation_records, stable_worker_chain

MAX_ARCHIVED_INPUTS = 32


def record_input_occurrences(db, session, turn, attempt, instructions, query):
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_input_occurrences (
        message INTEGER NOT NULL, generation INTEGER NOT NULL,
        turn TEXT NOT NULL REFERENCES streams(id), attempt INTEGER NOT NULL,
        session TEXT NOT NULL, query_id TEXT NOT NULL, query_digest TEXT NOT NULL,
        PRIMARY KEY(session,message,generation,query_id),
        FOREIGN KEY(message,generation) REFERENCES swarm_deliveries(message,generation))""")
    db.execute("CREATE INDEX IF NOT EXISTS swarm_input_query_id ON swarm_input_occurrences(session,query_id)")
    digest = contract_digest({"text": query.content})
    db.executemany(
        "INSERT INTO swarm_input_occurrences VALUES(?,?,?,?,?,?,?)",
        [(item["sequence"], attempt["worker_generation"], turn, attempt["sequence"], session, query.id, digest)
         for item in instructions],
    )


def _has_occurrences(db):
    return db.execute("SELECT 1 FROM sqlite_schema WHERE name='swarm_input_occurrences' AND type='table'").fetchone() is not None


def inherit_input_occurrences(worker, history, original, copied):
    """Map occurrence IDs through the position-verified copy of an admitted prefix."""
    with worker.journal.transaction(write=True) as db:
        if not _has_occurrences(db):
            return
        rows = db.execute("SELECT * FROM swarm_input_occurrences WHERE session=?", (history["session_id"],)).fetchall()
        if not rows:
            return
        worker.require_current(db)
        queries = {source.id: target for source, target in zip(original, copied, strict=True) if source.role == "user"}
        records = []
        for row in rows:
            target = queries.get(row["query_id"])
            if target is None or contract_digest({"text": target.content}) != row["query_digest"]:
                continue
            records.append((row["message"], row["generation"], row["turn"], row["attempt"], worker.session,
                            target.id, row["query_digest"]))
        db.executemany("INSERT OR IGNORE INTO swarm_input_occurrences VALUES(?,?,?,?,?,?,?)", records)


def _handoff_queries(body):
    covered = set(body["source_ids"])
    queries = {}
    for line in body["text"].split("\n"):
        if not line.startswith('{"source":'):
            continue
        item = json.loads(line)
        if item.get("role") == "user" and isinstance(item.get("text"), str) and item["source"] in covered:
            if item["source"] in queries:
                raise ValueError("The archived user occurrence is ambiguous")
            queries[item["source"]] = contract_digest({"text": item["text"]})
    return queries


def _lineage_positions(db, worker, manifest):
    sources = continuation_records(manifest)
    here = f"{worker.batch}/{worker.member}"
    stable = sources[worker.member - 1]["agent_id"] if worker.member <= len(sources) else here
    chain = stable_worker_chain(db, worker.workspace, worker.parent, stable)
    scope = [location.id for location in chain]
    return scope[:scope.index(here) + 1]


def _original_delivery(db, worker, row):
    from wairu.sessions.swarm_streams import GUARDED_WAKE_INPUTS, RecordedWorker

    opening, manifest, start = (json.loads(row[field]) for field in ("opening", "manifest", "start"))
    batch, member, origin, iteration = (opening["worker"][field] for field in ("batch", "member", "origin", "iteration"))
    generation = row["generation"]
    original = RecordedWorker(
        worker.journal, worker.workspace, worker.parent, batch, member, generation, origin,
        opening.get("budget_id"), None,
        forked=bool(manifest.get("fork") or member <= len(continuation_records(manifest))),
        wake_inputs=manifest.get("guarded_wake_inputs") == GUARDED_WAKE_INPUTS,
    )
    if (
        (batch, member) != (row["batch"], row["member"]) or generation != start["worker_generation"]
        or opening["llmcore_session_id"] != original.session or original.turn_id(iteration) != row["turn"]
    ):
        raise ValueError("The archived delivery differs from its worker turn")
    proof = original.turn(iteration).trace_input_delivery(db, start, limit=MAX_ARCHIVED_INPUTS)
    [entry] = [item for item in proof["entries"] if item["sequence"] == row["message"] and item["state"] == "delivered"]
    return {
        **entry, "batch_id": batch, "member": member, "turn_id": row["turn"], "attempt_sequence": row["attempt"],
    }


def inspect_handoff_inputs(db, worker, manifest, pin, *, publishing_turn=None):
    """Return typed, verified pointers while keeping query text and hashes private."""
    if not _has_occurrences(db) or db.execute(
        "SELECT 1 FROM swarm_input_occurrences WHERE session=? LIMIT 1", (worker.session,),
    ).fetchone() is None:
        return None
    sequence, body = _event(db, worker.workspace, worker.parent, worker.session, sequence=pin["sequence"])
    if (body is None or body.get("source_session") != worker.session or body.get("policy") != POLICY
            or contract_digest(body) != pin["proposal"]
            or (publishing_turn is not None and body.get("automatic", {}).get("turn") != publishing_turn)):
        raise ValueError("The admitted handoff differs from its history cut")
    queries = _handoff_queries(body)
    if not queries:
        return None
    positions = _lineage_positions(db, worker, manifest)
    rows = db.execute(
        """SELECT x.*, m.batch,m.member, o.body AS opening,b.body AS manifest,e.body AS start
           FROM json_each(?) q JOIN swarm_input_occurrences x ON x.query_id=q.value
           JOIN swarm_messages m ON m.seq=x.message
           JOIN json_each(?) p ON p.value=m.batch || '/' || m.member
           JOIN streams s ON s.id=x.turn AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
           JOIN events o ON o.stream=x.turn AND o.seq=1 AND o.kind='turn.opened'
           JOIN events b ON b.stream=m.batch AND b.seq=1 AND b.kind='batch.opened'
           JOIN events e ON e.stream=x.turn AND e.seq=x.attempt AND e.kind='attempt.started'
           WHERE x.session=? ORDER BY x.message LIMIT ?""",
        (json.dumps(list(queries)), json.dumps(positions), worker.workspace, worker.parent, worker.session,
         MAX_ARCHIVED_INPUTS + 1),
    ).fetchall()
    if not rows:
        return None
    entries, unavailable = [], False
    counts = Counter(row["message"] for row in rows)
    for row in rows[:MAX_ARCHIVED_INPUTS]:
        try:
            if counts[row["message"]] != 1 or row["query_digest"] != queries[row["query_id"]]:
                raise ValueError("The archived input differs from its saved query")
            entries.append(_original_delivery(db, worker, row))
        except (KeyError, TypeError, ValueError):
            unavailable = True
    return {
        "handoff_sequence": sequence, "entries": entries, "unavailable": unavailable,
        "truncated": len(rows) > MAX_ARCHIVED_INPUTS,
    }
