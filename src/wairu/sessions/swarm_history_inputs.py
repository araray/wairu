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


def steered_opening_message(turn, messages, *, required=False):
    """Find the exact saved user message when steering supplied the entire turn."""
    rows = []
    with turn.journal.transaction() as db:
        if _has_occurrences(db):
            rows = db.execute("""SELECT DISTINCT x.query_id,x.query_digest FROM swarm_input_occurrences x
                JOIN swarm_deliveries d ON d.message=x.message AND d.generation=x.generation AND d.delivered=1
                JOIN events e ON e.stream=x.turn AND e.seq=x.attempt AND e.kind='attempt.started'
                WHERE x.turn=? AND x.session=? AND json_extract(e.body,'$.step')=0""",
                (turn.id, turn.opened["llmcore_session_id"])).fetchall()
    if not rows and not required:
        return None
    if len(rows) == 1:
        query = rows[0]
        matches = [message for message in messages if message.id == query["query_id"]]
        if len(matches) == 1:
            message = matches[0]
            if (message.role == "user" and isinstance(message.content, str) and message.content
                    and contract_digest({"text": message.content}) == query["query_digest"]):
                return message
    from wairu.sessions.coding_receipts import UnsettledTurn

    detail = ("The saved opening instruction differs from its delivery receipt" if rows
              else "The saved opening instruction is unavailable")
    raise UnsettledTurn("worker_input_changed", detail)


def inherit_input_occurrences(worker, history, original, copied):
    """Map occurrence IDs through the position-verified copy of an admitted prefix."""
    with worker.journal.transaction(write=True) as db:
        if not _has_occurrences(db):
            return
        rows = db.execute("SELECT * FROM swarm_input_occurrences WHERE session=?", (history["session_id"],)).fetchall()
        if not rows:
            return
        worker.require_current(db)
        db.execute("""CREATE TABLE IF NOT EXISTS swarm_copied_input_positions (
            session TEXT NOT NULL, message INTEGER NOT NULL, generation INTEGER NOT NULL,
            query_id TEXT NOT NULL, position INTEGER NOT NULL, prefix_digest TEXT NOT NULL,
            PRIMARY KEY(session,message,generation,query_id),
            FOREIGN KEY(session,message,generation,query_id)
                REFERENCES swarm_input_occurrences(session,message,generation,query_id))""")
        db.execute("""CREATE INDEX IF NOT EXISTS swarm_copied_input_position
                      ON swarm_copied_input_positions(session,position)""")
        queries = {source.id: (position, target) for position, (source, target) in enumerate(
            zip(original, copied, strict=True), 1,
        ) if source.role == target.role == "user"}
        records, positions = [], []
        for row in rows:
            if (entry := queries.get(row["query_id"])) is None:
                continue
            position, target = entry
            if contract_digest({"text": target.content}) != row["query_digest"]:
                continue
            records.append((row["message"], row["generation"], row["turn"], row["attempt"], worker.session,
                            target.id, row["query_digest"]))
            positions.append((worker.session, row["message"], row["generation"], target.id, position, history["digest"]))
        db.executemany("INSERT OR IGNORE INTO swarm_input_occurrences VALUES(?,?,?,?,?,?,?)", records)
        db.executemany("INSERT OR IGNORE INTO swarm_copied_input_positions VALUES(?,?,?,?,?,?)", positions)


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


def _input_rows(db, worker, lineage, occurrence_keys, *, copied=False):
    if copied:
        fields = ", cp.position AS prefix_position, cp.prefix_digest"
        source = """JOIN swarm_copied_input_positions cp ON cp.position=q.value
                    JOIN swarm_input_occurrences x USING(session,message,generation,query_id)"""
    else:
        fields = ""
        source = "JOIN swarm_input_occurrences x ON x.query_id=q.value"
    return db.execute(
        f"""SELECT x.*, m.batch,m.member, o.body AS opening,b.body AS manifest,e.body AS start {fields}
           FROM json_each(?) q {source}
           JOIN swarm_messages m ON m.seq=x.message
           JOIN json_each(?) p ON p.value=m.batch || '/' || m.member
           JOIN streams s ON s.id=x.turn AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
           JOIN events o ON o.stream=x.turn AND o.seq=1 AND o.kind='turn.opened'
           JOIN events b ON b.stream=m.batch AND b.seq=1 AND b.kind='batch.opened'
           JOIN events e ON e.stream=x.turn AND e.seq=x.attempt AND e.kind='attempt.started'
           WHERE x.session=? ORDER BY x.message LIMIT ?""",
        (json.dumps(list(occurrence_keys)), json.dumps(lineage), worker.workspace, worker.parent, worker.session,
         MAX_ARCHIVED_INPUTS + 1),
    ).fetchall()


def inspect_copied_inputs(db, worker, manifest, positions):
    """Join sampled positions from a continuation to its original delivered inputs."""
    sources = continuation_records(manifest)
    if worker.member > len(sources) or not db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='swarm_copied_input_positions' AND type='table'",
    ).fetchone():
        return None
    prefix = sources[worker.member - 1]["history"]
    rows = _input_rows(db, worker, _lineage_positions(db, worker, manifest)[:-1], positions, copied=True)
    if not rows:
        return None
    entries, unavailable = [], False
    counts = Counter(row["message"] for row in rows)
    for row in rows[:MAX_ARCHIVED_INPUTS]:
        try:
            if counts[row["message"]] != 1 or row["prefix_digest"] != prefix["digest"]:
                raise ValueError("The input differs from its copied prefix")
            entries.append({"prefix_position": row["prefix_position"], **_original_delivery(db, worker, row)})
        except (KeyError, TypeError, ValueError):
            unavailable = True
    return {"entries": entries, "unavailable": unavailable, "truncated": len(rows) > MAX_ARCHIVED_INPUTS}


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
    rows = _input_rows(db, worker, _lineage_positions(db, worker, manifest), queries)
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
