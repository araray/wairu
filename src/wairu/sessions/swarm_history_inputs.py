"""Join a saved worker query in a handoff to its original inbox delivery."""

import json
from collections import Counter
from itertools import pairwise

from wairu.sessions.coding_handoff import POLICY, _event
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_continuations import continuation_records, stable_worker_chain
from wairu.sessions.swarm_inbox import _cross_peer_fields, message_source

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
    from wairu.sessions.coding_receipts import UnsettledTurn

    rows = []
    with turn.journal.transaction() as db:
        if _has_occurrences(db):
            db.execute("BEGIN")
            rows = db.execute("""SELECT DISTINCT x.query_id,x.query_digest,e.body AS attempt FROM swarm_input_occurrences x
                JOIN swarm_deliveries d ON d.message=x.message AND d.generation=x.generation AND d.delivered=1
                JOIN events e ON e.stream=x.turn AND e.seq=x.attempt AND e.kind='attempt.started'
                WHERE x.turn=? AND x.session=? AND json_extract(e.body,'$.step')=0""",
                (turn.id, turn.opened["llmcore_session_id"])).fetchall()
            if turn.pin_wake_assignment and len(rows) == 1:
                try:
                    attempt = json.loads(rows[0]["attempt"])
                    count = len(attempt["guarded_input"]["sequences"])
                    proof = turn.trace_input_delivery(db, attempt, limit=count)
                    if len(proof["entries"]) != count or any(row["state"] != "delivered" for row in proof["entries"]):
                        raise ValueError("Incomplete wake delivery")
                except (KeyError, TypeError, ValueError) as exc:
                    raise UnsettledTurn("worker_input_changed", "The saved wake input lost its delivery receipt") from exc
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


def _worker_lineage(db, worker, manifest):
    sources = continuation_records(manifest)
    here = f"{worker.batch}/{worker.member}"
    stable = sources[worker.member - 1]["agent_id"] if worker.member <= len(sources) else here
    chain = stable_worker_chain(db, worker.workspace, worker.parent, stable)
    return chain[:[location.id for location in chain].index(here) + 1]


def _original_delivery(db, worker, row):
    from wairu.sessions.swarm_streams import GUARDED_WAKE_INPUTS, RecordedWorker

    if any(row[field] is None for field in ("opening", "manifest", "start")):
        raise ValueError("The saved input is missing its scoped worker delivery")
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
    limit = len(start["guarded_input"].get("sequences", ())) or 1
    proof = original.turn(iteration).trace_input_delivery(db, start, limit=limit)
    [entry] = [item for item in proof["entries"] if item["sequence"] == row["message"] and item["state"] == "delivered"]
    return {
        **entry, "batch_id": batch, "member": member, "turn_id": row["turn"], "attempt_sequence": row["attempt"],
    }


def earlier_operator_instructions(db, worker, iteration):
    """Read confirmed owner instructions from closed turns of this worker's lineage."""
    if not _has_occurrences(db):
        return []
    opening = db.execute(
        "SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (worker.batch,),
    ).fetchone()
    lineage = _worker_lineage(db, worker, json.loads(opening["body"]))
    positions = [
        [previous.batch, previous.member, successor.source["history"]["session_id"], successor.source["generation"]]
        for previous, successor in pairwise(lineage)
    ]
    positions.append([worker.batch, worker.member, worker.session, worker.generation])
    fields, join = _cross_peer_fields(db)
    rows = db.execute(
        f"""SELECT x.*,m.*,o.body AS opening,b.body AS manifest,e.body AS start,
            json_extract(o.body,'$.llmcore_session_id') AS source_session,
            json_extract(o.body,'$.prompt') AS source_prompt,
            json_extract(e.body,'$.step') AS source_step{fields}
            FROM json_each(?) p
            JOIN swarm_input_occurrences x ON x.session=json_extract(p.value,'$[2]')
              AND x.generation<=json_extract(p.value,'$[3]')
            JOIN swarm_messages m ON m.seq=x.message AND m.batch=json_extract(p.value,'$[0]')
              AND m.member=json_extract(p.value,'$[1]') {join}
            JOIN streams s ON s.id=x.turn AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
            LEFT JOIN events o ON o.stream=x.turn AND o.seq=1 AND o.kind='turn.opened'
            LEFT JOIN events b ON b.stream=m.batch AND b.seq=1 AND b.kind='batch.opened'
            LEFT JOIN events e ON e.stream=x.turn AND e.seq=x.attempt AND e.kind='attempt.started'
            WHERE (m.batch<>? OR o.body IS NULL OR json_extract(o.body,'$.worker.iteration')<?)
            AND EXISTS(SELECT 1 FROM events c WHERE c.stream=x.turn AND c.kind='turn.closed')
            ORDER BY x.message""",
        (json.dumps(positions), worker.workspace, worker.parent, worker.batch, iteration),
    )
    retained = []
    for row in rows:
        if message_source(row):
            continue
        if row["source_session"] != row["session"]:
            raise ValueError("A prior worker instruction differs from its source session")
        proof = _original_delivery(db, worker, row)
        # The source's steering-only assignment belongs to that turn.
        if row["source_step"] == 0 and row["source_prompt"] == "":
            continue
        if proof.get("source") or (retained and row["message"] <= retained[-1]["sequence"]):
            raise ValueError("A prior worker instruction differs from its confirmed delivery")
        retained.append({"sequence": row["message"], "text": row["text"]})
    return retained


def _input_rows(db, worker, lineage, occurrence_keys, *, copied=False):
    selected = json.dumps(list(occurrence_keys)) if occurrence_keys is not None else None
    if copied:
        fields = ", cp.position AS prefix_position, cp.prefix_digest"
        source = """swarm_copied_input_positions cp
                    JOIN swarm_input_occurrences x USING(session,message,generation,query_id)"""
        matches = "(? IS NULL OR cp.position IN (SELECT value FROM json_each(?)))"
        selection = (selected, selected)
    else:
        fields = ""
        source = "swarm_input_occurrences x"
        matches = "x.query_id IN (SELECT value FROM json_each(?))"
        selection = (selected,)
    # Keep the saved occurrence visible when a row needed to verify its
    # delivery is missing. Only a complete, in-scope join can yield a receipt.
    return db.execute(
        f"""SELECT x.*, m.batch,m.member, o.body AS opening,b.body AS manifest,e.body AS start {fields}
           FROM {source}
           LEFT JOIN swarm_messages m ON m.seq=x.message
           LEFT JOIN json_each(?) p ON p.value=m.batch || '/' || m.member
           LEFT JOIN streams s ON s.id=x.turn AND s.workspace=? AND s.parent=? AND s.category='swarm-turn'
           LEFT JOIN events o ON o.stream=s.id AND o.seq=1 AND o.kind='turn.opened'
           LEFT JOIN events b ON b.stream=m.batch AND p.value IS NOT NULL AND b.seq=1 AND b.kind='batch.opened'
           LEFT JOIN events e ON e.stream=s.id AND e.seq=x.attempt AND e.kind='attempt.started'
           WHERE x.session=? AND {matches} ORDER BY x.message LIMIT ?""",
        (json.dumps(lineage), worker.workspace, worker.parent, worker.session, *selection,
         MAX_ARCHIVED_INPUTS + 1),
    ).fetchall()


def inspect_copied_inputs(db, worker, manifest, positions=None):
    """Join copied prefix positions to their original delivered inputs."""
    sources = continuation_records(manifest)
    if worker.member > len(sources) or not db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='swarm_copied_input_positions' AND type='table'",
    ).fetchone():
        return None
    prefix = sources[worker.member - 1]["history"]
    lineage = [position.id for position in _worker_lineage(db, worker, manifest)[:-1]]
    rows = _input_rows(db, worker, lineage, positions, copied=True)
    if not rows:
        return None
    entries, unavailable = [], False
    counts = Counter(row["message"] for row in rows)
    for row in rows[:MAX_ARCHIVED_INPUTS]:
        try:
            if (counts[row["message"]] != 1 or row["prefix_digest"] != prefix["digest"]
                    or type(row["prefix_position"]) is not int or not 0 < row["prefix_position"] <= prefix["messages"]):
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
    lineage = [position.id for position in _worker_lineage(db, worker, manifest)]
    rows = _input_rows(db, worker, lineage, queries)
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
