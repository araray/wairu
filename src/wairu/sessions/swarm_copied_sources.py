"""Resolve copied native evidence through admitted Swarm continuations."""

import json
from itertools import pairwise


def copied_source_turns(db, turn, limit):
    from wairu.sessions.swarm_history_inputs import _worker_lineage

    worker = turn.worker
    if not worker.forked or worker.checkout is None or not limit:
        return []
    manifest = db.execute(
        "SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (worker.batch,),
    ).fetchone()
    lineage = _worker_lineage(db, worker, json.loads(manifest["body"]))
    copies = [
        {"batch": source.batch, "member": source.member, "destination": destination.batch,
         "generation": destination.source["generation"], "history": destination.source["history"]}
        for source, destination in pairwise(lineage)
    ]
    if not copies:
        return []
    return db.execute("""
        SELECT origin.id, settled.seq AS through, json_extract(admitted.body,'$.worker.iteration') AS iteration,
               json_extract(copy.value,'$.history') AS copied_history, admitted.body AS opening,
               batch.body AS source_manifest, json_extract(copy.value,'$.generation') AS generation
        FROM json_each(?) copy
        JOIN events batch ON batch.stream=json_extract(copy.value,'$.batch')
            AND batch.seq=1 AND batch.kind='batch.opened'
        JOIN events transfer ON transfer.stream=json_extract(copy.value,'$.destination')
            AND transfer.seq=1 AND transfer.kind='batch.opened'
        JOIN events current ON current.stream=? AND current.seq=1 AND current.kind='turn.opened'
        JOIN events start ON start.stream=batch.stream AND start.kind='member.started'
            AND start.command=json_extract(copy.value,'$.generation') || ':start-' || json_extract(copy.value,'$.member')
        JOIN streams origin ON origin.workspace=? AND origin.parent=? AND origin.category='swarm-turn'
        JOIN events admitted ON admitted.stream=origin.id AND admitted.seq=1 AND admitted.kind='turn.opened'
        JOIN events settled ON settled.stream=origin.id AND settled.kind='turn.closed' AND settled.rowid<transfer.rowid
        WHERE json_extract(admitted.body,'$.worker.batch')=batch.stream
          AND json_extract(admitted.body,'$.worker.member')=json_extract(copy.value,'$.member')
          AND json_extract(admitted.body,'$.worker.origin')=json_extract(start.body,'$.stream_origin')
          AND json_extract(admitted.body,'$.llmcore_session_id')=json_extract(copy.value,'$.history.session_id')
          AND json_type(admitted.body,'$.worker.engine') IS NULL
          AND json_remove(json_extract(admitted.body,'$.worker.worktree'),'$.checkpoint')
              =json_remove(json_extract(current.body,'$.worker.worktree'),'$.checkpoint')
        ORDER BY settled.rowid DESC LIMIT ?
    """, (json.dumps(copies), turn.id, worker.workspace, worker.parent, limit)).fetchall()


async def copied_exchanges(client, session, candidates):
    """Map original native requests to the verified destination message positions."""
    from llmcore.context.messages import tool_exchange_spans

    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.swarm_history import content_digest, conversation, read_review_prefix

    histories = {row["copied_history"] for row in candidates if row["copied_history"]}
    if not histories:
        return {}
    current = conversation(session)
    exchanges = {}
    for recorded in sorted(histories):
        history = json.loads(recorded)
        copied = current[:history["messages"]]
        try:
            _, original = await read_review_prefix(client, history)
            if len(copied) != len(original) or content_digest(copied) != history["digest"]:
                raise ValueError("The destination prefix does not match")
        except ValueError as exc:
            raise UnsettledTurn("worker_input_changed", "The copied worker source history could not be verified") from exc
        exchanges[history["session_id"]] = {
            original[start].id: [copied[start].model_copy(update={"id": original[start].id}), *copied[start + 1:end]]
            for start, end in tool_exchange_spans(original) if end > start + 1
        }
    return exchanges


def copied_worker_receipts(turn, row):
    from wairu.sessions.swarm_continuations import continuation_records
    from wairu.sessions.swarm_receipts import recorded_worker_for_inspection
    from wairu.sessions.swarm_routes import manifest_routes
    from wairu.sessions.swarm_worktrees import member_worktrees, required_edit_members

    manifest = json.loads(row["source_manifest"])
    opening = json.loads(row["opening"])
    identity = opening["worker"]
    member = identity["member"]
    routes = manifest_routes(manifest)
    worktree = member_worktrees(manifest)[member - 1]
    worker = recorded_worker_for_inspection(
        turn.journal, turn.workspace, identity["batch"], manifest,
        {"ordinal": member, "generation": row["generation"], "stream_origin": identity["origin"],
         "required_edit": member in required_edit_members(manifest),
         "required_reads": manifest["member_required_reads"][member - 1] if "member_required_reads" in manifest else ()},
        routes[member - 1] if routes else None, len(continuation_records(manifest)),
        manifest.get("worker_compaction"), worktree,
    )
    original = worker.turn(identity["iteration"])
    if original.id != row["id"] or worker.session != opening["llmcore_session_id"]:
        raise ValueError("The copied evidence differs from its admitted worker turn")
    return original
