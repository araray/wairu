"""Read saved edit receipts as they stood at one worker result."""

from dataclasses import replace
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.swarm_timeline import swarm_batch_events, swarm_reader, swarm_worker_turns
from wairu.sessions.swarm_view import WorkerResultRef
from wairu.sessions.swarm_worktrees import WorkerCheckout, member_worktrees
from wairu.sessions.turn_diff import format_turn_diff, select_edit_page, turn_edit_entries


def read_swarm_diff(journal, workspace, batch, member, *, generation=None, receipt=None, operation=None, page=1):
    """Read a member's journal prefix without opening its checkout or contacting a model."""
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            owner = swarm_reader(journal, db, workspace, batch)
            _, opening, events, starts = swarm_batch_events(db, owner, member)
            result = next((row for row in reversed(events) if row["kind"] == "member.result"
                           and row["member"] == member and (generation is None or row["generation"] == generation)), None)
            if result is None or (receipt is not None and receipt != result["sequence"]):
                raise ValueError("No matching saved result for this worker generation")
            ref = WorkerResultRef(batch, member, result["generation"], result["sequence"])
            bindings = member_worktrees(opening)
            if not bindings or not (binding := bindings[member - 1]):
                raise ValueError("This worker has no managed checkout")
            start = starts.get((member, ref.generation))
            if not start or "origin" not in start:
                raise ValueError("The worker result has no matching recorded start")

            # Use the receipt's position in this snapshot to exclude events appended
            # to the same worker stream by a later retry.
            cutoff = db.execute("SELECT rowid FROM events WHERE stream=? AND seq=?", (batch, ref.receipt)).fetchone()[0]
            edits = []
            turns = swarm_worker_turns(journal, db, owner, opening, starts, member, {}, before_event=cutoff)
            for _, origin, iteration, stream, _, worker in turns:
                if origin != start["origin"]:
                    continue
                through = db.execute("SELECT max(seq) FROM events WHERE stream=? AND rowid<?", (stream, cutoff)).fetchone()[0]
                if through is None:
                    continue
                worker = replace(worker, generation=ref.generation, checkout=WorkerCheckout(None, binding),
                                 steering=bool(opening.get("guarded_inputs") or (
                                     opening.get("worker_checkpoint") and opening.get("steering") == 1
                                 )),
                                 peer_effects=bool(opening.get("guarded_peer_effects")),
                                 compaction=opening.get("worker_compaction"))
                turn = worker.turn(iteration)
                turn.load_in(db, through=through)
                edits.extend(({**entry, "turn_id": stream, "iteration": iteration}, diff)
                             for entry, diff in turn_edit_entries(turn, offset=len(edits)))
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded swarm journal in this workspace") from None

    return {**ref.coordinates(), "state": result["outcome"],
            "worktree": binding["assignment"], "checkout": binding["path"],
            "operations": [entry for entry, _ in edits], "selected": select_edit_page(edits, operation, page)}


def format_swarm_diff(report, *, prefix="wairu swarm", inventory=True):
    scope = f"Worker {report['member']} · generation {report['generation']} · result #{report['receipt']}"
    command = (f"{prefix} diff {report['batch_id']} {report['member']} --generation {report['generation']} "
               f"--receipt {report['receipt']}")
    return format_turn_diff(report, Path(report["checkout"]), heading=f"{scope} · {report['state']}",
                            command=command, inventory=inventory)
