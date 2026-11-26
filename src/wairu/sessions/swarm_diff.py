"""Read saved edit receipts as they stood at one worker result."""

from dataclasses import replace
from pathlib import Path

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.swarm_timeline import swarm_batch_events, swarm_reader, swarm_worker_turns
from wairu.sessions.swarm_view import WorkerResultRef
from wairu.sessions.swarm_worktrees import WorkerCheckout, member_worktrees
from wairu.sessions.turn_diff import format_turn_diff, select_edit_page, turn_edit_entries

SWARM_DIFF_READ = "swarm.diff"
SWARM_DIFF_PAGE = "swarm.diff.page"
SWARM_DIFF_SCHEMA = "wairu.swarm.diff.v1"


def _edit_snapshot(journal, workspace, batch, member, generation, receipt):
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

    scope = {"schema": SWARM_DIFF_SCHEMA, **ref.coordinates(), "state": result["outcome"],
             "worktree": binding["assignment"], "checkout": binding["path"]}
    return scope, edits, opening.get("budget_id")


def read_swarm_diff(journal, workspace, batch, member, *, generation=None, receipt=None, operation=None, page=1):
    """Read a member's journal prefix without opening its checkout or contacting a model."""
    scope, edits, _ = _edit_snapshot(journal, workspace, batch, member, generation, receipt)
    return {**scope, "operations": [entry for entry, _ in edits], "selected": select_edit_page(edits, operation, page)}


def read_swarm_edit(journal, workspace, batch, member, generation, operation, *, receipt=None):
    """Read one unpaginated saved preview for an explicitly selected council input."""
    scope, edits, budget = _edit_snapshot(journal, workspace, batch, member, generation, receipt)
    if not 1 <= operation <= len(edits):
        raise ValueError("No edit at that operation number")
    entry, diff = edits[operation - 1]
    if not diff:
        raise ValueError("This operation has no saved text diff")
    return scope, entry, diff, budget


def decode_swarm_diff(report, ref: WorkerResultRef, *, operation=None, page=1):
    """Check the exact receipt and the fields used by the attached diff renderer."""
    error = "The host returned a different worker diff."
    expected = {"schema": SWARM_DIFF_SCHEMA, **ref.coordinates()}
    if (not isinstance(report, dict) or any(type(report.get(key)) is not type(value) or report[key] != value
                                            for key, value in expected.items())
            or report.get("state") not in ("completed", "failed", "cancelled")
            or not isinstance(report.get("checkout"), str) or not Path(report["checkout"]).is_absolute()
            or not isinstance(rows := report.get("operations"), list)):
        raise ValueError(error)
    for index, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or type(row.get("operation")) is not int or row["operation"] != index
                or any(not isinstance(row.get(key), str) for key in ("tool", "state"))
                or not isinstance(files := row.get("files"), list)
                or any(not isinstance(file, dict) or not isinstance(file.get("path"), str)
                       or not isinstance(file.get("state"), str) for file in files)):
            raise ValueError(error)
    selected = report.get("selected")
    if not rows and selected is None and operation is None and page == 1:
        return report
    if (not isinstance(selected, dict) or type(index := selected.get("operation")) is not int
            or not 1 <= index <= len(rows) or (operation is not None and index != operation)
            or {key: value for key, value in selected.items() if key not in ("page", "page_count", "reviewed_diff")}
               != rows[index - 1]
            or type(selected.get("page")) is not int or selected["page"] != page
            or type(selected.get("page_count")) is not int or not 1 <= page <= selected["page_count"]
            or type(selected.get("iteration")) is not int or selected["iteration"] < 0
            or type(selected.get("step")) is not int or selected["step"] < 0
            or any(key not in selected or (selected[key] is not None and (type(selected[key]) is not int or selected[key] < 1))
                   for key in ("review_sequence", "approval_sequence", "effect_sequence", "result_sequence"))
            or "reviewed_diff" not in selected
            or (selected["reviewed_diff"] is not None and not isinstance(selected["reviewed_diff"], str))):
        raise ValueError(error)
    return report


def format_swarm_diff(report, *, prefix="wairu swarm", inventory=True):
    scope = f"Worker {report['member']} · generation {report['generation']} · result #{report['receipt']}"
    command = (f"{prefix} diff {report['batch_id']} {report['member']} --generation {report['generation']} "
               f"--receipt {report['receipt']}")
    return format_turn_diff(report, Path(report["checkout"]), heading=f"{scope} · {report['state']}",
                            command=command, inventory=inventory)
