"""Preview or publish the exact checkout sealed by a writable swarm worker."""

from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_view import select_worker_attempt, worker_result_ref
from wairu.sessions.swarm_worktrees import member_worktrees, worker_settlement
from wairu.sessions.worktree_commits import WorkerCommit, check_commit_source
from wairu.sessions.worktrees import Worktrees


def commit_worker_result(journal, workspace, batch, member, *, generation=None, receipt=None, expected=None):
    """Prepare a read-only preview, or apply the exact preview to the assignment branch."""
    batch = UUID(batch).hex
    worktrees = Worktrees(journal, Path(workspace))
    with worktrees.coordinator.claim():
        roster = read_swarm(journal, workspace, batch, include_result_sequences=True)
        current, result = select_worker_attempt(roster, member, generation)
        ref = worker_result_ref(batch, member, result)
        if ref is None or (receipt is not None and ref.receipt != receipt):
            raise ValueError("No matching saved result for this worker generation")
        stream = uuid5(NAMESPACE_URL, f"wairu:swarm-commit:{batch}:{member}:{ref.generation}:{ref.receipt}").hex
        commit = WorkerCommit(worktrees, stream, "swarm")
        operation, published = commit.saved(batch, member)
        if operation is not None:
            proposal = operation["preview"]
            if expected is not None and expected != contract_digest(proposal):
                raise ValueError("The commit preview changed. Open it again.")
            if published:
                if expected is not None:
                    commit.saved(batch, member, reconcile=True)
                return _report(proposal, "committed", operation["head"])

        if result is not current or current["state"] != "completed" or current.get("continued_as"):
            raise ValueError("Choose the current successful writer that still owns its assignment")
        with journal.transaction() as db:
            db.execute("BEGIN")
            opening = next(journal.replay_in(db, workspace, "swarm", batch, through=1))
            bindings = member_worktrees(opening["body"])
            if not bindings or not (binding := bindings[member - 1]):
                raise ValueError("This worker has no managed worktree")
            if binding["common"] != str(worktrees.common):
                raise ValueError("The worker's assignment belongs to another Git repository")
            checkpoint = worker_settlement(binding, current["result"])
            source = {"batch": batch, "member": member, "generation": ref.generation, "receipt": ref.receipt,
                      "workspace": workspace, "checkpoint": checkpoint}
            check_commit_source(db, binding["assignment"], source)

        if operation is None:
            _, paths = commit.candidate(binding, source, preview=True)
            proposal = {
                "source": source, "assignment": binding["assignment"], "checkout": binding["path"],
                "branch": binding["branch"], "paths": paths,
                "message": f"Swarm worker {member} ({batch[:8]}, generation {ref.generation})",
            }
        if expected is None:
            return _report(proposal, "ready" if operation is None else "prepared")
        if expected != contract_digest(proposal):
            raise ValueError("The commit preview changed. Open it again.")
        if operation is None:
            operation = commit.prepare(binding, source, proposal["message"], preview=proposal)
        commit.publish(binding, source, operation)
        return _report(proposal, "committed", operation["head"])


def _report(proposal, state, head=None):
    return {**proposal, "state": state, "sha256": contract_digest(proposal), **({"head": head} if head else {})}


def format_worker_commit(report, *, prefix="wairu swarm"):
    source = report["source"]
    lines = [
        f"Worker {source['member']} · generation {source['generation']} · result #{source['receipt']}",
        f"Commit all settled worker changes · {report['state']}",
        f"Checkout {report['checkout']}",
        f"Branch {report['branch']}",
        f"Parent {source['checkpoint']['head']}",
        f"Message {report['message']}",
        *(f"  {path}" for path in report["paths"]),
    ]
    if head := report.get("head"):
        worktree = "/worktree" if prefix == "/swarm" else "wairu worktree"
        lines.extend((f"Committed {head}", f"{worktree} show {report['assignment']}"))
    else:
        lines.append(f"{prefix} commit {source['batch']} {source['member']} --generation {source['generation']}"
                     f" --receipt {source['receipt']} --apply {report['sha256']}")
    return "\n".join(lines)
