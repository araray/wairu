"""Find a retained checked edit independently of its worker's final report."""

from pathlib import Path
from uuid import UUID

from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.swarm_draft_checks import latest_draft_for_turn_in
from wairu.sessions.swarm_timeline import replay_worker_turn, swarm_batch_events, swarm_reader, swarm_worker_turns
from wairu.sessions.swarm_worktrees import _valid_checkpoint
from wairu.sessions.worktree_verifiers import require_draft_verifier
from wairu.sessions.worktrees import Worktrees, _git


def inspect_checked_draft(journal, workspace: Path, batch: str, member: int, *, output=False):
    batch = UUID(batch).hex
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            receipt = swarm_reader(journal, db, str(workspace), batch)
            _, manifest, roster, starts = swarm_batch_events(db, receipt, member)
            generation = max((g for m, g in starts if m == member), default=0)
            start = starts.get((member, generation), {})
            origin = start.get("origin")
            turns = swarm_worker_turns(journal, db, receipt, manifest, starts, member, {})
            for _, stream_origin, iteration, _, _, worker in reversed(turns):
                if stream_origin != origin:
                    continue
                turn = replay_worker_turn(worker, iteration, manifest, generation)
                turn.load_in(db)
                saved = latest_draft_for_turn_in(db, turn)
                if saved is not None:
                    break
            else:
                raise ValueError("No retained checked edit for this swarm member")

            draft, admission = saved
            check = draft["evidence"]
            diagnostics = check.get("diagnostics", {})
            exit_code = diagnostics.get("exit_code")
            if check["state"] not in ("passed", "failed") or type(exit_code) is not int or (
                (exit_code == 0) != (check["state"] == "passed")
            ):
                raise ValueError("The latest edited draft has no settled verifier exit")
            check_generation = admission.get("worker_generation")
            if type(check_generation) is not int or starts.get((member, check_generation), {}).get("origin") != origin:
                raise ValueError("The draft check has no matching worker generation")
            binding, pin = turn.worker.checkout.binding, turn.worker.draft_check
            require_draft_verifier(db, journal, binding, pin)
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded swarm journal in this workspace") from None

    checkpoint = draft["checkpoint"]
    if not _valid_checkpoint(checkpoint):
        raise ValueError("Invalid checked worktree checkpoint")
    manager = Worktrees(journal, workspace)
    head = check["draft_commit"]
    ref = f"refs/wairu/worktrees/{binding['assignment']}/draft-checks/{check['run']}"
    if binding["common"] != str(manager.common) or manager._ref(ref) != head:
        raise ValueError("The retained draft ref differs from the recorded check")
    parents = _git(manager.origin, "rev-list", "--parents", "-n1", head).stdout.decode("ascii").split()
    if parents != [head, checkpoint["head"]]:
        raise ValueError("The retained draft differs from the checked parent")
    manager._check_ancestry(binding, checkpoint["head"], head)
    paths, _ = manager._changed_paths(binding, binding["base"], head, require_changes=False)
    result = next((event for event in reversed(roster) if event["kind"] == "member.result"
                   and (event["member"], event["generation"]) == (member, generation)), None)
    return {
        "batch_id": batch, "member": member, "generation": check_generation, "stream_origin": origin,
        "turn_id": turn.id, "edit_receipt": draft["edit_receipt"], "assignment": binding["assignment"],
        "changed_paths": paths, "draft_ref": ref, "verifier": pin,
        "check": {**{key: value for key, value in check.items() if key != "diagnostics"}, "exit_code": exit_code},
        "member_result": result["outcome"] if result is not None else None,
        **({"diagnostics": diagnostics} if output else {}),
    }
