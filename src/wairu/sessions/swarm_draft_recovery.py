"""Recover a retained checked edit independently of its worker's final report."""

from contextlib import nullcontext
from pathlib import Path
from uuid import UUID

from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.swarm_draft_checks import _EDITS, draft_feedback, latest_draft_for_turn_in
from wairu.sessions.swarm_repair_candidates import read_repair_candidate_in
from wairu.sessions.swarm_timeline import (
    replay_worker_turn,
    resolve_worker_tool_turn_in,
    swarm_batch_events,
    swarm_reader,
    swarm_worker_turns,
)
from wairu.sessions.swarm_worktrees import _valid_checkpoint
from wairu.sessions.worktree_retirement import worktree_owner
from wairu.sessions.worktree_verifiers import (
    failed_verifier_exit,
    require_draft_verifier,
    unconfirmed_verifier_pipeline,
)
from wairu.sessions.worktrees import UNCHECKED_REPAIR, Worktrees, _git, recovered_draft_ref


def recover_checked_draft(
    journal, workspace: Path, batch: str, member: int, *,
    run: str | None = None, output=False, worktree: Path | None = None,
    verification_profile: dict | None = None, require_recoverable=False, repair=False,
):
    batch = UUID(batch).hex
    if verification_profile is not None and worktree is None:
        raise ValueError("A replacement verifier profile requires a new managed worktree")
    if repair and verification_profile is not None:
        raise ValueError("An unchecked repair uses the original assignment's verifier profile")
    if run is not None:
        try:
            run = UUID(run).hex
        except ValueError:
            raise ValueError("Use the full verifier run ID from the worker timeline") from None
    try:
        with journal.transaction() as db:
            receipt = swarm_reader(journal, db, str(workspace), batch)
        with receipt.claim() if worktree is not None else nullcontext():
            manager = Worktrees(journal, workspace)
            report, draft = _checked_draft(
                receipt, manager, member, run=run, output=output,
                require_recoverable=require_recoverable or worktree is not None, repair=repair,
            )
            if worktree is not None:
                original = manager._events(report["assignment"])[0]["body"]
                provenance = {key: report[key] for key in (
                    "batch_id", "member", "generation", "stream_origin", "turn_id", "edit_receipt", "assignment",
                )} | {key: report["check"][key] for key in ("run", "check", "state", "draft_commit")}
                provenance["workspace"] = receipt.workspace
                provenance["review_base"] = original.get("recovered_draft", {}).get("review_base", original["base"])
                provenance["evidence_sha256"] = contract_digest(draft)
                assignment = manager.recover_draft(worktree, provenance, verification_profile=verification_profile)
                report["worktree"] = {key: assignment[key] for key in (
                    "assignment", "path", "target", "target_head", "branch", "base", "head", "owned_paths", "state", "dirty",
                )} | {"draft_check": provenance["check"], "review_base": provenance["review_base"],
                      "verification_profile_sha256": assignment["verification_profile"]["sha256"]}
            return report
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded swarm journal in this workspace") from None


def _checked_draft(receipt, manager, member, *, run, output, require_recoverable, repair):
    journal, batch = receipt.journal, receipt.id
    with journal.transaction() as db:
        db.execute("BEGIN")
        _, manifest, roster, starts = swarm_batch_events(db, receipt, member)
        generation = max((g for m, g in starts if m == member), default=0)
        origin = starts.get((member, generation), {}).get("origin")
        turns = swarm_worker_turns(journal, db, receipt, manifest, starts, member, {})
        for _, stream_origin, iteration, _, _, worker in reversed(turns):
            if stream_origin != origin:
                continue
            turn = replay_worker_turn(worker, iteration, manifest, generation)
            turn.load_in(db)
            if require_recoverable and turn.effects.keys() - turn.results.keys():
                raise ValueError("The original worker has an unresolved native effect")
            candidate = read_repair_candidate_in(db, turn, run) if repair else None
            saved = latest_draft_for_turn_in(db, turn, run=run) if not repair else None
            if require_recoverable and run is None:
                after = candidate["receipts"][-1] if candidate else saved[0]["edit_receipt"] if saved else 0
                if any(r["executed"] and r["result"]["tool_name"] in _EDITS and turn.result_sequences[k] > after
                       for k, r in turn.results.items()):
                    raise ValueError("The original worker recorded a later edit outside the checked draft")
            if candidate is not None or saved is not None:
                break
        else:
            if repair:
                raise ValueError("No matching retained unchecked repair for this swarm member")
            if run is not None:
                raise ValueError("No matching retained checked edit for this swarm member")
            raise ValueError("No retained checked edit for this swarm member")

        binding, pin = turn.worker.checkout.binding, turn.worker.draft_check
        require_draft_verifier(db, journal, binding, pin)
        if require_recoverable and worktree_owner(db, binding["assignment"]) != (batch, member):
            raise ValueError("The selected member no longer owns its original worktree assignment")
        result = next((event for event in reversed(roster) if event["kind"] == "member.result"
                       and (event["member"], event["generation"]) == (member, generation)), None)
        if candidate is not None:
            check_generation = candidate["generation"]
            if starts.get((member, check_generation), {}).get("origin") != origin:
                raise ValueError("The retained repair has no matching worker generation")
            check = {
                "run": candidate["run"], "check": pin["check"], "draft_commit": candidate["head"],
                "state": UNCHECKED_REPAIR, "exit_code": None,
            }
            draft = candidate
            edit_receipt, parent = candidate["receipts"][-1], candidate["parent"]
        else:
            draft, admission = saved
            check, diagnostics, check_generation = _settled_check(draft, admission, run)
            if starts.get((member, check_generation), {}).get("origin") != origin:
                raise ValueError("The draft check has no matching worker generation")
            checkpoint = draft["checkpoint"]
            if not _valid_checkpoint(checkpoint):
                raise ValueError("Invalid checked worktree checkpoint")
            edit_receipt, parent = draft["edit_receipt"], checkpoint["head"]

    head = check["draft_commit"]
    ref = recovered_draft_ref({**check, "assignment": binding["assignment"]})
    if binding["common"] != str(manager.common) or manager._ref(ref) != head:
        raise ValueError("The retained draft ref differs from the recorded snapshot")
    parents = _git(manager.origin, "rev-list", "--parents", "-n1", head).stdout.decode("ascii").split()
    if parents != [head, parent]:
        raise ValueError("The retained draft differs from the recorded parent")
    manager._check_ancestry(binding, parent, head)
    paths, _ = manager._changed_paths(binding, binding["base"], head, require_changes=False)
    return {
        "batch_id": batch, "member": member, "generation": check_generation, "stream_origin": origin,
        "turn_id": turn.id, "edit_receipt": edit_receipt, "assignment": binding["assignment"],
        "changed_paths": paths, "draft_ref": ref, "verifier": pin, "check": check,
        "member_result": result["outcome"] if result is not None else None,
        **({"diagnostics": diagnostics} if output and candidate is None else {}),
        **({"previous_check": {"run": candidate["previous_run"], "draft_commit": candidate["previous_head"]}}
           if candidate is not None else {}),
    }, draft


def _settled_check(draft, admission, run):
    check = draft["evidence"]
    diagnostics = check.get("diagnostics", {})
    exit_code = diagnostics.get("exit_code")
    exited = ((check["state"] == "passed" and type(exit_code) is int and exit_code == 0)
              or failed_verifier_exit(diagnostics))
    pipeline = unconfirmed_verifier_pipeline(diagnostics)
    unavailable = check["state"] == diagnostics.get("state") == "unavailable"
    if not exited and check["state"] != "timed_out" and not pipeline and not unavailable:
        selection = "selected" if run else "latest"
        raise ValueError(f"The {selection} edited draft has no settled verifier result")
    check_generation = admission.get("worker_generation")
    if type(check_generation) is not int:
        raise ValueError("The draft check has no matching worker generation")
    return ({**{key: value for key, value in check.items() if key != "diagnostics"}, "exit_code": exit_code,
             **({"test_pipeline_runner": diagnostics["test_pipeline_runner"]} if pipeline else {})},
            diagnostics, check_generation)


def recovered_draft_feedback_in(db, journal, source):
    """Reopen the recovery source by receipt, even if the original writer later resumes."""
    turn, _ = resolve_worker_tool_turn_in(journal, db, source["workspace"], source["batch_id"], source["turn_id"],
                                         member=source["member"])
    turn.load_in(db, through=source["edit_receipt"])
    if source["state"] == UNCHECKED_REPAIR:
        saved = read_repair_candidate_in(db, turn, source["run"])
        if (saved is None or contract_digest(saved) != source["evidence_sha256"]
                or (saved["head"], saved["generation"], saved["assignment"], saved["receipts"][-1],
                    turn.worker.origin, turn.worker.draft_check["check"])
                != (source["draft_commit"], source["generation"], source["assignment"], source["edit_receipt"],
                    source["stream_origin"], source["check"])):
            raise ValueError("The recovered repair differs from the original approved edit")
        return {"exit_code": None}
    saved = latest_draft_for_turn_in(db, turn, run=source["run"])
    if saved is None:
        raise ValueError("The recovered draft's original check is unavailable")
    draft, admission = saved
    verdict = draft["evidence"]
    if (contract_digest(draft) != source["evidence_sha256"] or draft["edit_receipt"] != source["edit_receipt"]
            or turn.worker.checkout.binding["assignment"] != source["assignment"]
            or turn.worker.origin != source["stream_origin"] or admission["worker_generation"] != source["generation"]
            or any(verdict[key] != source[key] for key in ("check", "run", "draft_commit", "state"))):
        raise ValueError("The recovered draft differs from the original checked edit")
    return {**draft_feedback(verdict, base=True), "recovered_from": {key: source[key] for key in (
        "batch_id", "member", "generation", "turn_id", "edit_receipt",
    )}}
