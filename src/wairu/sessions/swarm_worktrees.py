"""Assignment-scoped file access and durable exclusive swarm ownership."""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path

from wairu.plugins.patch_files import PATCH_FILES
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.swarm_continuations import continuation_records, member_ref
from wairu.sessions.tool_outcomes import TOOL_REJECTED
from wairu.sessions.worktree_handoffs import handoff_progress
from wairu.sessions.worktree_retirement import (
    RETIREMENT_EVENTS,
    require_active_assignment,
    retirement_state,
)
from wairu.sessions.worktree_verifiers import (
    PROFILED_WORKTREE_CATEGORY,
    ROUND_STARTED,
    VERIFIER_FINISHED,
    VERIFIER_STARTED,
    profile_rounds,
    round_summary,
    verifier_runs,
)
from wairu.sessions.swarm_required_paths import (
    admitted_retained_path_edits,
    assigned_required_paths,
    missing_partial_paths,
    partial_writer_edits,
    retained_path_edits,
    valid_path_edit_receipts,
    validate_required_path_grants,
    validate_required_path_progress,
    validate_worker_path_edits,
)
from wairu.sessions.worktrees import (
    BOUND_REVIEWER_WORKTREE_CATEGORY,
    REVIEWER_WORKTREE_CATEGORY,
    WORKTREE_CATEGORIES,
    WorkerCheckoutChanged,
)

ASSIGNMENT_ID = re.compile(r"[0-9a-f]{32}")
WORKTREE_READS = frozenset({"read_file_lines"})
WORKTREE_NUMBERED_READS = WORKTREE_READS | {"read_file_ranges"}
WORKTREE_SEARCHES = frozenset({"glob", "grep"})
WORKTREE_EDITS = frozenset({"patch_file", "edit_file"})
WORKTREE_TOOLS = WORKTREE_NUMBERED_READS | WORKTREE_SEARCHES | WORKTREE_EDITS
REQUIRED_EDIT_MISSING = "The follow-up required an edit, but the worktree matches its admitted checkout"
FRESH_EDIT_MISSING = "The assignment required an edit, but the worktree matches its admitted checkout"
MISSING_REQUIRED_EDIT = (REQUIRED_EDIT_MISSING, FRESH_EDIT_MISSING)
LEGACY_FRESH_EDIT_GUIDANCE = (
    "\n\nThe owner requires a real change to an owned file. Make the requested change with a native edit tool "
    "and verify the resulting draft before reporting delivery."
)
FRESH_EDIT_GUIDANCE = (
    "\n\nDelivery requires a successful native edit and a changed draft. Preserve the assignment's scope and "
    "any instructions to leave files unchanged. If no authorized change applies, report an incomplete delivery."
)


def assigned_worktrees(db) -> set[str]:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='swarm_worktree_owners'").fetchone():
        return set()
    return {row["assignment"] for row in db.execute("SELECT assignment FROM swarm_worktree_owners")}


def _valid_checkpoint(checkpoint):
    return (
        isinstance(checkpoint, dict) and set(checkpoint) == {"version", "head", "content_sha256"}
        and type(checkpoint["version"]) is int and checkpoint["version"] == 1
        and isinstance(checkpoint["head"], str)
        and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", checkpoint["head"]) is not None
        and isinstance(checkpoint["content_sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", checkpoint["content_sha256"]) is not None
    )


def recorded_worktree_restart(opened, resume, bindings):
    if "worktree_restart" not in resume:
        return None
    restart = resume["worktree_restart"]
    operator = opened.get("operator_submission")
    if (
        not operator or operator.get("tower") or opened.get("parent_effect")
        or opened.get("continuations")
        or any(opened.get(field) for field in ("peer_messages", "peer_group", "wake_request"))
        or resume.get("retry_unknown") is not False or "retry_unknown_members" in resume
        or not isinstance(restart, dict)
        or set(restart) - {"operator_inputs", "supersedes_checkpoint", "unsent_source_stop"} != {"member", "previous_origin", "checkpoint"}
        or type(ordinal := restart["member"]) is not int or not 1 <= ordinal <= len(bindings)
        or resume.get("ordinals") != [ordinal] or not (binding := bindings[ordinal - 1])
        or type(origin := restart["previous_origin"]) is not int or not 1 <= origin < resume["generation"]
        or not _valid_checkpoint(checkpoint := restart["checkpoint"])
        or checkpoint["head"] != binding.get("checkpoint", {}).get("head", binding["base"])
    ):
        raise ValueError("Invalid recorded managed writer restart")
    if "unsent_source_stop" in restart:
        stop = restart["unsent_source_stop"]
        if ("supersedes_checkpoint" in restart or not isinstance(stop, dict)
                or stop.keys() != {"generation", "turn_id", "attempt_sequence"}
                or type(stop["generation"]) is not int or not origin <= stop["generation"] < resume["generation"]
                or not isinstance(stop["turn_id"], str) or not ASSIGNMENT_ID.fullmatch(stop["turn_id"])
                or type(stop["attempt_sequence"]) is not int or not 1 < stop["attempt_sequence"] < 2**63):
            raise ValueError("A writer restart requires its exact unsent source stop")
    if "supersedes_checkpoint" in restart:
        previous_checkpoint = restart["supersedes_checkpoint"]
        if (not _valid_checkpoint(previous_checkpoint) or previous_checkpoint["head"] != checkpoint["head"]
                or previous_checkpoint == checkpoint):
            raise ValueError("A replacement checkout must differ from its unstarted restart at the same HEAD")
    if "operator_inputs" in restart:
        inputs = restart["operator_inputs"]
        if not opened.get("steering") or not isinstance(inputs, list) or not inputs:
            raise ValueError("Invalid operator inputs for a managed writer restart")
        previous = 0
        for item in inputs:
            if (
                not isinstance(item, dict) or item.keys() != {"sequence", "generation", "input_sha256"}
                or type(item["sequence"]) is not int or item["sequence"] <= previous
                or type(item["generation"]) is not int or not 1 <= item["generation"] < resume["generation"]
                or not isinstance(item["input_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["input_sha256"])
            ):
                raise ValueError("Invalid operator inputs for a managed writer restart")
            previous = item["sequence"]
    return restart


def writer_origin_has_turn(db, workspace, parent, batch, member, origin):
    return db.execute("""SELECT 1 FROM streams s
        JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
        WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn'
          AND json_extract(opening.body,'$.worker.batch')=?
          AND json_extract(opening.body,'$.worker.member')=?
          AND json_extract(opening.body,'$.worker.origin')=? LIMIT 1""",
        (workspace, parent, batch, member, origin),
    ).fetchone() is not None


def require_settled_writer_effects(db, receipt, member, origin):
    unsettled = db.execute("""SELECT 1 FROM streams AS s
        JOIN events AS opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
        JOIN events AS effect ON effect.stream=s.id AND effect.kind='effect.started'
        WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn'
          AND json_extract(opening.body,'$.worker.batch')=?
          AND json_extract(opening.body,'$.worker.member')=?
          AND json_extract(opening.body,'$.worker.origin')=?
          AND NOT EXISTS (SELECT 1 FROM events AS result
              WHERE result.stream=s.id AND result.kind='tool.result' AND result.seq>effect.seq
              AND json_extract(result.body,'$.step') IS json_extract(effect.body,'$.step')
              AND json_extract(result.body,'$.result.call_id')=json_extract(effect.body,'$.call_id')
              AND json_extract(result.body,'$.pending') IS NULL)
        LIMIT 1""", (receipt.workspace, receipt.parent, receipt.id, member, origin)).fetchone()
    if unsettled:
        raise ValueError("Settle the writer's recorded tool effects before starting a fresh session")


def required_edit_members(opened):
    marker = opened.get("operator_submission", {})
    return (1,) if marker.get("require_edit") is True else tuple(
        marker.get("member_required_edits", opened.get("foreground_required_edits", ()))
    )


def validate_required_edit_worktrees(required, granted):
    if (not isinstance(required, list) or not required
            or any(not isinstance(assignment, str) or assignment not in granted for assignment in required)
            or len(set(required)) != len(required)):
        raise ValueError("Give --require-edit once per selected --worktree assignment ID.")


def required_worktree_positions(assignments, required):
    return tuple(ordinal for ordinal, assignment in enumerate(assignments, 1) if assignment in required)


def required_edit_baseline(opened, ordinal, binding):
    if ordinal in required_edit_members(opened):
        return opened.get("required_edit_baselines", {}).get(str(ordinal), binding.get("checkpoint"))
    return None


def validate_required_edit_baselines(baselines, positions, bindings):
    if (
        not isinstance(baselines, dict) or set(baselines) != {str(ordinal) for ordinal in positions}
        or any(not _valid_checkpoint(checkpoint := baselines[str(ordinal)])
               or checkpoint["head"] != bindings[ordinal - 1]["base"] for ordinal in positions)
    ):
        raise ValueError("A fresh required edit needs its admitted worktree baseline")


def validate_required_edit_policy(opened, *, has_required_edits):
    if "required_edit_retry_turns" in opened:
        retries = opened["required_edit_retry_turns"]
        if type(retries) is not int or not 0 < retries < opened["policy"]["iterations"] or not has_required_edits:
            raise ValueError("Invalid saved required-edit continuation allowance")
    if "required_edit_read_limit_turns" in opened:
        limit = opened["required_edit_read_limit_turns"]
        if (type(limit) is not int or not 0 < limit < opened["policy"]["iterations"]
                or "required_edit_retry_turns" not in opened):
            raise ValueError("Invalid saved required-edit read ceiling")
    if "required_edit_count_uncapped_turns" in opened and (
        opened["required_edit_count_uncapped_turns"] is not True or "required_edit_read_limit_turns" not in opened
    ):
        raise ValueError("Invalid saved policy for turns under the required-edit read ceiling")
    if "required_edit_focus_read_rounds" in opened:
        focus_reads = opened["required_edit_focus_read_rounds"]
        if type(focus_reads) is not int or focus_reads < 0 or "required_edit_retry_turns" not in opened:
            raise ValueError("Invalid saved read allowance for a focused required edit")


def validate_required_edit_result(opened, ordinal, binding, result, *, restart_checkpoint=None):
    validate_worker_path_edits(assigned_required_paths(opened, ordinal), result, retained_path_edits(opened, ordinal))
    baseline = required_edit_baseline(opened, ordinal, binding)
    if baseline is not None and restart_checkpoint is not None:
        baseline = restart_checkpoint
    inherited_failure = None
    if result.get("error") in MISSING_REQUIRED_EDIT:
        if baseline is None:
            raise ValueError("An unchanged required edit needs an admitted writer baseline")
        inherited_failure = result.get("failed_draft")
    elif baseline is None or (not result["ok"] and "worktree_checkpoint" not in result):
        return
    settled = worker_settlement(binding, result, edit_baseline=baseline, draft_failure=inherited_failure,
                                allow_incomplete=result.get("error") == TOOL_REJECTED or bool(missing_partial_paths(result)))
    if inherited_failure is not None and (settled != baseline or result.get("worktree_writes") != 0
                                          or result.get("verified_draft")):
        raise ValueError("The retained failed draft differs from the unchanged edit baseline")


def requires_exact_continuation(result, manifest):
    return ("incomplete_draft" in result or result.get("error") == TOOL_REJECTED or bool(missing_partial_paths(result))
            or ("foreground_required_edits" in manifest and result.get("error") in MISSING_REQUIRED_EDIT))


def worker_settlement(binding, result, *, draft_failure=None, allow_incomplete=False, edit_baseline=None):
    checkpoint = result.get("worktree_checkpoint")
    expected_outcome = True
    incomplete = result.get("incomplete_draft")
    if draft_failure is not None:
        from wairu.sessions.swarm_draft_checks import valid_failed_draft

        if (not valid_failed_draft(draft_failure) or draft_failure != result.get("failed_draft")
                or checkpoint is not None or result.get("timed_out") or "incomplete_draft" in result):
            raise ValueError("The writer's sealed failed draft changed")
        checkpoint, expected_outcome = draft_failure["checkpoint"], False
    elif "incomplete_draft" in result:
        from wairu.sessions.swarm_draft_checks import valid_verified_draft

        if (not allow_incomplete or not isinstance(incomplete, dict)
                or incomplete.keys() != {"checkpoint", "verification"}
                or not valid_verified_draft(incomplete["verification"])
                or checkpoint is not None or "verified_draft" in result or "failed_draft" in result
                or result.get("timed_out")
                or type(result.get("worktree_writes")) is not int or result["worktree_writes"] < 0
                or (not result["worktree_writes"] and incomplete["checkpoint"] != binding.get("checkpoint"))):
            raise ValueError("The writer's checked, incomplete draft is available only for continuation")
        checkpoint, expected_outcome = incomplete["checkpoint"], False
    elif result.get("error") == TOOL_REJECTED and allow_incomplete:
        baseline = edit_baseline or binding.get("checkpoint")
        if (type(writes := result.get("worktree_writes")) is not int or writes != 0
                or result.get("verified_draft") or result.get("failed_draft")
                or result.get("timed_out") or (baseline is not None and checkpoint != baseline)):
            raise ValueError("The rejected writer's unchanged checkpoint differs from admission")
        expected_outcome = False
    elif allow_incomplete and missing_partial_paths(result):
        baseline = edit_baseline or binding.get("checkpoint")
        if (baseline is None or type(writes := result.get("worktree_writes")) is not int or writes < 0
                or (not writes and checkpoint != baseline) or result.get("verified_draft")
                or result.get("failed_draft") or result.get("timed_out")):
            raise ValueError("The partial writer's checkpoint differs from its required edits")
        expected_outcome = False
    elif edit_baseline is not None:
        if result.get("error") in MISSING_REQUIRED_EDIT:
            if checkpoint != edit_baseline or result.get("verified_draft"):
                raise ValueError("The unchanged writer checkpoint differs from the admitted checkout")
            expected_outcome = False
        elif checkpoint == edit_baseline or type(writes := result.get("worktree_writes")) is not int or writes < 1:
            raise ValueError("The required writer edit is missing from the settled result")
    head = binding.get("checkpoint", {}).get("head", binding["base"])
    if (result.get("ok") is not expected_outcome or result.get("cancelled") or result.get("recovery_state")
        or not result.get("transcript") or not _valid_checkpoint(checkpoint) or checkpoint["head"] != head):
        raise ValueError("This writer has no verified settled checkout to continue")
    return checkpoint


def count_worktree_writes(journal, workspace, parent, batch, member, origin, assignment):
    """Count successful native write receipts for the admitted worker session."""
    with journal.transaction() as db:
        return db.execute(
            """SELECT count(*)
               FROM streams s
               JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='turn.opened'
               JOIN events result ON result.stream=s.id AND result.kind='tool.result'
               WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn'
                 AND json_extract(opening.body,'$.worker.batch')=?
                 AND json_extract(opening.body,'$.worker.member')=?
                 AND json_extract(opening.body,'$.worker.origin')=?
                 AND json_extract(opening.body,'$.worker.worktree.assignment')=?
                 AND json_type(result.body,'$.executed')='true'
                 AND json_type(result.body,'$.result.success')='true'
                 AND json_extract(result.body,'$.result.tool_name') IN (SELECT value FROM json_each(?))""",
            (workspace, parent, batch, member, origin, assignment, json.dumps(sorted(WORKTREE_EDITS | {PATCH_FILES}))),
        ).fetchone()[0]


def goal_handoff_source(handoff) -> bool:
    return (
        isinstance(handoff, dict) and set(handoff) == {"source_id", "generation"}
        and isinstance(handoff["source_id"], str) and re.fullmatch(r"[a-f0-9]{32}/1", handoff["source_id"]) is not None
        and type(handoff["generation"]) is int and handoff["generation"] > 0
    )


def worktree_binding_digest(manifest):
    packet = {"members": manifest["member_worktrees"], "catalog": manifest["worktree_catalog"],
              "system": manifest["worktree_system"]}
    if "foreground_required_edits" in manifest:
        packet.update(foreground_required_edits=manifest["foreground_required_edits"],
                      required_edit_baselines=manifest.get("required_edit_baselines", {}))
    if "foreground_required_edit_paths" in manifest:
        packet["foreground_required_edit_paths"] = manifest["foreground_required_edit_paths"]
    if "foreground_retained_path_edits" in manifest:
        packet["foreground_retained_path_edits"] = manifest["foreground_retained_path_edits"]
    if "foreground_draft_checks" in manifest:
        packet.update(foreground_draft_checks=manifest["foreground_draft_checks"],
                      fresh_draft_checks=manifest.get("fresh_draft_checks", {}),
                      continued_draft_checks=manifest.get("continued_draft_checks", {}))
    return contract_digest(packet)


def member_worktrees(manifest):
    bindings = manifest.get("member_worktrees")
    handoff = manifest.get("goal_worktree_handoff")
    baseline = manifest.get("goal_worktree_baseline")
    if bindings is None:
        if any(key in manifest for key in ("worktree_binding", "goal_worktree_handoff", "goal_worktree_baseline",
                                           "foreground_required_edits", "foreground_required_edit_paths",
                                           "foreground_retained_path_edits", "foreground_draft_checks")):
            raise ValueError("Missing worktree assignments")
        return []
    if (
        not isinstance(bindings, list) or len(bindings) != len(manifest["items"])
        or not any(bindings)
        or not isinstance(manifest.get("worktree_system"), str) or not manifest["worktree_system"]
        or not isinstance(manifest.get("worktree_catalog"), list) or not manifest["worktree_catalog"]
        or manifest.get("worktree_binding") != worktree_binding_digest(manifest)
        or not (manifest.get("worker_transport") or manifest.get("worker_checkpoint"))
    ):
        raise ValueError("Invalid recorded swarm worktree binding")
    seen = set()
    sources = manifest.get("continuations", [])
    if "goal_worktree_handoff" in manifest and (
        not goal_handoff_source(handoff) or len(bindings) != 1 or not bindings[0] or sources
        or not (manifest.get("parent_effect") or {}).get("goal") or "fork" in manifest
    ):
        raise ValueError("Invalid fresh goal worktree handoff")
    if "goal_worktree_baseline" in manifest and (
        not _valid_checkpoint(baseline) or len(bindings) != 1 or not isinstance(bindings[0], dict)
        or baseline["head"] != bindings[0].get("base") or handoff is not None or sources
        or not (manifest.get("parent_effect") or {}).get("goal") or "fork" in manifest
    ):
        raise ValueError("Invalid goal worktree baseline")
    for member, binding in enumerate(bindings, 1):
        if binding is None:
            continue
        if (
            not isinstance(binding, dict)
            or set(binding) - {"checkpoint"} != {"assignment", "path", "branch", "base", "owned_paths", "common"}
            or ("checkpoint" in binding) != (bool(handoff) or (isinstance(sources, list) and member <= len(sources)))
            or ("checkpoint" in binding and not _valid_checkpoint(binding["checkpoint"]))
            or not all(isinstance(binding[key], str) for key in ("assignment", "path", "branch", "base", "common"))
            or not ASSIGNMENT_ID.fullmatch(binding["assignment"])
            or binding["assignment"] in seen
            or binding["branch"] != f"refs/heads/wairu/assignments/{binding['assignment']}"
            or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", binding["base"])
            or not all(Path(binding[key]).is_absolute() for key in ("path", "common"))
            or not isinstance(binding["owned_paths"], list) or not binding["owned_paths"]
            or any(not isinstance(path, str) or not path for path in binding["owned_paths"])
        ):
            raise ValueError("Invalid or repeated worktree assignment")
        seen.add(binding["assignment"])
    if "foreground_required_edits" in manifest:
        _validate_foreground_required_edits(manifest, bindings)
    return bindings


def deferred_worktree_members(manifest, resume, *, bindings=None):
    if "deferred_worktrees" not in resume:
        return []
    positions = resume["deferred_worktrees"]
    bindings = member_worktrees(manifest) if bindings is None else bindings
    operator = manifest.get("operator_submission")
    if (not operator or operator.get("tower") or manifest.get("parent_effect")
            or not isinstance(positions, list) or not positions
            or any(type(n) is not int or not 1 <= n <= len(bindings) or not bindings[n - 1]
                   or n in resume["ordinals"] for n in positions)
            or positions != sorted(set(positions))):
        raise ValueError("Invalid deferred worktree recovery positions")
    return [{"ordinal": n, "assignment": bindings[n - 1]["assignment"],
             "detail": "The worker's checkout changed after admission"} for n in positions]


def _validate_foreground_required_edits(manifest, bindings):
    positions, effect = manifest["foreground_required_edits"], manifest.get("parent_effect")
    if ("operator_submission" in manifest or not isinstance(effect, dict) or "turn" not in effect
            or {"goal", "workflow", "root_batch"} & effect.keys()
            or not isinstance(positions, list) or not positions
            or any(type(position) is not int or not 1 <= position <= len(bindings) or bindings[position - 1] is None
                   for position in positions)
            or sorted(set(positions)) != positions):
        raise ValueError("Required foreground edits must bind to recorded coding worktree members.")
    fresh = [position for position in positions if "checkpoint" not in bindings[position - 1]]
    validate_required_edit_baselines(manifest.get("required_edit_baselines", {}), fresh, bindings)
    validate_required_edit_policy(manifest, has_required_edits=True)
    if "foreground_required_edit_paths" in manifest:
        validate_required_path_grants(manifest["foreground_required_edit_paths"], bindings, positions)
    if "foreground_retained_path_edits" in manifest:
        retained = manifest["foreground_retained_path_edits"]
        continued = len(continuation_records(manifest))
        allowed = {str(n): assigned_required_paths(manifest, n) for n in positions if n <= continued}
        if not isinstance(retained, dict) or not retained or any(
            not allowed.get(position) or not valid_path_edit_receipts(edits, allowed[position])
            for position, edits in retained.items()
        ):
            raise ValueError("Retained file edits need a continued writer with required paths")
    validate_required_path_progress(manifest)


def reserve_worktrees(db, batch, bindings, sources, opened, *, goal_handoff=None, verifications=None, operator=False):
    db.execute("""CREATE TABLE IF NOT EXISTS swarm_worktree_owners (
        assignment TEXT PRIMARY KEY, batch TEXT NOT NULL REFERENCES streams(id), member INTEGER NOT NULL
    )""")
    retained = admitted_retained_path_edits(opened)
    for member, binding in enumerate(bindings, 1):
        if binding:
            require_active_assignment(db, binding["assignment"])
        if binding and "checkpoint" in binding:
            source = goal_handoff if goal_handoff is not None else sources[member - 1]
            draft = (verifications or {}).get(str(member), {}).get("draft_failure")
            edits = retained.get(str(member))
            continued_paths = (assigned_required_paths(opened, member), edits) if edits is not None else None
            _transfer_worktree(
                db, batch, member, binding, source, fresh=goal_handoff is not None, draft_failure=draft, operator=operator,
                continued_paths=continued_paths,
            )
        elif binding and not db.execute(
            "INSERT INTO swarm_worktree_owners VALUES (?,?,?) ON CONFLICT DO NOTHING",
            (binding["assignment"], batch, member),
        ).rowcount:
            raise ValueError(f"Worktree {binding['assignment']} already has a swarm assignment")
    db.execute("""CREATE TRIGGER IF NOT EXISTS require_swarm_worktree_binding BEFORE INSERT ON events
        WHEN NEW.kind='batch.resumed' AND EXISTS(SELECT 1 FROM events WHERE stream=NEW.stream
          AND kind='batch.opened' AND json_extract(body,'$.worktree_binding') IS NOT NULL
          AND json_extract(body,'$.worktree_binding') IS NOT json_extract(NEW.body,'$.worktree_binding'))
        BEGIN SELECT RAISE(ABORT,'This batch requires its original worktree binding'); END""")


def _settled_worktree(db, source, *, draft_failure=None, allow_incomplete=False, continued_paths=None, exact_paths=False):
    prior_batch, prior_member = member_ref(source["source_id"])
    opening = db.execute("SELECT body FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'", (prior_batch,)).fetchone()
    settled = db.execute(
        "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.result'",
        (prior_batch, f"{source['generation']}:result-{prior_member}"),
    ).fetchone()
    if not opening or not settled:
        raise ValueError("The original writer has no settled assignment")
    manifest = json.loads(opening["body"])
    prior = member_worktrees(manifest)
    previous = prior[prior_member - 1] if 0 < prior_member <= len(prior) else None
    if not previous:
        raise ValueError("The original writer has no settled assignment")
    result = json.loads(settled["body"])["result"]
    if continued_paths is not None:
        required, retained = continued_paths
        if ((exact_paths and assigned_required_paths(manifest, prior_member) != required)
                or partial_writer_edits(manifest, prior_member, result, required) != retained):
            raise ValueError("Retained file edits differ from the exact source writer's result")
        allow_incomplete = True
    checkpoint = worker_settlement(
        previous, result, draft_failure=draft_failure, allow_incomplete=allow_incomplete,
        edit_baseline=required_edit_baseline(manifest, prior_member, previous)
        if allow_incomplete or "foreground_required_edits" in manifest else None,
    )
    return previous, checkpoint, manifest, requires_exact_continuation(result, manifest)


def bind_goal_handoff(manager, workspace, parent, assignment, source, catalog):
    prior_batch, _ = member_ref(source["source_id"])
    with manager.journal.transaction() as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND parent=? AND category='swarm'",
                          (prior_batch, workspace, parent)).fetchone():
            raise ValueError("The preceding goal worker is outside this workspace or session")
        previous, checkpoint, manifest, _ = _settled_worktree(db, source)
        if previous["assignment"] != assignment or manifest["worktree_catalog"] != catalog:
            raise ValueError("The preceding goal writer's assignment or tool catalog changed")
    result = manager.continue_worker(previous, checkpoint)
    if result["checkpoint"] != checkpoint:
        raise ValueError("The fresh goal worker requires the exact settled checkout")
    return result


def _transfer_worktree(db, batch, member, binding, source, *, fresh=False, draft_failure=None, operator=False,
                       continued_paths=None):
    prior_batch, prior_member = member_ref(source["source_id"])
    previous, checkpoint, _, incomplete = _settled_worktree(
        db, source, draft_failure=draft_failure, allow_incomplete=operator and not fresh, continued_paths=continued_paths,
        exact_paths=operator,
    )
    if {k: v for k, v in previous.items() if k != "checkpoint"} != {k: v for k, v in binding.items() if k != "checkpoint"}:
        raise ValueError("The continued writer's worktree assignment changed")
    current = binding["checkpoint"]
    if fresh or draft_failure is not None or incomplete:
        matches = checkpoint == current
    else:
        matches = checkpoint["content_sha256"] == current["content_sha256"]
        if not matches and operator:
            from wairu.sessions.tower_rebase import standalone_writer_rebase

            replay = standalone_writer_rebase(db, binding["common"], binding["assignment"], source, checkpoint, current["head"])
            matches = bool(replay and replay[0] == current)
    if not matches:
        raise ValueError("The continued writer's checkout does not match its sealed result")
    if not db.execute(
        "UPDATE swarm_worktree_owners SET batch=?, member=? WHERE assignment=? AND batch=? AND member=?",
        (batch, member, binding["assignment"], prior_batch, prior_member),
    ).rowcount:
        raise JournalConflict("The writer's worktree is already assigned to a different swarm member")


def worktree_progress(journal, bindings):
    """Summarize a worktree's checks, latest verdict and publication from one snapshot."""
    scopes = {binding["assignment"]: binding["common"] for binding in bindings if binding}
    placeholders = ",".join("?" for _ in scopes)
    with journal.transaction() as db:
        db.execute("BEGIN")
        handoffs = handoff_progress(db, scopes)
        rows = db.execute(f"""SELECT e.stream, s.workspace, e.kind, e.seq,
                   CASE WHEN e.kind=? THEN json_remove(e.body, '$.stdout', '$.stderr') ELSE e.body END AS body
            FROM events e
            JOIN streams s ON s.id=e.stream
            WHERE s.category IN (?, ?, ?, ?, ?) AND e.stream IN ({placeholders}) AND (
              (e.kind IN ('worktree.reviewed','worktree.prepared')
                AND e.seq=(SELECT max(latest.seq) FROM events latest
                           WHERE latest.stream=e.stream AND latest.kind=e.kind))
              OR (s.category IN (?, ?, ?) AND e.kind IN ('worktree.reserved', ?, ?, ?))
              OR e.kind IN (?, ?, ?))
            ORDER BY e.seq""", (VERIFIER_FINISHED, *WORKTREE_CATEGORIES, *scopes, PROFILED_WORKTREE_CATEGORY,
                               REVIEWER_WORKTREE_CATEGORY, BOUND_REVIEWER_WORKTREE_CATEGORY,
                               ROUND_STARTED, VERIFIER_STARTED, VERIFIER_FINISHED, *RETIREMENT_EVENTS)).fetchall()
    progress = {assignment: {"handoff": state} for assignment, state in handoffs.items()}
    published, verification_events, retirement_events = {}, {}, {}
    for row in rows:
        assignment = row["stream"]
        if row["workspace"] != scopes[assignment]:
            continue
        body = json.loads(row["body"])
        if row["kind"] == "worktree.reviewed":
            progress.setdefault(assignment, {})["review"] = {
                "seq": row["seq"], "decision": body["decision"], "base": body["base"], "head": body["head"],
                **{key: body[key] for key in ("verifications", "council", "verification_round") if key in body},
            }
        elif row["kind"] == "worktree.prepared":
            published[assignment] = {"review_seq": body["review_seq"], "branch": body["branch"]}
        elif row["kind"] in RETIREMENT_EVENTS:
            retirement_events.setdefault(assignment, []).append({"kind": row["kind"], "seq": row["seq"], "body": body})
        else:
            verification_events.setdefault(assignment, []).append({"kind": row["kind"], "seq": row["seq"], "body": body})
    for assignment, events in verification_events.items():
        if policy := events[0]["body"].get("reviewer_profile"):
            progress.setdefault(assignment, {})["reviewer_profile"] = {
                "name": policy["preset"]["name"], "sha256": policy["sha256"],
            }
        if rounds := profile_rounds(events):
            profile = events[0]["body"]["verification_profile"]
            progress.setdefault(assignment, {})["verification_round"] = round_summary(
                profile, rounds[-1], verifier_runs(events),
            )
    for assignment, events in retirement_events.items():
        retired = retirement_state(events)
        progress.setdefault(assignment, {})["retirement"] = {
            key: retired[key] for key in ("state", "request_seq", "head", "ref")
        }
    for assignment, record in progress.items():
        review = record.get("review")
        if review and (branch := published.get(assignment)) and branch["review_seq"] == review["seq"]:
            review["published_branch"] = branch["branch"]
    return progress


class WorkerCheckout:
    """Resolve tools within the original assignment without changing process cwd."""

    def __init__(self, worktrees, binding, *, baseline=None, edit_baseline=None, required_edit_paths=(),
                 retained_edits=(), restart_checkpoint=None):
        self.worktrees = worktrees
        self.binding = binding
        self.baseline = baseline
        self.edit_baseline = (restart_checkpoint or edit_baseline) if edit_baseline else None
        self.restart_checkpoint = restart_checkpoint
        self.required_edit_paths = tuple(required_edit_paths)
        self.retained_edits = tuple(retained_edits)
        self.required_edit_path_progress = False
        self.root = Path(binding["path"])
        self.owned = [Path(path) for path in binding["owned_paths"]]

    @property
    def outstanding_edit_paths(self):
        retained = {edit["path"] for edit in self.retained_edits}
        return tuple(path for path in self.required_edit_paths if path not in retained)

    def matches_required_edit_baseline(self):
        baseline = self.edit_baseline or self.binding.get("checkpoint")
        if baseline is None:
            raise ValueError("The required writer has no admitted checkout")
        return self.worktrees.worker_checkpoint(self.binding) == baseline

    def require_tool_scope(self, catalog, ordinal: int) -> None:
        """Reject a checkout whose owned paths are unreachable under the pinned tools."""
        owned_paths = [self.root / path for path in self.owned]
        usable = set()
        for tool in catalog:
            roots = [Path(root) for root in tool["roots"]]
            if not roots or any(
                path.is_relative_to(root) or root.is_relative_to(path)
                for path in owned_paths
                for root in roots
            ):
                usable.add(tool["schema"]["name"])
        if not (usable & WORKTREE_READS and usable & WORKTREE_EDITS):
            raise ValueError(
                f"Worker {ordinal}'s managed worktree is outside the file tools' allowed directories. "
                "Include its owned paths in [wairu.plugins.files] allowed_dirs."
            )

    def check_before_dispatch(self, workspace, parent, batch, member, origin):
        self.worktrees.check_worker_checkout(self.binding)
        checkpoint = self.restart_checkpoint or self.baseline or self.edit_baseline or self.binding.get("checkpoint")
        if checkpoint is None:
            return
        with self.worktrees.journal.transaction() as db:
            effects = db.execute("""SELECT 1 FROM streams s JOIN events opening
                ON opening.stream=s.id AND opening.seq=1 WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn'
                AND json_extract(opening.body,'$.worker.batch')=?
                AND json_extract(opening.body,'$.worker.member')=?
                AND json_extract(opening.body,'$.worker.origin')=?
                AND EXISTS(SELECT 1 FROM events e WHERE e.stream=s.id AND e.kind='effect.started') LIMIT 1
            """, (workspace, parent, batch, member, origin)).fetchone()
        # Once this assignment has its own effects, recovery checks the per-file receipts.
        if effects:
            return
        if self.baseline:
            manifest = self.worktrees._events(self.binding["assignment"])[0]["body"]
            if self.worktrees._ref(manifest["target"]) != checkpoint["head"]:
                raise WorkerCheckoutChanged("The goal target changed after its baseline check")
        current = self.worktrees.worker_checkpoint(self.binding)
        if current == checkpoint:
            return
        with self.worktrees.journal.transaction() as db:
            review = db.execute("""SELECT json_extract(e.body,'$.result.focused_review_checkpoint') AS pin
                FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                JOIN events e ON e.stream=s.id AND e.kind='tool.result'
                WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn'
                AND json_extract(opening.body,'$.worker.batch')=? AND json_extract(opening.body,'$.worker.member')=?
                AND json_extract(opening.body,'$.worker.origin')=?
                AND json_extract(opening.body,'$.focused_review_read_retry')=1
                AND json_extract(e.body,'$.executed')=0
                AND json_extract(e.body,'$.result.focused_after_review')=1
                AND json_type(e.body,'$.result.focused_review_checkpoint')='object'
                ORDER BY opening.rowid DESC, e.seq DESC LIMIT 1
            """, (workspace, parent, batch, member, origin)).fetchone()
        if review is None or current != json.loads(review["pin"]):
            raise WorkerCheckoutChanged("The worker's checkout changed after admission")

    def verify_review_drift(self, sources: dict[str, str]) -> dict | None:
        checkpoint = self.restart_checkpoint or self.baseline or self.edit_baseline or self.binding.get("checkpoint")
        if checkpoint is not None:
            return self.worktrees.verify_review_drift(self.binding, checkpoint, sources)
        return None

    def owns(self, path: Path) -> bool:
        if not path.is_relative_to(self.root):
            return False
        relative = path.relative_to(self.root)
        return (bool(relative.parts) and not any(part.lower() in {".git", ".."} for part in relative.parts)
                and any(relative.is_relative_to(scope) for scope in self.owned))

    def preserves_edit_at(self, path: Path) -> bool:
        return path.is_relative_to(self.root) and any(
            (self.root / edit["path"]).is_relative_to(path) for edit in self.retained_edits
        )

    def resolve(self, path: str, allowed_dirs: list[str], *, write: bool = False, inspect_entry: bool = False) -> Path:
        try:
            self.worktrees.check_worker_checkout(self.binding)
            requested = self.root / path
            resolved = resolve_workspace_path(str(requested), allowed_dirs)
            relative = resolved.relative_to(self.root)
            lexical = requested.relative_to(self.root)
            if any(part.lower() == ".git" for part in (*lexical.parts, *relative.parts)):
                raise ValueError
            if write:
                if lexical != relative or not self.owns(resolved):
                    raise ValueError
                try:
                    info = resolved.lstat()
                except FileNotFoundError:
                    pass
                else:
                    if not stat.S_ISREG(info.st_mode) or (not inspect_entry and info.st_nlink != 1):
                        raise ValueError
        except (OSError, ValueError, RuntimeError) as exc:
            raise PermissionError("Path is outside the admitted worktree scope or the checkout changed") from exc
        if write and self.preserves_edit_at(resolved):
            raise PermissionError("This continuation preserves the file edit delivered by the source worker")
        return resolved
