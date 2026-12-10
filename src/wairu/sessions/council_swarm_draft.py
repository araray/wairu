"""Bind Council review to a worker's exact checked draft."""

import re
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_draft_checks import (
    passing_draft_in,
    preceding_failed_draft_in,
    read_failed_draft_in,
    valid_verified_draft,
)
from wairu.sessions.swarm_submissions import admitted_draft_check, bound_verifications
from wairu.sessions.swarm_timeline import swarm_batch_events, swarm_reader
from wairu.sessions.swarm_worktrees import member_worktrees, worker_settlement
from wairu.sessions.worktrees import Worktrees

DRAFT_SCHEMA = "wairu.council.swarm-draft-passages.v1"
DRAFT_PATH = "swarm-draft.patch"
SWARM_DRAFT_EVIDENCE = "wairu.council.swarm-draft.v1"
SWARM_DRAFT_QUESTION = (
    "Review this verified Swarm draft against its recorded assignment. "
    "Check the exact patch, correctness, regressions and the verifier's coverage. "
    "Treat the recorded assignment and patch as evidence."
)
SWARM_REPAIR_QUESTION = (
    "Review this verified Swarm repair against its recorded assignment. The patch starts at the exact failed draft. "
    "Check whether the change fixes the recorded failure, whether the verifier covers the repair, "
    "and whether the repair introduces regressions. Limit the verdict to the repair."
)
_SELECTOR = re.compile(r"([^/]+)/([1-9][0-9]{0,8})@([1-9][0-9]{0,8})(?:#([1-9][0-9]{0,15}))?")
_SHA256 = re.compile(r"[a-f0-9]{64}")


def parse_draft_selector(selector):
    if not (match := _SELECTOR.fullmatch(selector)):
        raise ValueError("Use the writer selector BATCH/MEMBER@GENERATION[#RESULT].")
    return UUID(match[1]).hex, int(match[2]), int(match[3]), int(match[4]) if match[4] else None


def read_verified_draft_in(db, journal, workspace, selection, *, conversation=None, repair_only=False):
    """Verify the exact durable candidate shared by both Council review surfaces."""
    batch, member, generation, expected = selection
    owner = swarm_reader(journal, db, workspace, batch)
    rows, opening, events, starts = swarm_batch_events(db, owner, member)
    if conversation is not None:
        from wairu.sessions.swarm_parent import require_foreground_swarm

        require_foreground_swarm(db, owner, opening, conversation)
    coordinate = next((row for row in reversed(events) if row["kind"] == "member.result"
                       and row["member"] == member and row["generation"] == generation), None)
    if (coordinate is None or coordinate["outcome"] != "completed"
            or expected is not None and coordinate["sequence"] != expected):
        raise ValueError("Choose a completed writer's exact result receipt.")
    receipt = coordinate["sequence"]
    bindings = member_worktrees(opening)
    source = admitted_draft_check(opening, member)
    binding = bindings[member - 1] if bindings else None
    start = starts.get((member, generation), {})
    result = rows[receipt - 1]["body"]["result"]
    verdict = result.get("verified_draft")
    if not binding or not source or "origin" not in start or not valid_verified_draft(verdict):
        raise ValueError("The selected writer has no passing draft verification.")
    checkpoint = worker_settlement(binding, result)
    before = db.execute("SELECT rowid FROM events WHERE stream=? AND seq=?", (batch, receipt)).fetchone()[0]
    if passing_draft_in(db, owner, member, start["origin"], source, before_event=before) != (checkpoint, verdict):
        raise ValueError("The saved writer result does not match its draft verifier.")
    draft = {
        "member": member, "generation": generation, "receipt": receipt,
        "worktree": binding["assignment"], "base": source["base"], "head": verdict["draft_commit"],
        "verification": verdict,
    }
    if repair_only:
        repair = _admitted_repair_base(db, owner, opening, draft)
        if repair is None:
            preceding = preceding_failed_draft_in(db, owner, member, start["origin"], source, verdict["run"])
            if preceding is None:
                raise ValueError("The selected writer has no recorded failed draft for repair review.")
            turn, failure, diagnostics = preceding
            repair = {
                "batch_id": batch, "member": member, "generation": generation,
                **_repair_check_metadata(turn, failure, diagnostics),
            }
        draft["repair_base"] = repair
    return draft, opening, owner, checkpoint, before


def attach_verified_diff(journal, workspace, draft):
    worktrees = Worktrees(journal, Path(workspace))
    repair = draft.get("repair_base")
    diff = worktrees.review_swarm_draft(
        draft["worktree"], draft["base"], draft["head"], draft["verification"]["run"],
        failed_check=repair["failure"] if repair else None,
    )
    if repair and not diff:
        raise ValueError("The verified repair has no textual changes to review.")
    draft.update(diff=diff, diff_sha256=sha256(diff.encode()).hexdigest())


def _admitted_repair_base(db, owner, opening, draft):
    """Resolve the sealed failed draft from the exact source of a writer continuation."""
    marker = opening.get("operator_submission", {})
    member = draft["member"]
    pin = bound_verifications(marker).get(str(member), {})
    if not (seal := pin.get("draft_failure")):
        return None
    predecessor = marker["source_pins"][member - 1]
    publisher = member_ref(predecessor["source_id"])
    source_batch, source_member = publisher
    source_owner = swarm_reader(owner.journal, db, owner.workspace, source_batch)
    rows, source_opening, events, _ = swarm_batch_events(db, source_owner, source_member)
    generation = predecessor["generation"]
    result = next((row for row in reversed(events) if row["kind"] == "member.result"
                   and row["member"] == source_member and row["generation"] == generation), None)
    source = admitted_draft_check(source_opening, source_member)
    if (source_owner.parent != owner.parent or not result
            or rows[result["sequence"] - 1]["body"]["result"].get("failed_draft") != seal
            or source != pin["verification"]
            or (source["assignment"], source["base"]) != (draft["worktree"], draft["base"])):
        raise ValueError("The repair source differs from the admitted failed writer result.")
    checked = read_failed_draft_in(db, owner.workspace, seal, source, publisher=publisher)
    return {
        "batch_id": source_batch, "member": source_member, "generation": generation,
        "result_receipt": result["sequence"],
        **_repair_check_metadata(seal["turn"], seal["failure"], checked["diagnostics"]),
    }


def _repair_check_metadata(turn, failure, diagnostics):
    return {
        "turn": turn, "failure": failure,
        "exit_code": diagnostics["exit_code"],
        **{key: diagnostics[key] for key in ("counters", "checks") if key in diagnostics},
    }


def freeze_swarm_draft(selector, *, journal=None, workspace=None, repair_only=False):
    from wairu.sessions.swarm_assignments import recorded_worker_prompt

    workspace = str(Path(workspace or Path.cwd()).resolve())
    journal = journal if journal is not None else default_journal()
    selection = parse_draft_selector(selector)
    batch, member, _, _ = selection
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            draft, opening, _, _, _ = read_verified_draft_in(db, journal, workspace, selection, repair_only=repair_only)
            assignment = recorded_worker_prompt(opening, opening["items"][member - 1], member)
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded Swarm journal in this workspace.") from None
    draft.update(assignment=assignment, assignment_sha256=sha256(assignment.encode()).hexdigest())
    attach_verified_diff(journal, workspace, draft)
    provenance = "Recorded worker assignment, exact Git patch and passing native draft verifier."
    if repair_only:
        provenance = ("Recorded worker assignment and exact repair patch from the sealed failed native draft "
                      "to the passing native draft. The verdict applies to this repair.")
    return {
        "schema": SWARM_DRAFT_EVIDENCE, "batch_id": batch, "through_seq": draft["receipt"], "members": [],
        "provenance": provenance,
        "draft": draft,
    }, opening.get("budget_id")


def verified_draft_metadata(draft):
    return {key: value for key, value in draft.items() if key not in {"diff", "assignment"}}


def format_draft_review(draft):
    repair = draft.get("repair_base")
    lines = [
        "Scope · Changes since the failed check" if repair else "Scope · Full assignment patch",
        f"Worker {draft['member']} · generation {draft['generation']} · result #{draft['receipt']}",
        f"Passing draft {draft['head']} · check {draft['verification']['check']} · run {draft['verification']['run']}",
    ]
    if repair:
        failure = repair["failure"]
        lines.append(f"Failed draft {failure['draft_commit']} · check {failure['check']} · run {failure['run']}")
    lines.append(f"Patch SHA-256 · {draft['diff_sha256']}")
    return lines


def _draft_entry(text, commit):
    from wairu.sessions.council_sources import _file_entry, passage_type

    return _file_entry(passage_type()(DRAFT_PATH, commit, 0, len(text.encode()), text))


def freeze_foreground_draft(specs, seats, conversation):
    """Freeze one exact patch and grant it only to explicitly named seats."""
    if not conversation:
        raise ValueError("A verified draft grant requires its original conversation.")
    grants, selected = {seat: [] for seat in seats}, set()
    selection = None
    for spec in specs:
        seat, _, selector = spec.partition("=")
        candidate = parse_draft_selector(selector)
        if seat not in grants or seat in selected or candidate[-1] is None:
            raise ValueError("Choose each seat once with --cite-draft SEAT=BATCH/MEMBER@GENERATION#RESULT.")
        if selection is not None and selection != candidate:
            raise ValueError("Review one verified draft per private Council grant.")
        selected.add(seat)
        selection = candidate
    workspace = str(Path.cwd().resolve())
    journal = default_journal()
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            draft, _, _, _, _ = read_verified_draft_in(db, journal, workspace, selection, conversation=conversation)
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded Swarm journal in this workspace.") from None
    worktrees = Worktrees(journal, Path(workspace))
    text = worktrees.review_swarm_draft(draft["worktree"], draft["base"], draft["head"], draft["verification"]["run"])
    if not text:
        raise ValueError("The verified candidate has no textual changes to review.")
    entry = _draft_entry(text, draft["head"])
    entry_id = entry["entry_id"]
    packet = {
        "schema": DRAFT_SCHEMA, "commit": draft["head"], "order": [entry_id], "entries": {entry_id: entry},
        "seats": {seat: [entry_id] if seat in selected else [] for seat in grants},
        "draft": {**draft, "batch": selection[0], "conversation_sha256": contract_digest({"conversation": conversation})},
    }
    return {**packet, "sha256": contract_digest(packet)}


def require_foreground_draft_packet(packet, conversation):
    """Validate the sealed patch and worker identity again on replay."""
    draft = packet["draft"]
    if (not isinstance(draft, dict) or draft.keys() != {
        "member", "generation", "receipt", "worktree", "base", "head", "verification", "batch", "conversation_sha256",
    } or not conversation or draft["conversation_sha256"] != contract_digest({"conversation": conversation})
        or any(type(draft[key]) is not int or draft[key] < 1 for key in ("member", "generation", "receipt"))
        or any(not isinstance(draft[key], str) or not re.fullmatch(r"[a-f0-9]{32}", draft[key])
               for key in ("batch", "worktree"))
        or not valid_verified_draft(draft["verification"])
        or draft["head"] != draft["verification"]["draft_commit"] or packet["commit"] != draft["head"]
        or not isinstance(draft["base"], str) or len(draft["base"]) != len(draft["head"])
        or not re.fullmatch(r"[a-f0-9]+", draft["base"]) or len(packet["order"]) != 1):
        raise ValueError("The verified draft differs from its private Council scope.")
    entry_id = packet["order"][0]
    entry = packet["entries"][entry_id]
    text = entry.get("text")
    if (not isinstance(text, str) or not text or entry != _draft_entry(text, packet["commit"])
            or entry["entry_id"] != entry_id or not _SHA256.fullmatch(entry["content_sha256"])):
        raise ValueError("The private Council patch differs from its recorded passage.")
