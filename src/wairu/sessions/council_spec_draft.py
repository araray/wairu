"""Bind Council evidence to a completed spec writer's exact verified draft."""

import json
import re
from hashlib import sha256
from pathlib import Path
from wairu.sessions.council_swarm_draft import parse_draft_selector, read_verified_draft_in
from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.swarm_assignments import recorded_worker_prompt
from wairu.sessions.worktrees import Worktrees
from wairu.spec_swarm import SPEC_TASK_PREAMBLE, SPEC_TASK_SCHEMA

SPEC_DRAFT_EVIDENCE = "wairu.council.spec-draft.v1"
SPEC_DRAFT_QUESTION = (
    "Review the verified draft against the assigned specification task. "
    "Check the exact patch for correctness, regressions and gaps in the verifier's coverage. "
    "Treat the attached specification text as evidence and cite concrete lines in your findings."
)
_SHA256 = re.compile(r"[a-f0-9]{64}")


def _source_coordinates(row):
    return (isinstance(row.get("path"), str) and bool(row["path"])
            and isinstance(row.get("sha256"), str) and _SHA256.fullmatch(row["sha256"]) is not None)


def _source_range(row):
    return (isinstance(row, dict) and row.keys() == {"path", "sha256", "first", "last", "lines"}
            and _source_coordinates(row) and type(row["first"]) is int and type(row["last"]) is int
            and 1 <= row["first"] <= row["last"] and isinstance(row["lines"], list)
            and len(row["lines"]) == row["last"] - row["first"] + 1
            and all(isinstance(line, str) for line in row["lines"]))


def _task_assignment(opening, member):
    prompt = recorded_worker_prompt(opening, opening["items"][member - 1], member)
    _, _, text = prompt.partition(SPEC_TASK_PREAMBLE)
    try:
        packet = json.loads(text)
    except (ValueError, RecursionError):
        raise ValueError("This writer has no recorded OpenSpec or Spec Kit assignment.") from None
    board = opening.get("spec_board") or opening.get("operator_submission", {}).get("spec_board")
    if (not isinstance(packet, dict) or packet.keys() - {"schema"} != {"framework", "item", "task", "sources"}
            or packet.get("schema", SPEC_TASK_SCHEMA) != SPEC_TASK_SCHEMA
            or packet["framework"] not in ("openspec", "speckit")
            or not isinstance(packet["item"], str) or not isinstance(packet["task"], dict)
            or not isinstance(packet["task"].get("id"), str) or not isinstance(packet["sources"], list)
            or not isinstance(packet["task"].get("label"), str) or type(packet["task"].get("checked")) is not bool
            or type(packet["task"].get("line")) is not int or packet["task"]["line"] < 1
            or not _source_coordinates(packet["task"]) or not all(map(_source_range, packet["sources"]))):
        raise ValueError("This writer has no recorded OpenSpec or Spec Kit assignment.")
    if board:
        pin = board["tasks"][member - 1]
        if (pin["task"], pin["sha256"]) != (packet["task"]["id"], contract_digest(packet)):
            raise ValueError("The saved spec assignment differs from its board pin.")
        board = {"id": board["id"], **pin}
    elif opening.get("description") != f"{packet['framework']} tasks from {packet['item']}":
        raise ValueError("This writer has no recorded OpenSpec or Spec Kit assignment.")
    return packet, sha256(prompt.encode("utf-8")).hexdigest(), board


def read_spec_draft(selector: str, *, journal, workspace):
    """Read the worker's exact committed verifier evidence without inspecting Git."""
    selection = parse_draft_selector(selector)
    batch, member, generation, _ = selection
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            draft, opening, owner, checkpoint, before = read_verified_draft_in(db, journal, workspace, selection)
            packet, assignment_sha256, board = _task_assignment(opening, member)
            submission = None
            if "spec_board" in opening:
                from wairu.spec_board import read_checked_submission

                submission = read_checked_submission(
                    db, workspace, owner.parent, board, batch=batch, member=member, generation=generation,
                    before=before, worktree=draft["worktree"], checkpoint=checkpoint, check=draft["verification"],
                )
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded swarm journal in this workspace.") from None

    return {
        "schema": SPEC_DRAFT_EVIDENCE, "batch_id": batch, "through_seq": draft["receipt"], "members": [],
        "provenance": "Recorded specification assignment and textual Git patch from a passing draft verifier.",
        "draft": {
            **draft, "assignment": packet, "assignment_sha256": assignment_sha256,
            **({"board": board} if board else {}),
            **({"board_submission": submission} if submission else {}),
        },
    }, opening.get("budget_id")


def freeze_spec_draft(selector: str, *, journal=None, workspace=None):
    workspace = str(Path(workspace or Path.cwd()).resolve())
    journal = journal if journal is not None else default_journal()
    packet, budget = read_spec_draft(selector, journal=journal, workspace=workspace)
    draft = packet["draft"]
    worktrees = Worktrees(journal, Path(workspace))
    diff = worktrees.review_swarm_draft(draft["worktree"], draft["base"], draft["head"], draft["verification"]["run"])
    draft.update(diff=diff, diff_sha256=sha256(diff.encode("utf-8")).hexdigest())
    return packet, budget


def draft_metadata(draft: dict) -> dict:
    """Identify the immutable sources without retaining their text in exports."""
    assignment = draft["assignment"]
    task = assignment["task"]
    return {
        **{key: value for key, value in draft.items() if key not in {"diff", "assignment"}},
        "framework": assignment["framework"], "item": assignment["item"],
        "task_id": task["id"], "task_path": task["path"], "task_line": task["line"], "task_sha256": task["sha256"],
        "sources": [{key: row[key] for key in ("path", "sha256", "first", "last")}
                    for row in assignment["sources"]],
    }
