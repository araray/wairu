"""Prepare one recorded worker edit for a council without reading live files."""

import hashlib
import re
from pathlib import Path
from uuid import UUID

from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_diff import read_swarm_edit

_SELECTOR = re.compile(r"([^/]+)/([1-9][0-9]*)@([1-9][0-9]*):([1-9][0-9]*)")
SWARM_EDIT_EVIDENCE = "wairu.council.swarm-edit.v1"


def freeze_swarm_edit(selector: str, *, receipt: int | None = None):
    match = _SELECTOR.fullmatch(selector)
    if not match:
        raise ValueError("Use --swarm-edit BATCH/MEMBER@GENERATION:OPERATION")
    batch, *numbers = match.groups()
    batch = UUID(batch).hex
    member, generation, operation = map(int, numbers)
    scope, entry, diff, budget = read_swarm_edit(
        default_journal(), str(Path.cwd().resolve()), batch, member, generation, operation, receipt=receipt,
    )
    checkout = Path(scope["checkout"])
    files = [{key: Path(value).relative_to(checkout).as_posix() if key in {"path", "move_to"} else value
              for key, value in row.items()} for row in entry["files"]]
    # Strip checkout locations from generated headers while preserving the actual patch lines.
    prefix = str(checkout) + "/"
    lines = []
    in_hunk = False
    for line in diff.splitlines(keepends=True):
        if line.startswith("@@ "):
            in_hunk = True
        elif line in ("\n", "\r\n"):
            in_hunk = False  # The grouped preview separates its files with a blank line.
        if not in_hunk and line.startswith(("--- a/", "+++ b/")):
            line = line.replace(prefix.lstrip("/"), "", 1)
        elif not in_hunk and line.startswith(("Move ", "Create empty file ", "Remove empty file ")):
            line = line.replace(prefix, "")
        lines.append(line)
    text = "".join(lines)
    evidence = {
        "schema": SWARM_EDIT_EVIDENCE, "batch_id": batch, "through_seq": scope["receipt"], "members": [],
        "provenance": "Saved preview and execution outcome of one recorded worker edit.",
        "edit": {
            **{key: scope[key] for key in ("member", "generation", "receipt", "worktree")},
            **{key: entry[key] for key in ("turn_id", "iteration", "operation", "tool", "state", "effect_sequence", "result_sequence")},
            "files": files, "saved_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
            "diff_sha256": hashlib.sha256(text.encode()).hexdigest(), "diff": text,
        },
    }
    return evidence, budget


def edit_metadata(edit):
    return {key: value for key, value in edit.items() if key != "diff"}
