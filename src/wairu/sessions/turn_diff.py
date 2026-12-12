"""Read the reviewed diff and file outcomes of a recorded coding turn."""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from uuid import UUID

from wairu.sessions.batch_patch import PATCH_FILES, PATCH_OBSERVED
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.conversation_index import INTERACTIVE_DARWIN_RECORDING, INTERACTIVE_TURN
from wairu.sessions.file_publication import UNCONFIRMED_PUBLICATION
from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.mutation_preview import MUTATING_FILE_TOOLS

_EDIT_TOOLS = (*sorted(MUTATING_FILE_TOOLS), PATCH_FILES)
_PATCH_PAGE_CHARS = 6_000
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_PENDING = {"awaiting approval", "approved", "outcome unconfirmed", "proposed"}


def _approved_files(approval, request):
    if files := approval.get("files") or request.get("files"):
        return files
    file = approval.get("file") or request.get("file")
    return [file] if file else []


def _edit_outcome(files, request, approval, effect, saved):
    if approval.get("approved") is False:
        return "denied", ["not started"] * len(files)
    if not saved:
        if effect:
            return "outcome unconfirmed", ["unknown"] * len(files)
        state = "approved" if approval else "awaiting approval" if request else "proposed"
        return state, ["not started"] * len(files)
    if not saved["executed"]:
        state = "stale target" if saved["result"].get("error_code") == "stale_target" else "blocked"
        return state, ["unknown" if effect else "not started"] * len(files)
    result = saved["result"]
    if result.get("error_code") == UNCONFIRMED_PUBLICATION:
        return "publication unconfirmed", ["publication unconfirmed"] * len(files)
    proof = effect.get("proof") or {}
    payload = result.get("result")
    if not result.get("success") or not isinstance(payload, dict):
        return "outcome unconfirmed" if effect else "failed", ["unknown"] * len(files)
    editor = proof.get("editor_handoff")
    if proof.get("patch_files") or (editor and "files" in editor):
        observed = payload.get("files") or []
        if (len(observed) == len(files) and files and all(
            isinstance(row, dict) and {key: value for key, value in row.items() if key != "state"} == expected
            and row.get("state") in {"after", "before", "diverged"}
            for row, expected in zip(observed, files, strict=True)
        )):
            states = {"after": "post-image confirmed", "before": "pre-image observed", "diverged": "diverged"}
            disposition = ("post-images observed" if result.get("recovery") == PATCH_OBSERVED else
                           "editor acknowledged" if editor else "applied")
            return (disposition if payload.get("status") == "applied" else "patch stopped",
                    [states[row["state"]] for row in observed])
    elif len(files) == 1 and (editor or proof.get("path") == files[0].get("path")):
        file = files[0]
        if (file.get("after") and payload.get("path") == file["path"] and payload.get("revision") == file["after"]
                and (editor or all(proof.get(field) == file[field] for field in ("before", "after")))):
            if file["before"] == file["after"]:
                return "no byte change", ["unchanged"]
            disposition = ("post-image observed" if result.get("recovery") == "post_image_observed" else
                           "editor acknowledged" if editor else "applied")
            return disposition, ["post-image confirmed"]
    return "result recorded, bytes unverified", ["unknown"] * len(files)


def _entry(turn, step, call, index):
    key = turn.call_key(step, call["id"])
    request, approval = turn.requests.get(key, {}), turn.approvals.get(key, {})
    effect, saved = turn.effects.get(key, {}), turn.results.get(key, {})
    proof = effect.get("proof") or {}
    patch = proof.get("patch_files") or {}
    files = _approved_files(approval, request)
    outcome, states = _edit_outcome(files, request, approval, effect, saved)
    diff = (request or approval).get("diff")
    if diff == "" and (not files or any(file.get("after") is None for file in files)):
        diff = None
    return {
        "operation": index, "step": step, "tool": call["name"], "state": outcome,
        "files": [{**file, "state": state} for file, state in zip(files, states, strict=True)],
        "proposal_sequence": turn.step_sequences[step],
        "review_sequence": request.get("sequence") or turn.approval_sequences.get(key),
        "approval_sequence": turn.approval_sequences.get(key),
        **({"approval_source": approval["source"]} if "source" in approval else {}),
        "effect_sequence": turn.effect_sequences.get(key),
        "result_sequence": turn.result_sequences.get(key),
        "recorded_patch": bool(patch and (not patch.get("publication") or "post-image confirmed" in states)),
        "single_file_undo": bool(proof.get("undo_token") and outcome in {"applied", "post-image observed"}),
        "has_reviewed_diff": isinstance(diff, str),
    }, diff


def _latest_edit_turn(db, workspace, parent):
    placeholders = ", ".join("?" for _ in _EDIT_TOOLS)
    row = db.execute(f"""
        SELECT s.id FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
        WHERE s.workspace=? AND s.parent=? AND (({INTERACTIVE_TURN} AND EXISTS (
              SELECT 1 FROM events reply JOIN json_each(reply.body,'$.calls') AS c
              WHERE reply.stream=s.id AND reply.kind IN ('attempt.settled','attempt.reconciled')
                AND json_extract(c.value,'$.name') IN ({placeholders})
          )) OR (s.category=? AND EXISTS (
              SELECT 1 FROM events review WHERE review.stream=s.id AND review.kind='darwin.checkpoint'
                AND json_extract(review.body,'$.pending_approval.kind')='file'
                AND json_extract(review.body,'$.pending_approval.act.action.name') IN ({placeholders})
          )))
        ORDER BY opening.rowid DESC LIMIT 1
    """, (workspace, parent, *_EDIT_TOOLS, INTERACTIVE_DARWIN_RECORDING, *_EDIT_TOOLS)).fetchone()
    return row["id"] if row else None


def recorded_file_edits(turn):
    """List the turn's native edit proposals in stable operation order."""
    return [(step, call) for step, value in sorted(turn.steps.items()) for call in value["calls"]
            if call["name"] in _EDIT_TOOLS]


def turn_edit_entries(turn, *, offset=0):
    return [_entry(turn, step, call, index) for index, (step, call) in enumerate(recorded_file_edits(turn), offset + 1)]


def select_edit_page(rows, operation, page):
    if operation is not None and not 1 <= operation <= len(rows):
        raise ValueError("No edit at that operation number")
    if not rows:
        if page != 1:
            raise ValueError("No saved diff pages")
        return None
    newest = next((entry["operation"] for entry, _ in reversed(rows) if entry["state"] in _PENDING), len(rows))
    entry, diff = rows[(operation or newest) - 1]
    count = max(1, (len(diff or "") + _PATCH_PAGE_CHARS - 1) // _PATCH_PAGE_CHARS)
    if not 1 <= page <= count:
        raise ValueError(f"Use a diff page from 1 through {count}")
    offset = (page - 1) * _PATCH_PAGE_CHARS
    return {**entry, "page": page, "page_count": count,
            "reviewed_diff": diff[offset:offset + _PATCH_PAGE_CHARS] if diff is not None else None}


def read_turn_diff(journal, workspace: str, turn_id: str | None = None, *, parent: str | None = None,
                   operation: int | None = None, page: int = 1, shared: bool = False) -> dict:
    """Select one bounded reviewed diff from the local journal, including interrupted turns."""
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            ident = UUID(turn_id).hex if turn_id is not None else _latest_edit_turn(db, workspace, parent)
            if ident is None:
                return {"turn_id": None, "operations": [], "selected": None}
            stream = db.execute("SELECT category, parent FROM streams WHERE workspace=? AND id=?",
                                (workspace, ident)).fetchone()
            if stream is None:
                raise ValueError("No recorded turn in this workspace")
            if parent is not None and (stream["parent"] != parent or stream["category"] not in {"coding", INTERACTIVE_DARWIN_RECORDING}):
                raise ValueError("The turn is outside this recorded conversation")
            if stream["category"] in {INTERACTIVE_DARWIN_RECORDING, "darwin-headless"}:
                from wairu.sessions.darwin_edit_views import load_darwin_edit_history

                turn, history = load_darwin_edit_history(db, journal, workspace, ident, stream, shared_only=shared)
                rows = history.rows
                return {"turn_id": ident, "through_seq": turn.writer.tail,
                        "state": "abandoned" if turn.abandoned else "open" if turn.pending else "closed",
                        "operations": [entry for entry, _ in rows], "selected": select_edit_page(rows, operation, page)}
            turn = CodingReceipts(journal, workspace, ident, parent=parent)
            turn.load_in(db)
    except (FileNotFoundError, UninitializedJournal):
        if turn_id is not None:
            raise ValueError("No recorded turn in this workspace") from None
        return {"turn_id": None, "operations": [], "selected": None}

    rows = turn_edit_entries(turn)
    selected = select_edit_page(rows, operation, page)
    turn_state = "archived" if turn.archived else "closed" if turn.closed else "open"
    return {"turn_id": turn.id, "through_seq": turn.tail, "state": turn_state,
            "operations": [entry for entry, _ in rows], "selected": selected}


def turn_diff_command(parent: str, arguments: str) -> dict:
    fields = shlex.split(arguments)
    turn_id = fields.pop(0) if fields and not fields[0].startswith("-") else None
    options = dict(zip(fields[::2], fields[1::2], strict=False))
    if len(options) * 2 != len(fields) or options.keys() - {"--operation", "--page"}:
        raise ValueError("Use /diff [TURN] [--operation N] [--page N]")
    try:
        params = {flag[2:]: int(value) for flag, value in options.items()}
    except ValueError:
        raise ValueError("Use integer operation and page numbers") from None
    return read_turn_diff(default_journal(), str(Path.cwd().resolve()), turn_id, parent=parent, **params)


def format_turn_diff(report: dict, workspace: Path, *, prefix: str = "/diff", inventory: bool = True,
                     heading: str | None = None, command: str | None = None) -> str:
    turn = report.get("turn_id")
    if not turn and heading is None:
        return "No recorded file edits in this conversation."
    lines = [heading or f"Recorded edits · turn {turn} · {report['state']} · through #{report['through_seq']}"]
    if (selected := report["selected"]) is None:
        return lines[0] + "\nNo recorded file edits."

    def display(path):
        source = Path(path)
        return source.relative_to(workspace).as_posix() if source.is_relative_to(workspace) else str(source)

    for row in report["operations"] if inventory else ():
        detail = ", ".join(display(file["path"]) for file in row["files"])
        lines.append(f"{row['operation']}. {row['tool']} · {row['state']}" + (f" · {detail}" if detail else ""))
    sequence = " · ".join(f"{title} #{selected[key]}" for key, title in (
        ("review_sequence", "review"), ("approval_sequence", "decision"),
        ("effect_sequence", "effect"), ("result_sequence", "result"),
    ) if selected[key] is not None)
    iteration = f"worker turn {selected['iteration'] + 1} · " if "iteration" in selected else ""
    lines.extend(("", f"Operation {selected['operation']} · {iteration}step {selected['step']} · {selected['state']}"))
    if sequence:
        lines.append(sequence)
    if selected.get("approval_source"):
        lines.append(f"Permission · {selected['approval_source']}")
    for file in selected["files"]:
        lines.append(f"{display(file['path'])} · {file['state']}")
    diff = selected["reviewed_diff"]
    if not isinstance(diff, str):
        lines.append("The journal has no saved text preview for this operation.")
    elif not diff:
        lines.append("The reviewed preview contains no text changes.")
    else:
        lines.extend(("", f"Reviewed diff · page {selected['page']}/{selected['page_count']}", diff.rstrip("\n")))
    if selected["page"] < selected["page_count"]:
        lines.append(f"Next page · {command or f'{prefix} {turn}'} --operation {selected['operation']} "
                     f"--page {selected['page'] + 1}")
    return _CONTROL.sub("", "\n".join(lines))
