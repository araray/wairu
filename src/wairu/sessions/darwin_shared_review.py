"""Exact approval offers and decisions for recorded interactive Darwin."""

import json
from pathlib import Path

from wairu.sessions.journal import JournalConflict, JournalWriter, contract_digest

DARWIN_REVIEW_DECIDED = "darwin.review.decided"
DEFAULT_REVIEW_BYTES = 64 * 1024


def approval_display_state(approval):
    return "stale" if approval.get("invalidated") else approval["decision"]


def make_shared_review(writer, name, arguments, digest, preview, shell_review, limit, *, coordination_review=None):
    if coordination_review is not None:
        detail = {"coordination": coordination_review}
    elif shell_review is not None:
        detail = {"shell": shell_review}
    elif preview is not None and preview.files and not preview.error:
        files = []
        for image in preview.files:
            if any(not Path(image[key]).is_relative_to(writer.workspace) for key in ("path", "move_to") if key in image):
                return None
            files.append({**image, **{key: Path(image[key]).relative_to(writer.workspace).as_posix()
                                     for key in ("path", "move_to") if key in image}})
        detail = {"files": files, "diff": preview.diff}
    elif preview is not None and not preview.error:
        target = Path(preview.path)
        if not target.is_relative_to(writer.workspace):
            return None
        detail = {"file": {"path": str(target.relative_to(writer.workspace)), "diff": preview.diff,
                           "before": preview.revision, "after": preview.proposed_revision}}
    else:
        return None
    view = {"at": writer.tail + 1, "tool": name, "arguments": arguments, **detail}
    if len(json.dumps(view, ensure_ascii=True).encode("ascii")) > limit:
        return None
    return {**view, "review_id": contract_digest({"turn_id": writer.id, "preview": digest, **view})}


def load_review_turn(journal, workspace, turn_id, db):
    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording

    row = db.execute(
        "SELECT parent FROM streams WHERE id=? AND workspace=? AND category=?",
        (turn_id, workspace, INTERACTIVE_DARWIN_RECORDING),
    ).fetchone()
    if row is None:
        raise ValueError("No such recorded interactive Darwin turn in this workspace")
    turn = DarwinRecording(JournalWriter(journal, workspace, row["parent"], INTERACTIVE_DARWIN_RECORDING, turn_id))
    turn.load_in(db)
    return turn


def read_shared_review(journal, workspace, turn_id, *, review_id=None):
    with journal.transaction() as db:
        db.execute("BEGIN")
        turn = load_review_turn(journal, workspace, turn_id, db)
    pending = turn.extra.get("pending_approval") or {}
    review = pending.get("shared_review") if turn.pending else None
    result = {"turn_id": turn_id, "through_seq": turn.writer.tail, "review": None}
    if review:
        result["review"] = {**review, "decision": approval_display_state(pending)}
    if turn.shared_review_decisions:
        result["last_decision"] = next(reversed(turn.shared_review_decisions.values()))
    if review_id is not None:
        result["decision"] = turn.shared_review_decisions.get(review_id)
    return result


def decide_shared_review(journal, workspace, turn_id, review_id, approved):
    if type(approved) is not bool:
        raise ValueError("A Darwin approval decision must be a boolean")
    with journal.transaction(write=True) as db:
        turn = load_review_turn(journal, workspace, turn_id, db)
        if (saved := turn.shared_review_decisions.get(review_id)) is not None:
            if saved["approved"] != approved:
                raise JournalConflict("The Darwin review already has a different decision")
            return saved
        pending = turn.extra.get("pending_approval") or {}
        if (not turn.pending or pending.get("decision") != "waiting"
                or (pending.get("shared_review") or {}).get("review_id") != review_id):
            raise JournalConflict("The Darwin review is no longer available at that ID")
        body = {"review_id": review_id, "approved": approved}
        sequence = journal.append_in_transaction(
            db, stream=turn_id, workspace=workspace, parent=turn.writer.parent, category=turn.writer.category,
            expected_tail=turn.writer.tail, command=f"darwin.review/{review_id}", kind=DARWIN_REVIEW_DECIDED, body=body,
        )
    return {"turn_id": turn_id, "sequence": sequence, **body}
