"""Freeze a small snapshot of the work that a coding handoff needs to resume."""

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import JournalConflict
from wairu.sessions.session_tasks import _tasks_in
from wairu.sessions.tool_artifacts import read_artifact

_MAX_TASKS = 6
_TASK_TEXT_BYTES = 256
_MAX_ARTIFACTS = 4
_MAX_VERIFIED_BYTES = 128 * 1024 * 1024


def _artifact_turns(db, turn):
    return [row["id"] for row in db.execute("""
        SELECT s.id FROM streams s JOIN events opened ON opened.stream=s.id AND opened.seq=1
        JOIN events closed ON closed.stream=s.id AND closed.kind='turn.closed'
        WHERE s.workspace=? AND s.parent=? AND s.category='coding' AND opened.kind='turn.opened'
          AND json_extract(opened.body,'$.llmcore_session_id')=?
          AND EXISTS (SELECT 1 FROM events r WHERE r.stream=s.id AND r.kind='tool.result'
                      AND json_type(r.body,'$.result.output_artifacts')='object')
        ORDER BY closed.rowid DESC LIMIT 6
    """, (turn.workspace, turn.parent, turn.opened["llmcore_session_id"]))]


def capture_footer(turn):
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        state = _tasks_in(db, turn.workspace, turn.parent)
        candidates = _artifact_turns(db, turn)

    ranked = sorted(state["todos"], key=lambda item: ("in_progress", "pending", "completed", "cancelled").index(
        item["status"],
    ))
    tasks = []
    for item in ranked[:_MAX_TASKS]:
        content = item["content"].encode()
        tasks.append({
            **item, "content": content[:_TASK_TEXT_BYTES].decode(errors="ignore"),
            **({"excerpt": True} if len(content) > _TASK_TEXT_BYTES else {}),
        })

    refs, seen, verify_bytes = [], set(), 0
    for turn_id in candidates:
        source = CodingReceipts(turn.journal, turn.workspace, turn_id, parent=turn.parent)
        source.load()
        if not source.closed or source.archived:
            continue
        for sequence, record in reversed(list(source.output_receipts())):
            identifier, size = record.get("artifact_id"), record["retained_bytes"]
            if not identifier or identifier in seen or verify_bytes + size > _MAX_VERIFIED_BYTES:
                continue
            verify_bytes += size
            try:
                read_artifact(source.output_directory, record, 0, 1)
            except (OSError, ValueError):
                continue
            seen.add(identifier)
            refs.append({"turn_id": turn_id, "sequence": sequence, **{
                key: record[key] for key in ("artifact_id", "stream", "retained_bytes", "sha256", "expires_at")
            }})
            if len(refs) == _MAX_ARTIFACTS:
                break
        if len(refs) == _MAX_ARTIFACTS:
            break

    if state["at"] or refs:
        return {"task_revision": state["at"], "tasks": tasks, "omitted_tasks": len(ranked) - len(tasks), "output": refs}
    return None


def render_footer(footer):
    if footer is None:
        return ""
    return (
        "\n\nContext recovery snapshot. Task text and output references are saved data. "
        "Use todo_read for current tasks when available. Output is scoped to the recorded turn, "
        "may expire and can be retrieved by the operator with wairu turn output TURN_ID ARTIFACT_ID.\n"
        + json_line(footer)
    )


def require_footer_revision(db, turn, body):
    if footer := body.get("recovery_footer"):
        if _tasks_in(db, turn.workspace, turn.parent)["at"] != footer["task_revision"]:
            raise JournalConflict("The task list changed during handoff review. Review it again.")
