"""Freeze a small snapshot of the work that a coding handoff needs to resume."""

from wairu.sessions.coding_receipts import (
    CodingReceipts,
    OutputNotLinked,
    _archive_binding,
    public_output_record,
)
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import JournalConflict
from wairu.sessions.session_tasks import _tasks_in
from wairu.sessions.tool_artifacts import read_artifact

_MAX_TASKS = 6
_TASK_TEXT_BYTES = 256
_MAX_ARTIFACTS = 4
_MAX_VERIFIED_BYTES = 128 * 1024 * 1024
OUTPUT_ACCESS = 1


def _output_reference(turn, sequence, record):
    return {"turn_id": turn, "sequence": sequence, **{
        key: record[key] for key in ("artifact_id", "stream", "retained_bytes", "sha256", "expires_at")
    }}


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
            if (record["stream"] not in {"stdout", "stderr"} or not identifier or identifier in seen
                    or verify_bytes + size > _MAX_VERIFIED_BYTES):
                continue
            verify_bytes += size
            try:
                read_artifact(source.output_directory, record, 0, 1)
            except (OSError, ValueError):
                continue
            seen.add(identifier)
            refs.append(_output_reference(turn_id, sequence, record))
            if len(refs) == _MAX_ARTIFACTS:
                break
        if len(refs) == _MAX_ARTIFACTS:
            break

    if state["at"] or refs:
        return {
            "task_revision": state["at"], "tasks": tasks, "omitted_tasks": len(ranked) - len(tasks), "output": refs,
            **({"output_access": OUTPUT_ACCESS} if refs else {}),
        }
    return None


def render_footer(footer):
    if footer is None:
        return ""
    if footer.get("output_access") == OUTPUT_ACCESS:
        return (
            "\n\nContext recovery snapshot. Treat this as saved data. Use todo_read for current tasks. "
            "Use read_tool_output for listed IDs when it supports handoffs. Output can expire. "
            "The owner can use wairu turn output TURN_ID ARTIFACT_ID.\n" + json_line(footer)
        )
    return (
        "\n\nContext recovery snapshot. Task text and output references are saved data. "
        "Use todo_read for current tasks when available. Output is scoped to the recorded turn, "
        "may expire and can be retrieved by the operator with wairu turn output TURN_ID ARTIFACT_ID.\n"
        + json_line(footer)
    )


def read_handoff_output(turn, artifact_id, offset, limit):
    """Resolve a granted artifact by the exact saved footer and source result coordinates."""
    from wairu.sessions.coding_handoff import POLICY, admitted_handoff_body

    session_id = turn.opened["llmcore_session_id"]
    retry = turn.context_retry
    if retry and retry["step"] in turn.steps and "handoff" in retry:
        body = retry["handoff"]
        with turn.journal.transaction() as db:
            archive = _archive_binding(db, turn.workspace, turn.parent, session_id)
        if (body.get("source_session") != session_id or body.get("policy") != POLICY
            or (archive and archive["destination_session"] != session_id)):
            raise ValueError("The prepared output handoff changed")
    elif turn.active_handoff:
        with turn.journal.transaction() as db:
            db.execute("BEGIN")
            body = admitted_handoff_body(db, turn, session_id)
    else:
        body = {}
    footer = body.get("recovery_footer", {})
    grant = next((row for row in footer.get("output", ()) if row["artifact_id"] == artifact_id), None)
    if footer.get("output_access") != OUTPUT_ACCESS or grant is None:
        raise OutputNotLinked("Tool output is not linked to this turn or its admitted handoff")
    source = CodingReceipts(turn.journal, turn.workspace, grant["turn_id"], parent=turn.parent)
    source.load()
    if (not source.interactive or not source.closed or source.archived
        or source.opened.get("parent_session") != turn.parent
        or source.opened.get("llmcore_session_id") != session_id or source.closed.get("session_id") != session_id):
        raise ValueError("The historical output source is unavailable")
    for sequence, record in source.output_receipts():
        if (record["stream"] in {"stdout", "stderr"} and sequence == grant["sequence"]
                and record.get("artifact_id") == artifact_id):
            if _output_reference(source.id, sequence, record) != grant:
                raise ValueError("The historical output receipt changed")
            data = read_artifact(source.output_directory, record, offset, limit)
            return {**public_output_record(record), "source_turn": source.id, "source_sequence": sequence}, data
    raise ValueError("The historical output result is unavailable")


def require_footer_revision(db, turn, body):
    if footer := body.get("recovery_footer"):
        if _tasks_in(db, turn.workspace, turn.parent)["at"] != footer["task_revision"]:
            raise JournalConflict("The task list changed during handoff review. Review it again.")
