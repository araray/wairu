"""Read the shell outcomes of a recorded coding turn for the owner terminal."""

import asyncio
from pathlib import Path
from uuid import UUID

from wairu.host.artifacts import artifact_catalog
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import UninitializedJournal, default_journal
from wairu.sessions.tool_outcomes import shell_exit_label, shell_result_summary

_EXCERPT_CHARS = 1200
_EXCERPT_LINES = 10
_DISPLAY_LIMIT = 20
_OUTPUT_USAGE = "Use /tools output [TURN [ARTIFACT [OFFSET]]]."


def _latest_check_turn(db, workspace, parent):
    row = db.execute("""
        SELECT s.id FROM streams s
        WHERE s.workspace=? AND s.category='coding' AND s.parent=?
          AND EXISTS (
              SELECT 1 FROM events reply JOIN json_each(reply.body,'$.calls') AS c
              WHERE reply.stream=s.id AND reply.kind IN ('attempt.settled','attempt.reconciled')
                AND json_extract(c.value,'$.name')='run_command'
          )
        ORDER BY s.rowid DESC LIMIT 1
    """, (workspace, parent)).fetchone()
    return row["id"] if row else None


def _load_turn(journal, workspace, parent, requested):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            ident = requested or _latest_check_turn(db, workspace, parent)
            if ident is None:
                return None
            if not db.execute(
                "SELECT 1 FROM streams WHERE workspace=? AND category='coding' AND parent=? AND id=?",
                (workspace, parent, ident),
            ).fetchone():
                raise ValueError("The turn is outside this recorded conversation.")
            turn = CodingReceipts(journal, workspace, ident, parent=parent)
            turn.load_in(db)
            return turn
    except (FileNotFoundError, UninitializedJournal):
        if requested is not None:
            raise ValueError("No recorded turn in this workspace.") from None
        return None


def tool_output_access(parent: str, requested: str | None):
    """Locate the conversation's retained tool output before granting a local reader."""
    from wairu.host.artifact_access import ArtifactAccess

    try:
        ident = UUID(requested).hex if requested is not None else None
    except ValueError:
        raise ValueError(_OUTPUT_USAGE) from None
    workspace = str(Path.cwd().resolve())
    try:
        with default_journal().transaction() as db:
            if ident is None:
                row = db.execute("""
                    SELECT s.id FROM streams s
                    WHERE s.workspace=? AND s.category='coding' AND s.parent=?
                      AND EXISTS (
                        SELECT 1 FROM events e WHERE e.stream=s.id AND e.kind='tool.result'
                          AND (json_type(e.body,'$.result.output_artifacts')='object'
                               OR json_type(e.body,'$.result.mcp_output')='object'
                               OR json_type(e.body,'$.result.mcp_inline_output')='object')
                      )
                    ORDER BY s.rowid DESC LIMIT 1
                """, (workspace, parent)).fetchone()
            else:
                row = db.execute(
                    "SELECT id FROM streams WHERE workspace=? AND category='coding' AND parent=? AND id=?",
                    (workspace, parent, ident),
                ).fetchone()
    except (FileNotFoundError, UninitializedJournal):
        row = None
    if row is None:
        raise ValueError("The turn is outside this recorded conversation." if ident else
                         "No saved tool output in this conversation.")
    return ArtifactAccess(workspace, "turn", row["id"])


async def tool_output_report(parent: str, arguments: str) -> str:
    from wairu.host.artifact_access import format_artifact_page, visible_artifact_text

    fields = arguments.split()
    if len(fields) > 3:
        raise ValueError(_OUTPUT_USAGE)
    access = await asyncio.to_thread(tool_output_access, parent, fields[0] if fields else None)
    if len(fields) <= 1:
        report = await access.catalog()
        lines = [f"Retained tool output · {access.stream_id}"]
        for item in report["artifacts"]:
            label = visible_artifact_text(item.get("label") or item.get("stream") or "output")
            lines.append(f"{item['artifact_id']} · {label} · {item['state']} · {item['retained_bytes']:,} bytes")
        if report["artifacts"]:
            lines.append(f"/tools output {access.stream_id} ARTIFACT · Read a verified page")
        else:
            lines.append("No retained artifacts in this turn.")
        if report["next_after"] is not None:
            lines.append(f"wairu turn artifacts {access.stream_id} --after {report['next_after']} · More artifacts")
        return "\n".join(lines)
    try:
        artifact = UUID(fields[1]).hex
        if len(fields) == 3 and (len(fields[2]) > 19 or not fields[2].isascii() or not fields[2].isdecimal()):
            raise ValueError
        offset = int(fields[2]) if len(fields) == 3 else 0
    except ValueError:
        raise ValueError(_OUTPUT_USAGE) from None
    page, data = await access.open(artifact, offset=offset)
    item = page["artifact"]
    text, end = format_artifact_page(item, data, page["start"], page["end"])
    lines = [f"Verified bytes [{offset}, {end}) of {item['retained_bytes']:,} · {artifact}", text]
    if end < item["retained_bytes"]:
        lines.append(f"/tools output {access.stream_id} {artifact} {end} · Next bytes")
    return "\n".join(lines)


def recorded_shell_outcome(turn, key):
    saved = turn.results.get(key)
    if turn.approvals.get(key, {}).get("approved") is False:
        return "denied", {}
    if saved is None:
        if key in turn.effects:
            return "exit unconfirmed", {}
        if key in turn.requests and key not in turn.approvals:
            return "awaiting approval", {}
        return "no execution recorded", {}
    execution = saved["result"]
    outcome = shell_result_summary("run_command", execution)
    if "shell_owner_result" in saved:
        label = f"operator observed {shell_exit_label(outcome)}" if "exit_code" in outcome else "operator marked exit unknown"
        return label, execution
    if "exit_code" in outcome:
        return shell_exit_label(outcome), execution
    state = outcome.get("state")
    if state == "detached":
        return f"detached · job {outcome['job_id']}", execution
    if state in ("blocked", "cancelled", "failed"):
        return state, execution
    return "exit unconfirmed" if saved["executed"] else "did not run", execution


def recorded_shell_calls(turn):
    """List shell calls in their stable inspection order."""
    return [(step, call) for step, entry in sorted(turn.steps.items()) for call in entry["calls"]
            if call["name"] == "run_command"]


def _excerpt(text):
    lines = text.splitlines(keepends=True)
    if len(lines) > _EXCERPT_LINES:
        half = _EXCERPT_LINES // 2
        omission = f"[… {len(lines) - _EXCERPT_LINES:,} lines omitted …]\n"
        text = "".join([*lines[:half], omission, *lines[-half:]])
    if len(text) > _EXCERPT_CHARS:
        half = _EXCERPT_CHARS // 2
        text = f"{text[:half]}\n[… excerpt shortened …]\n{text[-half:]}"
    return text.rstrip("\n")


def _command(call):
    value = call["arguments"].get("command")
    return value if isinstance(value, str) and value else "Command unavailable"


def _check_label(number, state, call):
    command = " ".join(_command(call).split())
    if len(command) > 120:
        command = command[:117] + "…"
    return f"{number} · {state} · {command}"


def _check_detail(number, state, call, execution, sequence):
    lines = [f"{number} · {state}", _excerpt(_command(call))]
    if sequence is not None:
        lines.append(f"Result receipt · {sequence}")
    if error := execution.get("error"):
        lines.extend(["Error", _excerpt(str(error))])
    payload = execution.get("result") or {}
    for stream in ("stdout", "stderr"):
        if isinstance(payload, dict) and isinstance(output := payload.get(stream), str) and output:
            lines.extend([stream, _excerpt(output)])
    return lines


def shell_check_snapshot(parent, requested=None):
    """Return recent shell results from one conversation and their exact artifacts."""
    try:
        ident = UUID(requested).hex if requested is not None else None
    except ValueError:
        raise ValueError("Use /tools checks pick [TURN].") from None
    workspace = str(Path.cwd().resolve())
    turn = _load_turn(default_journal(), workspace, parent, ident)
    if turn is None:
        raise ValueError("No recorded shell commands in this conversation.")
    artifacts = {}
    for sequence, record in turn.output_receipts():
        if record["stream"] in {"stdout", "stderr"}:
            artifacts.setdefault(sequence, []).append((sequence, record))
    checks = recorded_shell_calls(turn)
    first = max(0, len(checks) - _DISPLAY_LIMIT)
    rows = []
    for number, (step, call) in enumerate(checks[first:], first + 1):
        key = turn.call_key(step, call["id"])
        state, execution = recorded_shell_outcome(turn, key)
        sequence = turn.result_sequences.get(key)
        rows.append({
            "number": number, "label": _check_label(number, state, call),
            "detail": "\n".join(_check_detail(number, state, call, execution, sequence)),
            "output": artifacts.get(sequence, []),
        })
    return {"workspace": workspace, "turn_id": turn.id, "through_seq": turn.tail,
            "output_directory": turn.output_directory, "earlier": first, "checks": rows}


def shell_check_output_catalog(snapshot, receipts):
    return artifact_catalog("turn", snapshot["turn_id"], snapshot["output_directory"], snapshot["through_seq"],
                            receipts, after=0, through=snapshot["through_seq"], limit=len(receipts))


def checks_report(parent: str, query: str) -> str:
    fields = query.split()
    if fields and fields[0].casefold() == "pick":
        raise ValueError("/tools checks pick opens the AVUI browser. Use /tools checks [TURN [CALL_NUMBER]] here.")
    if len(fields) > 2:
        raise ValueError("Use /tools checks [TURN [CALL_NUMBER]].")
    try:
        requested = UUID(fields[0]).hex if fields else None
        position = int(fields[1]) if len(fields) == 2 else None
    except ValueError:
        raise ValueError("Use /tools checks [TURN [CALL_NUMBER]].") from None
    turn = _load_turn(default_journal(), str(Path.cwd().resolve()), parent, requested)
    if turn is None:
        return "No recorded shell commands in this conversation."
    checks = recorded_shell_calls(turn)
    lines = [f"Shell checks · {turn.id}"]
    if position is None and not checks:
        return "\n".join([*lines, "No shell commands in this turn."])
    if position is None:
        first = max(0, len(checks) - _DISPLAY_LIMIT)
        if first:
            lines.append(f"{first} earlier calls. Open any call by number.")
        for number, (step, call) in enumerate(checks[first:], first + 1):
            state, _ = recorded_shell_outcome(turn, turn.call_key(step, call["id"]))
            lines.append(_check_label(number, state, call))
        return "\n".join([*lines, f"/tools checks {turn.id} NUMBER · Read a saved result"])
    if not 1 <= position <= len(checks):
        raise ValueError("No shell call at that number.")
    step, call = checks[position - 1]
    key = turn.call_key(step, call["id"])
    state, execution = recorded_shell_outcome(turn, key)
    lines.extend(_check_detail(position, state, call, execution, turn.result_sequences.get(key)))
    artifacts = execution.get("output_artifacts") or {}
    for stream in ("stdout", "stderr"):
        if record := artifacts.get(stream):
            lines.append(f"/tools output {turn.id} {record['artifact_id']} · Open retained output ({stream})")
    return "\n".join(lines)
