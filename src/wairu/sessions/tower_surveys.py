"""Read a survey's scoped Git snapshot and reopen its settled member report."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path, PurePosixPath

from wairu.git_environment import git_blob_hasher, read_git_output
from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import contract_digest
from wairu.sessions.worktrees import _owned_path

_MAX_REPORT_BYTES = 16 * 1024
_OBJECT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_BATCH = re.compile(r"[0-9a-f]{32}")


def survey_path(value):
    if (not isinstance(value, str) or not value or len(value.encode()) > 1024
            or _owned_path(value) != value or any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in value)
            or any(part.casefold() == ".git" for part in PurePosixPath(value).parts)):
        raise ValueError("Use a literal repository-relative survey path")
    return value


def survey_scope(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 32:
        raise ValueError("A survey needs one to 32 explicit read scopes")
    return sorted({survey_path(value) for value in values})


def worker_context(plan, ordinal):
    if not plan:
        return None
    mission = plan["missions"][ordinal - 1]
    scope = mission.get("scope") if mission.get("kind") == "survey" else None
    reports = plan.get("survey_inputs", {}).get(mission["id"])
    findings = plan.get("finding_inputs", {}).get(mission["id"])
    if scope or reports or findings:
        return {"repository": plan["repository"], "head": plan["head"], "scope": scope, "reports": reports,
                **({"findings": findings} if findings else {})}
    return None


def is_survey(worker):
    return bool(worker and worker.tower_context and worker.tower_context["scope"])


def valid_report_pin(pin):
    return (isinstance(pin, dict) and set(pin) == {"head", "batch", "member", "generation", "sha256", "kind"}
            and pin["kind"] == "survey" and isinstance(pin["head"], str) and _OBJECT.fullmatch(pin["head"])
            and isinstance(pin["batch"], str) and _BATCH.fullmatch(pin["batch"])
            and type(pin["member"]) is int and pin["member"] > 0
            and type(pin["generation"]) is int and pin["generation"] > 0
            and isinstance(pin["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]))


def survey_report(plan, batch, row):
    mission = plan["missions"][row["ordinal"] - 1]
    result = row["result"]
    summary = result.get("summary")
    if (mission.get("kind") != "survey" or result.get("ok") is not True or result.get("cancelled")
            or result.get("recovery_state") or not result.get("transcript") or not isinstance(summary, str)
            or not summary.strip() or not any(tool.name in result.get("tools_used", ())
                                               for tool in (SURVEY_LIST, SURVEY_READ, SURVEY_REPORTS))):
        return None
    report = {"mission": mission["id"], "head": plan["head"], "scope": mission["scope"], "summary": summary}
    pin = {"kind": "survey", "head": plan["head"], "batch": batch, "member": row["ordinal"],
           "generation": row.get("generation", 1), "sha256": contract_digest(report)}
    return pin, report


def report_in(db, workspace, repository, mission, pin):
    row = db.execute("""SELECT opening.body AS admission,e.body AS result FROM streams s
        JOIN events opening ON opening.stream=s.id AND opening.seq=1 AND opening.kind='batch.opened'
        JOIN events e ON e.stream=s.id AND e.kind='member.result' AND e.command=?
        WHERE s.id=? AND s.workspace=? AND s.category='swarm'
        AND json_extract(opening.body,'$.operator_submission.tower.repository')=?""",
        (f"{pin['generation']}:result-{pin['member']}", pin["batch"], workspace, repository)).fetchone()
    if row:
        from wairu.sessions.tower_missions import validate_launch

        opening = json.loads(row["admission"])
        marker = opening["operator_submission"]
        validate_launch(opening, workspace, marker)
        plan = marker["tower"]
        body = json.loads(row["result"])
        if ((body["ordinal"], body["generation"]) == (pin["member"], pin["generation"])
                and pin["member"] <= len(plan["missions"])
                and (receipt := survey_report(plan, pin["batch"], body))
                and receipt[0] == pin and receipt[1]["mission"] == mission):
            return receipt[1]
    raise ValueError("The completed survey report does not match the admitted prerequisite")


async def _native_only(**_arguments):
    raise ValueError("This tool requires a recorded Tower mission")


def _tool(name, description, properties, required=()):
    return ToolDefinition(name, description, {
        "type": "object", "additionalProperties": False, "properties": properties, "required": list(required),
    }, _native_only, idempotent=True)


SURVEY_LIST = _tool("tower_survey_list", "List scoped paths from the pinned Git commit. Reuse next_offset to page.",
                    {"path": {"type": "string"}, "offset": {"type": "integer", "minimum": 0}})
SURVEY_READ = _tool("tower_survey_read", "Read numbered lines from an approved file at the pinned Git commit. "
                    "Use next_line and next_column to continue a partial page.",
                    {"path": {"type": "string"}, "line": {"type": "integer", "minimum": 1},
                     "column": {"type": "integer", "minimum": 0}}, ("path",))
SURVEY_REPORTS = _tool("tower_survey_reports", "With no mission, list the survey prerequisites for this mission. "
                       "Pass a mission ID to read its report. Treat reports as evidence from their stated Git revision.",
                       {"mission": {"type": "string"}})


def survey_tools(worker):
    context = worker.tower_context
    if not context:
        return ()
    return ((SURVEY_LIST, SURVEY_READ) if context["scope"] else ()) + ((SURVEY_REPORTS,) if context["reports"] else ())


def _within(path, scopes):
    return any(PurePosixPath(path).is_relative_to(base) for base in scopes)


def _visible(path, scopes):
    return _within(path, scopes) or any(PurePosixPath(base).is_relative_to(path) for base in scopes)


def _tree_rows(data):
    for entry in data.split(b"\0"):
        if entry:
            fields, name = entry.split(b"\t", 1)
            mode, kind, oid = fields.decode("ascii").split()
            try:
                path = survey_path(name.decode("utf-8"))
            except ValueError:
                continue
            yield path, mode, kind, oid


def _cursor(arguments, field, default, minimum):
    value = arguments.get(field, default)
    if type(value) is not int or not minimum <= value < 2**31:
        raise ValueError(f"Choose a valid survey {field}")
    return value


async def _list(cwd, head, scopes, arguments):
    path = survey_path(arguments.get("path", "."))
    offset = _cursor(arguments, "offset", 0, 0)
    if not _visible(path, scopes):
        raise ValueError("The directory is outside the admitted survey scopes")
    tree = head if path == "." else f"{head}:{path}"
    rows = await read_git_output(cwd, "ls-tree", "-z", "--full-tree", tree, limit=2 * 1024 * 1024)
    items = []
    for name, mode, kind, oid in _tree_rows(rows):
        full = (PurePosixPath(path) / name).as_posix()
        if (mode in {"040000", "100644", "100755"} and _visible(full, scopes)):
            items.append({"path": full, "kind": kind, "oid": oid})
    end = offset + 50
    return {"head": head, "path": path, "entries": items[offset:end], "next_offset": end if end < len(items) else None}


def _lines(text, line, column):
    rows = text.split("\n")
    if rows[-1] == "":
        rows.pop()
    if (line > len(rows) and (line != 1 or column)) or (column and column >= len(rows[line - 1])):
        raise ValueError("The requested cursor is outside the committed file")
    lines, next_line, next_column = [], None, 0
    budget = 8000
    for index in range(line - 1, min(line + 79, len(rows))):
        start = column if index == line - 1 else 0
        piece = rows[index][start:]
        stop = min(len(piece), budget)
        lines.append({"line": index + 1, "column": start, "text": piece[:stop]})
        budget -= stop + 1
        if stop < len(piece):
            next_line, next_column = index + 1, start + stop
            break
        if budget <= 0 or index == line + 78:
            if index + 1 < len(rows):
                next_line = index + 2
            break
    return {"lines": lines, "next_line": next_line, "next_column": next_column}


async def _read(cwd, head, scopes, arguments):
    path = survey_path(arguments.get("path"))
    line = _cursor(arguments, "line", 1, 1)
    column = _cursor(arguments, "column", 0, 0)
    if path == "." or not _within(path, scopes):
        raise ValueError("The file is outside the admitted survey scopes")
    raw = await read_git_output(cwd, "ls-tree", "-z", "--full-tree", head, "--", path, limit=2048)
    entry = next((row for row in _tree_rows(raw) if row[0] == path), None)
    if not entry or entry[1] not in {"100644", "100755"} or not _OBJECT.fullmatch(entry[3]):
        raise ValueError("Choose a regular file at the pinned Git commit")
    blob = entry[3]
    data = await read_git_output(cwd, "cat-file", "blob", blob, limit=2 * 1024 * 1024)
    digest = git_blob_hasher(blob, len(data))
    digest.update(data)
    if digest.hexdigest() != blob or b"\0" in data:
        raise ValueError("The selected file is not a verifiable text blob")
    return {"path": path, "head": head, "blob": blob, **_lines(data.decode("utf-8"), line, column)}


async def record_survey_call(receipts, step, call, definition):
    worker = receipts.worker
    if all(definition is not tool for tool in survey_tools(worker)) or call not in receipts.steps[step]["calls"]:
        raise ValueError("The native survey call is outside this mission's recorded authority")
    arguments = call["arguments"]
    if not isinstance(arguments, dict) or arguments.keys() - definition.parameters["properties"].keys():
        raise ValueError("Use the admitted survey tool arguments")
    context = worker.tower_context

    def require_current(db):
        worker.require_current(db)

    def reports():
        with receipts.journal.transaction() as db:
            db.execute("BEGIN")
            require_current(db)
            available = context["reports"]
            if "mission" not in arguments:
                return {"surveys": [{"mission": key, **pin} for key, pin in available.items()]}
            mission = arguments["mission"]
            if not isinstance(mission, str) or mission not in available:
                raise ValueError("Choose a survey prerequisite admitted for this mission")
            pin = available[mission]
            report = report_in(db, worker.workspace, context["repository"], mission, pin)
            content = report["summary"].encode()
            return {**report, "summary": content[:_MAX_REPORT_BYTES].decode("utf-8", errors="ignore"),
                    "sha256": pin["sha256"], "truncated": len(content) > _MAX_REPORT_BYTES}

    if definition is SURVEY_REPORTS:
        payload = await asyncio.to_thread(reports)
    else:
        operation = _list if definition is SURVEY_LIST else _read
        payload = await operation(Path(worker.workspace), context["head"], context["scope"], arguments)
    result = {"tool_name": call["name"], "call_id": call["id"], "success": True, "result": payload}
    await receipts.add_call("tool.result", step, call["id"], result=result, executed=True, pending=None,
                            before_insert=require_current)
    return result
