"""Pinned file coverage for native review workers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Event

from wairu.sessions.journal import contract_bytes, contract_digest
from wairu.sessions.swarm_source import REVIEW_FILE_READER, valid_committed_source

MAX_RANGES = 16
MISSING_FOREGROUND_READS = "Required source lines were not verified."
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_RANGE_FIELDS = {"path", "start", "end"}
_WORKSPACE_RANGE = re.compile(r"(.+):([1-9][0-9]{0,9})-([1-9][0-9]{0,9})")
_COMMITTED_RANGE = re.compile(r"(base|head):(.+):([1-9][0-9]{0,9})-([1-9][0-9]{0,9})")


def _valid_range(row, *, admitted, commits):
    fields = _RANGE_FIELDS | ({"revision"} if admitted else set())
    if commits:
        fields |= {"committed_source"} if admitted else {"side"}
    if not isinstance(row, dict) or row.keys() != fields:
        return False
    path = row["path"]
    return (
        isinstance(path, str) and 0 < len(path) <= 512 and path.isprintable()
        and not Path(path).is_absolute() and path != "." and Path(path).as_posix() == path
        and ".." not in Path(path).parts
        and all(type(row[field]) is int for field in ("start", "end"))
        and 1 <= row["start"] <= row["end"] < 2**31
        and (not admitted or isinstance(row["revision"], str) and _REVISION.fullmatch(row["revision"]))
        and (not commits or (valid_committed_source(row["committed_source"], commits) if admitted
                             else row["side"] in ("base", "head")))
    )


def align_member_evidence(value, fresh, continued, empty):
    """Expand legacy fresh-only evidence arrays to the recorded roster order."""
    if continued and isinstance(value, list) and len(value) == fresh:
        return [empty] * continued + value
    return value


def validate_required_reads(value, count, *, admitted=False, commits=None):
    if (not isinstance(value, list) or len(value) != count or not any(value)
            or any(not isinstance(rows, list) or len(rows) > MAX_RANGES
                   or any(not _valid_range(row, admitted=admitted, commits=commits) for row in rows)
                   or len({(row.get("side", row.get("committed_source", {}).get("side")),
                            row["path"], row["start"], row["end"]) for row in rows}) != len(rows)
                   for rows in value)):
        kind = "committed" if commits else "workspace"
        raise ValueError(f"Supply up to {MAX_RANGES} distinct {kind} file ranges per member in member_required_reads")
    return value


def validate_foreground_reads(value, count, *, admitted=False):
    rows = validate_required_reads(value, count, admitted=admitted)
    if not all(rows):
        raise ValueError("Name at least one required source range for every foreground Swarm item")
    return rows


def validate_nested_read_targets(value):
    if (not isinstance(value, list) or not 1 <= len(value) <= MAX_RANGES
            or any(not _valid_range(row, admitted=False, commits=None) for row in value)
            or len({(row["path"], row["start"], row["end"]) for row in value}) != len(value)):
        raise ValueError(f"Supply 1 to {MAX_RANGES} distinct workspace source ranges in nested_read_targets.")
    return value


def ranges_within(rows, allowed):
    return all(any(row["path"] == scope["path"] and scope["start"] <= row["start"] <= row["end"] <= scope["end"]
                   for scope in allowed) for row in rows)


def format_nested_read_targets(targets):
    return ["Approved child source ranges", *(f"  {row['path']}:{row['start']}-{row['end']}" for row in targets)]


def required_read_schema(max_members):
    return {
        "type": "array", "minItems": 1, "maxItems": max_members,
        "description": "One nonempty list of source ranges per item, in item order. "
                       "Use workspace-relative paths and inclusive line numbers.",
        "items": {
            "type": "array", "minItems": 1, "maxItems": MAX_RANGES,
            "items": {
                "type": "object", "additionalProperties": False, "required": ["path", "start", "end"],
                "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 512},
                               "start": {"type": "integer", "minimum": 1},
                               "end": {"type": "integer", "minimum": 1}},
            },
        },
    }


def assigned_read_page(workspace: str, rows, arguments: dict) -> dict:
    """Fill omitted numbered-page coordinates from an admitted source range."""
    path = arguments.get("path")
    if (not isinstance(path, str) or not path or "limit" in arguments
            or any(arguments.get(key) for key in ("tail_lines", "anchor", "symbol", "before", "after"))):
        return arguments
    start = arguments.get("offset")
    if "offset" in arguments and (type(start) is not int or start < 1):
        return arguments
    workspace_path = Path(workspace)
    target = workspace_path / path
    matches = [
        row for row in rows
        if workspace_path / row["path"] == target
        and (start is None or row["start"] <= start <= row["end"])
    ]
    if not matches:
        return arguments
    if start is None:
        start = min(row["start"] for row in matches)
    end = max(row["end"] for row in matches if row["start"] <= start)
    defaults = {"offset": start, "limit": end - start + 1, "expected_revision": matches[0]["revision"]}
    return {**defaults, **arguments}


def parse_committed_read_ranges(specs):
    ranges = []
    for spec in specs:
        match = _COMMITTED_RANGE.fullmatch(spec)
        if not match:
            raise ValueError("Use --require-read SIDE:PATH:FIRST-LAST with base or head and inclusive line numbers.")
        side, path, first, last = match.groups()
        ranges.append({"side": side, "path": path, "start": int(first), "end": int(last)})
    if ranges:
        try:
            validate_required_reads([ranges], 1, commits=True)
        except ValueError as exc:
            raise ValueError(f"Use --require-read for up to {MAX_RANGES} distinct committed file ranges with valid paths and lines.") from exc
    return ranges


def parse_workspace_read_ranges(specs):
    ranges = []
    for spec in specs:
        match = _WORKSPACE_RANGE.fullmatch(spec)
        if not match:
            raise ValueError("Use --require-workspace-read PATH:FIRST-LAST with inclusive line numbers.")
        path, first, last = match.groups()
        ranges.append({"path": path, "start": int(first), "end": int(last)})
    if ranges:
        validate_required_reads([ranges], 1)
    return ranges


def required_excerpt_size(text):
    """Measure the required rows actually rendered in a history replacement."""
    count = size = 0
    for line in text.split("\n"):
        if not line.startswith("{"):
            continue
        quote = json.loads(line)
        if not isinstance(quote, dict):
            raise ValueError("Invalid worker handoff quote")
        for excerpt in quote.get("required_read_excerpts", ()):
            lines = excerpt.get("lines") if isinstance(excerpt, dict) else None
            if not isinstance(lines, list) or not lines or not all(isinstance(row, str) for row in lines):
                raise ValueError("Invalid required read excerpt")
            count += len(lines)
            size += len(contract_bytes(excerpt))
    return count, size


def bind_required_reads(workspace, raw, roots, packets, worktrees):
    from wairu.plugins.line_reader import read_line_page
    from wairu.plugins.workspace import resolve_workspace_path

    bound, snapshots = [], {}
    for index, ranges in enumerate(raw):
        role = packets[index] if index < len(packets) else None
        if ranges and (not roots or worktrees.get(index + 1) or (
            role and "reader_tools" in role and "read_file_lines" not in role["reader_tools"]
        )):
            raise ValueError("Required reads need the native numbered reader in the launch workspace")
        pinned = []
        for row in ranges:
            supplied = Path(workspace) / row["path"]
            source = resolve_workspace_path(str(supplied), roots)
            if source != supplied or not source.is_file():
                raise ValueError(f"Required read must name a canonical workspace file: {row['path']}")
            if source not in snapshots:
                snapshots[source] = read_line_page(source, 1, 1, 0, "", 256, Event())
            snapshot = snapshots[source]
            if "revision" not in snapshot or snapshot["total_lines"] < row["end"]:
                raise ValueError(f"Required lines are unavailable in {row['path']}")
            pinned.append({**row, "revision": snapshot["revision"]})
        bound.append(pinned)
    return bound


async def bind_committed_required_reads(raw, reader, packets):
    if reader is None:
        raise ValueError("Required committed reads need access to read_review_file")
    bound, snapshots = [], {}
    for index, ranges in enumerate(raw):
        role = packets[index] if index < len(packets) else None
        if ranges and role and "reader_tools" in role and REVIEW_FILE_READER not in role["reader_tools"]:
            raise ValueError("Required committed reads need a role with read_review_file")
        pinned = []
        for row in ranges:
            side, path = row["side"], row["path"]
            if (side, path) not in snapshots:
                canonical, source, revision, lines = await reader.snapshot(path, side)
                if canonical != path:
                    raise ValueError(f"Required read must name a canonical committed file: {path}")
                snapshots[side, path] = source, revision, len(lines)
            source, revision, count = snapshots[side, path]
            if count < row["end"]:
                raise ValueError(f"Required lines are unavailable in {side}:{path}")
            pinned.append({"path": path, "start": row["start"], "end": row["end"], "revision": revision,
                           "committed_source": source})
        bound.append(pinned)
    return bound


def required_read_prompt(rows, *, review=None, batch_reads=False):
    reader = REVIEW_FILE_READER if rows and rows[0].get("committed_source") else "read_file_lines"
    heading = (f"Required evidence. Use {reader} to inspect each complete range at its pinned revision."
               if review is None else
               "Required evidence is still missing. Continue the original assignment and read these ranges.")
    if review is not None and reader == REVIEW_FILE_READER:
        heading += f" Use {reader} with the listed side."
    if batch_reads and reader == "read_file_lines":
        heading += " You can group up to four numbered requests in one read_file_ranges call."
    lines = []
    for index, row in enumerate(rows):
        missing = (row["start"], 0) if review is None else review["ranges"][index].get("missing")
        if missing is not None:
            line, column = missing
            cursor = ""
            if source := row.get("committed_source"):
                cursor = f"side {source['side']}, limit {min(200, row['end'] - line + 1)}, "
            elif batch_reads:
                cursor = f"limit {row['end'] - line + 1}, "
            lines.append(f"- {row['path']}:{row['start']}-{row['end']} "
                         f"({cursor}offset {line}, column_offset {column}, expected_revision {row['revision']})")
    return "\n".join([heading, *lines, "Use GOAL_COMPLETE after the required evidence has been read."])


def check_required_reads(rows, proofs):
    """Cover the interval by the union of delivered pages from the same revision."""
    results = []
    for requirement in rows:
        tip = (requirement["start"], 0)
        end = (requirement["end"] + 1, 0)
        matching = sorted(
            (row for row in proofs if (row["source"], row["revision"], row.get("committed_source"))
             == (requirement["path"], requirement["revision"], requirement.get("committed_source"))),
            key=lambda row: (row["first"], row["first_column"], row["sequence"]),
        )
        used = []
        for page in matching:
            first = (page["first"], page["first_column"])
            through = tuple(page["end_position"])
            if first > tip:
                break
            if through > tip:
                tip = through
                used.append(page["id"])
            if tip >= end:
                break
        result = {"receipts": used}
        if tip < end:
            result["missing"] = list(tip)
        results.append(result)
    return {"binding": contract_digest(rows), "verified": all("missing" not in row for row in results), "ranges": results}


def valid_read_evidence(report, rows):
    return (isinstance(report, dict) and report.keys() == {"binding", "verified", "ranges"}
            and report["binding"] == contract_digest(rows) and isinstance(report["ranges"], list)
            and len(report["ranges"]) == len(rows) and type(report["verified"]) is bool
            and all(_valid_range_evidence(result, row) for result, row in zip(report["ranges"], rows, strict=True))
            and report["verified"] == all("missing" not in result for result in report["ranges"]))


def _valid_range_evidence(result, requirement):
    if (not isinstance(result, dict) or result.keys() not in ({"receipts"}, {"receipts", "missing"})
            or not isinstance(result["receipts"], list) or any(
                not isinstance(proof, str) or not re.fullmatch(r"[0-9a-f]{64}", proof) for proof in result["receipts"]
            )):
        return False
    if "missing" not in result:
        return bool(result["receipts"])
    missing = result["missing"]
    return (isinstance(missing, list) and len(missing) == 2 and all(type(value) is int for value in missing)
            and requirement["start"] <= missing[0] <= requirement["end"] and missing[1] >= 0)


def verify_member_read_result(db, receipt, body):
    """Bind required reads and output cutoffs to the member's closed native turn."""
    from wairu.sessions.signals import strip_worker_control_tokens
    from wairu.sessions.swarm_continuations import continuation_records
    from wairu.sessions.swarm_findings import finding_summary, findings_pass, valid_finding_report
    from wairu.sessions.swarm_streams import RecordedWorker
    from wairu.sessions.tool_outcomes import OUTPUT_LIMIT_NOTICE

    result, ordinal = body["result"], body["ordinal"]
    cutoff = result.get("output_truncated") is True
    if cutoff and (result.get("ok") is not False or result.get("error") != OUTPUT_LIMIT_NOTICE):
        raise ValueError("Invalid recorded worker output cutoff")
    finding_report = result.get("finding_evidence")
    if not (result.get("ok") or cutoff or finding_report is not None):
        return
    opening = db.execute(
        """SELECT body AS manifest, json_extract(body,?) AS ranges, json_extract(body,?) AS finding_policy,
                  json_extract(body,?) AS engine
           FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'""",
        (f"$.member_required_reads[{ordinal - 1}]", f"$.member_required_findings[{ordinal - 1}]",
         f"$.member_engines[{ordinal - 1}]", receipt.id),
    ).fetchone()
    ranges = json.loads(opening["ranges"]) if opening and opening["ranges"] else []
    finding_policy = json.loads(opening["finding_policy"]) if opening and opening["finding_policy"] else None
    if not ranges and not cutoff and finding_report is None:
        return
    evidence = result.get("read_evidence")
    if ranges and (not valid_read_evidence(evidence, ranges) or result["ok"] and not evidence["verified"]):
        raise ValueError("The worker result lacks its required read evidence")
    started = db.execute(
        "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
        (receipt.id, f"{receipt.generation}:start-{ordinal}"),
    ).fetchone()
    if opening is None or started is None or type(result.get("iterations")) is not int or result["iterations"] <= 0:
        raise ValueError("Required read evidence needs a recorded worker start and turn")
    origin = json.loads(started["body"])["stream_origin"]
    manifest = json.loads(opening["manifest"])
    sources = continuation_records(manifest)
    forked = ordinal <= len(sources) if sources else bool(manifest.get("fork"))
    worker = RecordedWorker(receipt.journal, receipt.workspace, receipt.parent, receipt.id, ordinal,
                            receipt.generation, origin, None, None, forked=forked)
    turn = worker.turn_id(result["iterations"] - 1)
    closed = db.execute(
        """SELECT e.body FROM events e JOIN streams s ON s.id=e.stream
           WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn' AND s.id=? AND e.kind='turn.closed'""",
        (receipt.workspace, receipt.parent, turn),
    ).fetchone()
    closing = json.loads(closed["body"]) if closed else None
    session_id = worker.session
    if opening["engine"] and (transcript := result.get("transcript")):
        from wairu.sessions.swarm_darwin_archive import darwin_transcript_id

        destinations = {darwin_transcript_id(worker.session)}
        if result["iterations"] > 1:
            destinations.add(darwin_transcript_id(worker.session, turn))
        session_id = transcript.get("session_id")
        if session_id not in destinations:
            raise ValueError("The Darwin transcript differs from its recorded worker")
    if result.get("session_id") != session_id or not closing or closing.get("read_evidence") != evidence:
        raise ValueError("The worker result differs from its sealed read evidence")
    if finding_report is not None or (finding_policy is not None and result.get("ok")):
        if (finding_policy is None or finding_report != closing.get("finding_evidence")
                or not valid_finding_report(finding_report, finding_policy, closing["response"])
                or result.get("summary") != finding_summary(finding_report)
                or result.get("ok") != findings_pass(finding_report)):
            raise ValueError("The worker result differs from its sealed required findings")
    if cutoff and (closing.get("output_truncated") is not True
                   or result.get("summary") != strip_worker_control_tokens(closing.get("response"))):
        raise ValueError("The worker result differs from its saved output cutoff")


def read_evidence_summary(evidence):
    ranges = evidence["ranges"]
    return {"verified": evidence["verified"], "covered": sum("missing" not in row for row in ranges), "total": len(ranges)}
