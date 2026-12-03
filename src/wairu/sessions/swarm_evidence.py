"""Operator-selected file coverage for native review workers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Event

from wairu.sessions.journal import contract_digest

MAX_RANGES = 16
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_RANGE_FIELDS = {"path", "start", "end"}


def _valid_range(row, *, admitted):
    if not isinstance(row, dict) or row.keys() != (_RANGE_FIELDS | {"revision"} if admitted else _RANGE_FIELDS):
        return False
    path = row["path"]
    return (
        isinstance(path, str) and 0 < len(path) <= 512 and path.isprintable()
        and not Path(path).is_absolute() and path != "." and Path(path).as_posix() == path
        and ".." not in Path(path).parts
        and all(type(row[field]) is int for field in ("start", "end"))
        and 1 <= row["start"] <= row["end"] < 2**31
        and (not admitted or isinstance(row["revision"], str) and _REVISION.fullmatch(row["revision"]))
    )


def validate_required_reads(value, count, *, admitted=False):
    if (not isinstance(value, list) or len(value) != count or not any(value)
            or any(not isinstance(rows, list) or len(rows) > MAX_RANGES
                   or any(not _valid_range(row, admitted=admitted) for row in rows)
                   or len({(row["path"], row["start"], row["end"]) for row in rows}) != len(rows)
                   for rows in value)):
        raise ValueError("Supply up to 16 distinct workspace file ranges per fresh item in member_required_reads")
    return value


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


def required_read_prompt(rows, *, review=None):
    heading = ("Required evidence. Use read_file_lines to inspect each complete range at its pinned revision."
               if review is None else
               "Required evidence is still missing. Continue the original assignment and read these ranges.")
    lines = []
    for index, row in enumerate(rows):
        missing = (row["start"], 0) if review is None else review["ranges"][index].get("missing")
        if missing is not None:
            line, column = missing
            lines.append(f"- {row['path']}:{row['start']}-{row['end']} "
                         f"(offset {line}, column_offset {column}, expected_revision {row['revision']})")
    return "\n".join([heading, *lines, "Use GOAL_COMPLETE after the required evidence has been read."])


def check_required_reads(rows, proofs):
    """Cover the interval by the union of delivered pages from the same revision."""
    results = []
    for requirement in rows:
        tip = (requirement["start"], 0)
        end = (requirement["end"] + 1, 0)
        matching = sorted(
            (row for row in proofs if (row["source"], row["revision"]) == (requirement["path"], requirement["revision"])),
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
    from wairu.sessions.swarm_streams import RecordedWorker
    from wairu.sessions.tool_outcomes import OUTPUT_LIMIT_NOTICE

    result, ordinal = body["result"], body["ordinal"]
    cutoff = result.get("output_truncated") is True
    if cutoff and (result.get("ok") is not False or result.get("error") != OUTPUT_LIMIT_NOTICE):
        raise ValueError("Invalid recorded worker output cutoff")
    if not (result.get("ok") or cutoff):
        return
    opening = db.execute(
        "SELECT json_extract(body,?) AS ranges FROM events WHERE stream=? AND seq=1 AND kind='batch.opened'",
        (f"$.member_required_reads[{ordinal - 1}]", receipt.id),
    ).fetchone()
    ranges = json.loads(opening["ranges"]) if opening and opening["ranges"] else []
    if not ranges and not cutoff:
        return
    evidence = result.get("read_evidence")
    if ranges and (not valid_read_evidence(evidence, ranges) or result["ok"] and not evidence["verified"]):
        raise ValueError("The worker result lacks its required read evidence")
    started = db.execute(
        "SELECT body FROM events WHERE stream=? AND command=? AND kind='member.started'",
        (receipt.id, f"{receipt.generation}:start-{ordinal}"),
    ).fetchone()
    if started is None or type(result.get("iterations")) is not int or result["iterations"] <= 0:
        raise ValueError("Required read evidence needs a recorded worker start and turn")
    origin = json.loads(started["body"])["stream_origin"]
    worker = RecordedWorker(receipt.journal, receipt.workspace, receipt.parent, receipt.id, ordinal,
                            receipt.generation, origin, None, None)
    turn = worker.turn_id(result["iterations"] - 1)
    closed = db.execute(
        """SELECT e.body FROM events e JOIN streams s ON s.id=e.stream
           WHERE s.workspace=? AND s.parent=? AND s.category='swarm-turn' AND s.id=? AND e.kind='turn.closed'""",
        (receipt.workspace, receipt.parent, turn),
    ).fetchone()
    closing = json.loads(closed["body"]) if closed else None
    if result.get("session_id") != worker.session or not closing or closing.get("read_evidence") != evidence:
        raise ValueError("The worker result differs from its sealed read evidence")
    if cutoff and (closing.get("output_truncated") is not True
                   or result.get("summary") != strip_worker_control_tokens(closing.get("response"))):
        raise ValueError("The worker result differs from its saved output cutoff")


def read_evidence_summary(evidence):
    ranges = evidence["ranges"]
    return {"verified": evidence["verified"], "covered": sum("missing" not in row for row in ranges), "total": len(ranges)}
