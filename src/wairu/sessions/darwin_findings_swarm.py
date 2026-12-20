"""Recover findings source lines from an admitted, sealed foreground Swarm."""

from collections import defaultdict

from wairu.sessions.findings_source_guidance import joined_finding_line
from wairu.sessions.swarm_evidence import valid_read_evidence
from wairu.sessions.swarm_parent import darwin_swarm_result
from wairu.sessions.swarm_reads import inspect_read_evidence


def _matching_ranges(ranges, required):
    return [
        (index, max(scope["start"], required["start"]), min(scope["end"], required["end"]))
        for index, scope in enumerate(ranges, 1)
        if (scope["path"], scope["revision"]) == (required["path"], required["revision"])
        and scope["start"] <= required["end"] and required["start"] <= scope["end"]
    ]


def _worker_rows(recording, result, member, required, ranges, *, join_fragments):
    evidence = member.get("read_evidence")
    if not member["ok"] or not required or not valid_read_evidence(evidence, required) or not evidence["verified"]:
        return
    ordinal = member["ordinal"]
    writer = recording.writer
    pages = {}
    fragments = defaultdict(list)
    for need, proved in zip(required, evidence["ranges"], strict=True):
        if not (scopes := _matching_ranges(ranges, need)):
            continue
        for identifier in proved["receipts"]:
            if identifier not in pages:
                pages[identifier] = inspect_read_evidence(
                    writer.journal, writer.workspace, result["batch_id"], identifier, member=ordinal,
                )
            archived = pages[identifier]
            read = archived["receipt"]
            if (archived["status"] != "verified" or archived.get("results_audience") == "owner"
                    or read["session"] != member["session_id"] or read["generation"] > result["generation"]
                    or read["confirmation"].get("confirmed_generation", read["generation"]) > result["generation"]
                    or (read["source"], read["revision"]) != (need["path"], need["revision"])
                    or any(key in read for key in ("source_checkout", "source_root", "committed_source", "workflow_git"))):
                continue
            for line, content in enumerate(archived["lines"], read["first"]):
                number, _, text = content.partition("|")
                if number != str(line):
                    raise ValueError("A Swarm findings source has inconsistent line numbers.")
                column = read["first_column"] if line == read["first"] else 0
                final = read["end_position"][0] > line
                if not join_fragments and (column or not final):
                    continue
                for index, first, last in scopes:
                    if first <= line <= last:
                        fragments[index, line].append((column, text, final, identifier))
    for (index, line), pieces in sorted(fragments.items()):
        if joined := joined_finding_line(pieces):
            receipts, text = joined
            whole = next((receipt for column, _, final, receipt in pieces if column == 0 and final), None)
            yield {"range": index, "line": line, "text": text, "batch_id": result["batch_id"],
                   "generation": result["generation"], "member": ordinal,
                   "read_receipts": [whole] if whole is not None else receipts}


def verified_swarm_finding_rows(recording, effect, ranges, *, join_fragments):
    """Use only checked finished workers and the intersection of both read grants."""
    _, result = darwin_swarm_result(recording, effect)
    if result is None or result.get("status") == "owner_review":
        return {}
    if effect["state"] != ("succeeded" if result["ok"] else "failed"):
        return {}
    writer = recording.writer
    [event] = writer.journal.events(writer.workspace, "swarm", result["batch_id"], limit=1)
    opened = event["body"]
    if (event["kind"] != "batch.opened" or opened.get("foreground_required_reads") is not True
            or opened.get("member_memory")):
        return {}
    required = opened["member_required_reads"]
    rows, conflicts = {}, set()
    for member in result["members"]:
        for row in _worker_rows(recording, result, member, required[member["ordinal"] - 1], ranges,
                                join_fragments=join_fragments):
            key = row["range"], row["line"]
            if prior := rows.get(key):
                if row["text"] != prior["text"]:
                    conflicts.add(key)
            else:
                rows[key] = row
    return {key: row for key, row in rows.items() if key not in conflicts}
