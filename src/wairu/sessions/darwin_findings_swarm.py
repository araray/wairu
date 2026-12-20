"""Recover findings source lines from an admitted, sealed foreground Swarm."""

import json
from collections import defaultdict
from types import SimpleNamespace

from wairu.sessions.findings_source_guidance import joined_finding_line
from wairu.sessions.swarm_evidence import valid_read_evidence
from wairu.sessions.swarm_findings import findings_pass, member_finding_policy, valid_finding_report
from wairu.sessions.swarm_nested import (
    TOOL,
    nested_binding,
    nested_parent_start,
    nested_review_feedback,
    validate_nested_limit,
)
from wairu.sessions.swarm_parent import (
    darwin_parent_start,
    darwin_swarm_result,
    recorded_swarm_result_in,
)
from wairu.sessions.swarm_reads import inspect_read_evidence
from wairu.sessions.swarm_streams import RecordedWorker


def _matching_ranges(ranges, required):
    return [
        (index, max(scope["start"], required["start"]), min(scope["end"], required["end"]))
        for index, scope in enumerate(ranges, 1)
        if (scope["path"], scope["revision"]) == (required["path"], required["revision"])
        and scope["start"] <= required["end"] and required["start"] <= scope["end"]
    ]


def _worker_rows(recording, result, member, required, ranges, *, join_fragments, citations=None):
    evidence = member.get("read_evidence")
    if not member["ok"] or not required or not valid_read_evidence(evidence, required) or not evidence["verified"]:
        return
    ordinal = member["ordinal"]
    writer = recording.writer
    pages = {}
    fragments = defaultdict(list)
    cited = defaultdict(list)
    for position, (need, proved) in enumerate(zip(required, evidence["ranges"], strict=True), 1):
        if not (scopes := _matching_ranges(ranges, need)):
            continue
        identifiers = proved["receipts"]
        if citations is not None:
            relevant = []
            for finding in citations:
                cite = finding["citation"]
                if cite["range"] == position:
                    for index, first, last in scopes:
                        if first <= cite["line"] <= last:
                            cited[index, cite["line"]].append(finding)
                            relevant.extend(finding["read_receipts"])
            identifiers = sorted(set(relevant))
        for identifier in identifiers:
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
                    if first <= line <= last and (citations is None or (index, line) in cited):
                        fragments[index, line].append((column, text, final, identifier))
    for (index, line), pieces in sorted(fragments.items()):
        if joined := joined_finding_line(pieces):
            receipts, text = joined
            if citations is not None:
                source = text.encode()
                if not any(_exact_nested_quote(row, source) for row in cited[index, line]):
                    continue
            whole = next((receipt for column, _, final, receipt in pieces if column == 0 and final), None)
            yield {"range": index, "line": line, "text": text, "batch_id": result["batch_id"],
                   "generation": result["generation"], "member": ordinal,
                   "read_receipts": [whole] if whole is not None else receipts}


def _exact_nested_quote(finding, source):
    quote = finding["citation"]["quote"].encode()
    offset = finding["line_byte_offset"]
    return source[offset:offset + len(quote)] == quote


def _nested_results(recording, root, result):
    """Follow only child seals returned to successful members of this sealed tree."""
    writer = recording.writer
    root_id = result["batch_id"]
    parent = recording.opening["swarm_session_id"]
    limit = validate_nested_limit(root["nested_reviewers"])
    with writer.journal.transaction() as db:
        db.execute("BEGIN")
        receipt = SimpleNamespace(journal=writer.journal, workspace=writer.workspace, parent=parent, id=root_id)
        darwin_parent_start(db, receipt, root["parent_effect"], opened=root)
        children = db.execute(
            """SELECT e.stream, e.body FROM events e JOIN streams s ON s.id=e.stream
               WHERE e.kind='batch.opened' AND s.category='swarm' AND s.workspace=? AND s.parent=?
                 AND json_extract(e.body,'$.parent_effect.root_batch')=?
                 AND e.rowid < (SELECT rowid FROM events WHERE stream=? AND kind='batch.closed'
                   AND json_type(body,'$.coding_result') IS NOT NULL ORDER BY seq LIMIT 1)
               ORDER BY e.rowid LIMIT ?""", (writer.workspace, parent, root_id, root_id, limit + 1),
        ).fetchall()
        rosters = {root_id: {member["ordinal"]: member for member in result["members"]}}
        qualified = []
        used = 0
        for candidate in children:
            opened = json.loads(candidate["body"])
            used += len(opened["items"])
            if used > limit:
                raise ValueError("The nested findings tree exceeds its admitted reviewer allowance.")
            effect = opened["parent_effect"]
            owner_batch = effect.get("parent_batch", root_id)
            worker = RecordedWorker(writer.journal, writer.workspace, parent, owner_batch, effect["member"],
                                    1, effect["origin"], None, None)
            owner = rosters.get(owner_batch, {}).get(worker.member, {})
            if (not owner.get("ok") or owner.get("session_id") != worker.session
                    or owner.get("iterations", 0) <= effect["iteration"] or opened.get("member_memory")):
                continue
            _, child = recorded_swarm_result_in(db, writer.workspace, parent, effect)
            if child is None:
                continue
            receipt.id = candidate["stream"]
            nested_parent_start(db, receipt, effect, opened)
            if opened.get("nested_binding") != nested_binding(opened):
                raise ValueError("The nested findings differ from their admitted tree.")
            tool = db.execute(
                "SELECT body FROM events WHERE stream=? AND kind='tool.result' AND command=?",
                (effect["turn"], f"tool.result/{effect['step']}/{effect['call_id']}"),
            ).fetchone()
            feedback = json.loads(tool["body"])["result"] if tool else {}
            if (feedback.get("tool_name") != TOOL or feedback.get("call_id") != effect["call_id"]
                    or feedback.get("result") != nested_review_feedback(child, opened.get("member_required_findings"))):
                continue
            rosters[child["batch_id"]] = {member["ordinal"]: member for member in child["members"]}
            if opened.get("member_required_findings"):
                qualified.append((opened, child))
    return qualified


def _nested_rows(recording, opened, result, ranges, *, join_fragments):
    for manifest, child in _nested_results(recording, opened, result):
        for member in child["members"]:
            ordinal = member["ordinal"]
            policy = member_finding_policy(manifest, ordinal)
            report = member.get("finding_evidence")
            if not (member["ok"] and policy and valid_finding_report(report, policy) and findings_pass(report)):
                continue
            for row in _worker_rows(recording, child, member, manifest["member_required_reads"][ordinal - 1], ranges,
                                    join_fragments=join_fragments, citations=report["findings"]):
                yield {**row, "source_batch_id": row["batch_id"], "batch_id": result["batch_id"]}


def verified_swarm_finding_rows(recording, effect, ranges, *, join_fragments, nested=False):
    """Use only checked finished workers and the intersection of both read grants."""
    _, result = darwin_swarm_result(recording, effect)
    if result is None or result.get("status") == "owner_review":
        return {}
    if effect["state"] != ("succeeded" if result["ok"] else "failed"):
        return {}
    writer = recording.writer
    [event] = writer.journal.events(writer.workspace, "swarm", result["batch_id"], limit=1)
    opened = event["body"]
    if event["kind"] != "batch.opened" or opened.get("member_memory"):
        return {}
    rows, conflicts = {}, set()

    def save(row):
        key = row["range"], row["line"]
        if rows.setdefault(key, row)["text"] != row["text"]:
            conflicts.add(key)

    if opened.get("foreground_required_reads") is True:
        required = opened["member_required_reads"]
        for member in result["members"]:
            for row in _worker_rows(recording, result, member, required[member["ordinal"] - 1], ranges,
                                    join_fragments=join_fragments):
                save(row)
    if nested and opened.get("nested_findings_policy") is not None:
        for row in _nested_rows(recording, opened, result, ranges, join_fragments=join_fragments):
            save(row)
    return {key: row for key, row in rows.items() if key not in conflicts}
