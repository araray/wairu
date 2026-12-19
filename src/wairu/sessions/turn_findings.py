"""Check a saved foreground answer against observed, numbered tool feedback."""

from collections import defaultdict
from pathlib import Path

from wairu.plugins.line_reader import complete_numbered_rows
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.swarm_evidence import validate_required_reads
from wairu.sessions.swarm_findings import check_findings_from_rows, finding_progress, findings_pass, validate_member_findings
from wairu.sessions.worktree_read_context import native_numbered_pages


def finding_contract(manifest):
    if not isinstance(manifest, dict) or manifest.keys() != {"ranges", "checks"}:
        raise ValueError("A foreground findings manifest needs ranges and checks.")
    ranges = manifest["ranges"]
    policy = {"checks": manifest["checks"], "correction_excerpt_bytes": 0}
    validate_required_reads([ranges], 1, admitted=True)
    validate_member_findings([policy], [ranges])
    return policy, ranges


def _observed_ranges(timeline):
    ranges = defaultdict(list)
    for event in timeline["events"]:
        if event["kind"] == "turn.closed":
            break
        if event["kind"] != "attempt.started":
            continue
        for observation in event.get("observed_in", ()):
            for route in observation.get("routes", ()):
                if route["outcome"] != "returned":
                    continue
                for row in route.get("prepared_feedback", {}).get("selection", ()):
                    if row["status"] == "matched":
                        spans = ranges[row["result_sequence"]]
                        for span in row.get("source_ranges", ()):
                            if span not in spans:
                                spans.append(span)
    return ranges


def _complete_lines(root, result, span):
    body = result["result"]
    archived = "saved_text" in span and body["tool_name"] == "read_saved_text"
    pages = ((None, body["result"]),) if archived else native_numbered_pages(result)
    first, last = span["lines"]
    for _, page in pages:
        if not isinstance(page, dict) or page.get("revision") != span["revision"] or page.get("path") != str(root / span["path"]):
            continue
        complete = (page["first_line"], page["lines"]) if archived else complete_numbered_rows(page)
        if complete is None:
            continue
        start, rows = complete
        for line, row in enumerate(rows, start):
            if first <= line <= last:
                yield line, row.partition("|")[2]


def _available_rows(turn, timeline, ranges):
    results = {sequence: turn.results[key] for key, sequence in turn.result_sequences.items()}
    root = Path(turn.workspace)
    scopes = defaultdict(list)
    for index, scope in enumerate(ranges, 1):
        scopes[scope["path"], scope["revision"]].append((index, scope["start"], scope["end"]))
    lines, conflicts = {}, set()
    for receipt, spans in _observed_ranges(timeline).items():
        if not spans or (result := results.get(receipt)) is None:
            continue
        for span in spans:
            matching = scopes.get((span["path"], span["revision"]))
            if not matching:
                continue
            for line, text in _complete_lines(root, result, span):
                for index, first, last in matching:
                    if not first <= line <= last:
                        continue
                    key = index, line
                    evidence, previous = lines.setdefault(key, ([], text))
                    if previous != text:
                        conflicts.add(key)
                    elif receipt not in evidence:
                        evidence.append(receipt)
    return {location: row for location, row in lines.items() if location not in conflicts}


def verify_local_turn_findings(turn_id, manifest):
    """Evaluate one closed Lite turn in the journal snapshot covered by its timeline."""
    from wairu.sessions.trace_timeline import inspect_local_timeline

    policy, ranges = finding_contract(manifest)
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    timeline = inspect_local_timeline([], turn_id=turn_id)
    turn = CodingReceipts(journal, workspace, timeline["turn_id"])
    with journal.transaction() as db:
        db.execute("BEGIN")
        turn.load_in(db, through=timeline["journal_tail"])
    if not turn.closed or not turn.steps:
        raise ValueError("Choose a completed, recorded Lite turn to verify findings.")
    answer = "" if turn.closed.get("output_truncated") else turn.closed.get("response", "")
    available = _available_rows(turn, timeline, ranges)
    locations = {(ranges[index - 1]["path"], ranges[index - 1]["revision"], line) for index, line in available}
    report = check_findings_from_rows(policy, ranges, available, answer, completion_required=False)
    return {
        "schema": "wairu.turn.findings.v1", "turn_id": turn.id, "through": timeline["journal_tail"],
        "status": "verified" if findings_pass(report) else "incomplete",
        "manifest_sha256": contract_digest(manifest), "ranges": ranges, "observed_lines": len(locations),
        **finding_progress(report), "report": report,
    }
