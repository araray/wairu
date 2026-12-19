"""Check a saved foreground answer against observed, numbered tool feedback."""

from collections import defaultdict
from pathlib import Path

from wairu.plugins.line_reader import complete_numbered_rows
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.swarm_evidence import validate_required_reads
from wairu.sessions.swarm_findings import (
    EXPLICIT_VALUE_FINDING_PROMPT_VERSION,
    MAX_EXCERPT_BYTES,
    accepted_findings,
    check_findings_from_rows,
    finding_progress,
    finding_prompt,
    findings_pass,
    literal_repair_guidance,
    merge_accepted_findings,
    valid_finding_report,
    validate_member_findings,
)
from wairu.sessions.tool_outcomes import output_limited_answer
from wairu.sessions.worktree_read_context import native_numbered_pages

EXIT_REQUIRED_FINDINGS_MISSING = 12
DEFAULT_FINDINGS_REPAIR_EXCERPT_BYTES = 4096


def valid_findings_repair_excerpt_bytes(value):
    return type(value) is int and 0 <= value <= MAX_EXCERPT_BYTES


def finding_contract(manifest):
    if not isinstance(manifest, dict) or manifest.keys() - {"expand_literal_citations"} != {"ranges", "checks"}:
        raise ValueError("A foreground findings manifest needs ranges and checks.")
    ranges = manifest["ranges"]
    policy = {"checks": manifest["checks"], "correction_excerpt_bytes": 0}
    if "expand_literal_citations" in manifest:
        policy["expand_literal_citations"] = manifest["expand_literal_citations"]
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


def required_findings_prompt(manifest):
    policy, ranges = finding_contract(manifest)
    return finding_prompt({**policy, "prompt_version": EXPLICIT_VALUE_FINDING_PROMPT_VERSION}, ranges,
                          completion_required=False)


def _available_rows(turn, source_ranges, ranges):
    results = {sequence: turn.results[key] for key, sequence in turn.result_sequences.items()}
    root = Path(turn.workspace)
    scopes = defaultdict(list)
    for index, scope in enumerate(ranges, 1):
        scopes[scope["path"], scope["revision"]].append((index, scope["start"], scope["end"]))
    lines, conflicts = {}, set()
    for receipt, spans in source_ranges.items():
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


def _verdict(turn, manifest, source_ranges, payload, through):
    policy, ranges = finding_contract(manifest)
    available = _available_rows(turn, source_ranges, ranges)
    answer = _answer(payload)
    locations = {(ranges[index - 1]["path"], ranges[index - 1]["revision"], line) for index, line in available}
    report = check_findings_from_rows(policy, ranges, available, answer, completion_required=False)
    return {**_report_header(turn, manifest, through, report), "observed_lines": len(locations)}


def _answer(payload):
    if payload.get("output_truncated") or payload.get("response_validation", {}).get("reason"):
        return ""
    return payload.get("response", "")


def _report_header(turn, manifest, through, report):
    return {
        "schema": "wairu.turn.findings.v1", "turn_id": turn.id, "through": through,
        "status": "verified" if findings_pass(report) else "incomplete",
        "manifest_sha256": contract_digest(manifest), "ranges": manifest["ranges"],
        **finding_progress(report), "report": report,
    }


def _recorded_source_ranges(db, turn):
    from wairu.sessions.recorded_provider import provider_outcomes_for_turn_in
    from wairu.sessions.trace_worker_handoff import saved_numbered_quote_sources
    from wairu.sessions.trace_worker_inputs import worker_source_ranges

    results = {sequence: ("tool.result", turn.results[key]) for key, sequence in turn.result_sequences.items()}
    observed = set()
    for attempt, outcome in provider_outcomes_for_turn_in(db, turn.id).items():
        if attempt > turn.tail:
            continue
        for route in outcome["routes"]:
            observed.update(sequence for sequence in route.get("numbered_feedback", ()) if sequence < attempt
                            and sequence in results and results[sequence][1]["step"] == outcome["step"] - 1)
    root = Path(turn.workspace)
    archived = {span["saved_text"]["receipt"]: span for _, span in saved_numbered_quote_sources(turn, root).values()}
    return worker_source_ranges({"source_read_sequences": sorted(observed)}, results, root, saved_sources=archived)


def required_turn_findings(db, turn, payload):
    """Verify native feedback from completed routes preceding this turn's close."""
    return _verdict(turn, turn.opened["required_findings"], _recorded_source_ranges(db, turn), payload, turn.tail)


def read_required_turn_findings(turn, payload):
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        return required_turn_findings(db, turn, payload)


def corrected_findings_answer(turn, step, response):
    correction = max((number for number in turn.findings_repairs if number <= step), default=None)
    accepted = turn.findings_repairs.get(correction, {}).get("accepted")
    if not accepted:
        return response
    return merge_accepted_findings(response, accepted, turn.opened["required_findings"]["checks"])


def findings_repair_candidate(db, turn):
    """Build the next answer-only request from the settled draft and source receipts."""
    if (len(turn.findings_repairs) >= turn.opened.get("findings_repair_limit", 0)
            or turn.inflight is not None or turn.closed or turn.cancelled or turn.paused or turn.tool_stall
            or turn.truncated_tool_stream):
        return None
    step = max(turn.steps, default=-1)
    prior = turn.steps.get(step)
    if (prior is None or step + 1 in turn.findings_repairs or not prior.get("history") or prior["calls"]
            or prior.get("tool_round_rejected") or prior.get("tool_rejection")
            or prior.get("unexpected_response_tool_call") or output_limited_answer(prior)):
        return None
    if turn.response_schema:
        check = turn.check_structured_answer(prior)
        if check.reason is not None:
            return None
        payload = turn.response_schema.result(check, turn.response_repair is not None)
    else:
        from wairu.repl.session import clean_assistant_text

        payload = {"response": corrected_findings_answer(turn, step, clean_assistant_text(prior["text"].strip()))}
    policy, ranges = finding_contract(turn.opened["required_findings"])
    available = _available_rows(turn, _recorded_source_ranges(db, turn), ranges)
    if not available:
        return None
    policy = {**policy, "prompt_version": EXPLICIT_VALUE_FINDING_PROMPT_VERSION,
              "correction_excerpt_bytes": turn.opened.get("findings_repair_excerpt_bytes", 0)}
    review = check_findings_from_rows(policy, ranges, available, _answer(payload),
                                     completion_required=False, prioritize_cited=True)
    if findings_pass(review):
        return None
    accepted = accepted_findings(review)
    prompt = finding_prompt(policy, ranges, review, completion_required=False)
    prompt += literal_repair_guidance(policy, review)
    if accepted:
        prompt += "\nThe host retains the already verified finding entries. Return corrections for the failed IDs."
    return {"step": step + 1, "draft_sequence": turn.step_sequences[step],
            "issues": finding_progress(review)["issue_counts"], "accepted": accepted, "prompt": prompt}


def read_findings_repair(turn):
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        return findings_repair_candidate(db, turn)


def valid_closed_findings(turn, payload, through):
    manifest = turn.opened.get("required_findings")
    if manifest is None:
        return "required_findings" not in payload
    verdict = payload.get("required_findings")
    if not isinstance(verdict, dict) or not valid_finding_report(
        verdict.get("report"), finding_contract(manifest)[0], _answer(payload),
    ):
        return False
    lines = verdict.get("observed_lines")
    return (type(lines) is int and lines >= 0
            and contract_digest(verdict) == contract_digest({
                **_report_header(turn, manifest, through, verdict["report"]), "observed_lines": lines,
            }))


def verify_local_turn_findings(turn_id, manifest):
    """Evaluate one closed Lite turn in the journal snapshot covered by its timeline."""
    from wairu.sessions.trace_timeline import inspect_local_timeline

    finding_contract(manifest)
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    timeline = inspect_local_timeline([], turn_id=turn_id)
    turn = CodingReceipts(journal, workspace, timeline["turn_id"])
    with journal.transaction() as db:
        db.execute("BEGIN")
        turn.load_in(db, through=timeline["journal_tail"])
    if not turn.closed or not turn.steps:
        raise ValueError("Choose a completed, recorded Lite turn to verify findings.")
    verdict = turn.closed.get("required_findings")
    if verdict and verdict["manifest_sha256"] == contract_digest(manifest):
        return verdict
    return _verdict(turn, manifest, _observed_ranges(timeline), turn.closed, timeline["journal_tail"])
