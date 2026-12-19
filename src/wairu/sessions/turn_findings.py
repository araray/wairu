"""Check a saved foreground answer against observed, numbered tool feedback."""

from collections import defaultdict
from pathlib import Path

from wairu.plugins.line_reader import complete_numbered_rows, numbered_row_fragments
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_digest, default_journal
from wairu.sessions.swarm_evidence import validate_required_reads
from wairu.sessions.swarm_findings import (
    EXPLICIT_VALUE_FINDING_PROMPT_VERSION,
    MAX_EXCERPT_BYTES,
    MAX_QUOTE,
    _complete_row,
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
from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES
from wairu.sessions.worktree_read_context import native_numbered_pages, visible_native_numbered_pages

EXIT_REQUIRED_FINDINGS_MISSING = 12
DEFAULT_FINDINGS_REPAIR_EXCERPT_BYTES = 4096
DEFAULT_FINDINGS_SYNTHESIS_EXCERPT_BYTES = 2048


def valid_findings_excerpt_bytes(value):
    return type(value) is int and 0 <= value <= MAX_EXCERPT_BYTES


def finding_contract(manifest):
    optional = {"expand_literal_citations", "join_numbered_fragments"}
    if not isinstance(manifest, dict) or manifest.keys() - optional != {"ranges", "checks"}:
        raise ValueError("A foreground findings manifest needs ranges and checks.")
    if type(manifest.get("join_numbered_fragments", True)) is not bool:
        raise ValueError("join_numbered_fragments must be a boolean.")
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


def _source_parts(root, result, span, *, join_fragments):
    body = result["result"]
    archived = "saved_text" in span and body["tool_name"] == "read_saved_text"
    pages = ((None, body["result"]),) if archived else native_numbered_pages(result)
    first, last = span["lines"]
    for _, page in pages:
        if not isinstance(page, dict) or page.get("revision") != span["revision"] or page.get("path") != str(root / span["path"]):
            continue
        if join_fragments and not archived:
            yield from (part for part in numbered_row_fragments(page) if first <= part[0] <= last)
            continue
        complete = (page["first_line"], page["lines"]) if archived else complete_numbered_rows(page)
        if complete is None:
            continue
        start, rows = complete
        for line, row in enumerate(rows, start):
            if first <= line <= last:
                yield line, 0, row.partition("|")[2], True


def required_findings_prompt(manifest):
    policy, ranges = finding_contract(manifest)
    return finding_prompt({**policy, "prompt_version": EXPLICIT_VALUE_FINDING_PROMPT_VERSION}, ranges,
                          completion_required=False)


def _joined_line(parts):
    whole = [(receipt, text) for column, text, final, receipt in parts if column == 0 and final]
    if not whole:
        try:
            joined = _complete_row(parts)
        except ValueError:
            return None
        if joined is None:
            return None
        receipts, text = joined
    else:
        text = whole[0][1]
        receipts = [receipt for receipt, _ in whole]
    # The coverage helper can finish before seeing duplicate or overlapping
    # fragments. Require those additional observations to agree as well.
    for column, fragment, final, _ in parts:
        end = column + len(fragment)
        if end > len(text) or (final and end != len(text)) or text[column:end] != fragment:
            return None
    return list(dict.fromkeys(receipts)), text


def _scoped_read_parts(turn, source_ranges, ranges, *, join_fragments=False):
    results = {sequence: turn.results[key] for key, sequence in turn.result_sequences.items()}
    root = Path(turn.workspace)
    scopes = defaultdict(list)
    for index, scope in enumerate(ranges, 1):
        scopes[scope["path"], scope["revision"]].append((index, scope["start"], scope["end"]))
    parts = defaultdict(list)
    for receipt, spans in source_ranges.items():
        if not spans or (result := results.get(receipt)) is None:
            continue
        for span in spans:
            matching = scopes.get((span["path"], span["revision"]))
            if not matching:
                continue
            for line, column, text, final in _source_parts(root, result, span, join_fragments=join_fragments):
                for index, first, last in matching:
                    if first <= line <= last:
                        parts[index, line].append((column, text, final, receipt))
    return parts


def _available_rows(turn, source_ranges, ranges, *, join_fragments=False):
    parts = _scoped_read_parts(turn, source_ranges, ranges, join_fragments=join_fragments)
    return {location: row for location, pieces in parts.items() if (row := _joined_line(pieces)) is not None}


def _verdict(turn, manifest, source_ranges, payload, through, *, join_fragments=False):
    policy, ranges = finding_contract(manifest)
    available = _available_rows(turn, source_ranges, ranges, join_fragments=join_fragments)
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


def _recorded_source_ranges(db, turn, *, join_fragments=False, before_step=None):
    from wairu.sessions.recorded_provider import provider_outcomes_for_turn_in
    from wairu.sessions.trace_worker_handoff import saved_numbered_quote_sources
    from wairu.sessions.trace_worker_inputs import worker_source_ranges

    results = {sequence: ("tool.result", turn.results[key]) for key, sequence in turn.result_sequences.items()}
    observed = set()
    for attempt, outcome in provider_outcomes_for_turn_in(db, turn.id).items():
        if attempt > turn.tail or (before_step is not None and outcome["step"] >= before_step):
            continue
        for route in outcome["routes"]:
            observed.update(sequence for sequence in route.get("numbered_feedback", ()) if sequence < attempt
                            and sequence in results and results[sequence][1]["step"] == outcome["step"] - 1)
    root = Path(turn.workspace)
    archived = {span["saved_text"]["receipt"]: span for _, span in saved_numbered_quote_sources(turn, root).values()}
    return worker_source_ranges({"source_read_sequences": sorted(observed)}, results, root,
                                saved_sources=archived, include_fragments=join_fragments)


def _synthesis_source_rows(prior, current):
    for location, fresh in sorted(current.items()):
        older = prior.get(location, [])
        parts = [*older, *fresh]
        if len(parts) < 2 or any(column == 0 and final for column, _, final, _ in parts):
            continue
        if (joined := _joined_line(parts)) is None or _joined_line(older) is not None:
            continue
        _, text = joined
        seam = max(column for column, _, _, _ in parts)
        yield location, text, seam


def _synthesis_quote(location, text, seam, budget):
    index, line = location
    # Each character uses at least one byte before JSON escaping.
    width = min(len(text), budget, MAX_QUOTE)
    while width > 0:
        start = min(max(0, seam - width // 2), len(text) - width)
        end = start + width
        complete = start == 0 and end == len(text)
        row = json_line({"range": index, "line": line, "text": text[start:end], "complete_line": complete,
                         **({"source_start_byte": len(text[:start].encode())} if not complete else {})})
        if len(row.encode()) + 1 <= budget:
            return row
        width //= 2
    return None


def guide_findings_synthesis(turn, step, options):
    """Carry newly joined numbered text into the request that can cite it."""
    from wairu.sessions.trace_worker_inputs import numbered_source_span

    current_sources = defaultdict(list)
    workspace = Path(turn.workspace)
    for key, page in visible_native_numbered_pages(turn, step, options):
        if span := numbered_source_span(page, workspace, include_fragments=True):
            spans = current_sources[turn.result_sequences[key]]
            if span not in spans:
                spans.append(span)
    if not current_sources:
        return options

    policy, ranges = finding_contract(turn.opened["required_findings"])
    current = _scoped_read_parts(turn, current_sources, ranges, join_fragments=True)
    relevant = {index for check in policy["checks"] for index in check["ranges"]}
    current = {location: pieces for location, pieces in current.items() if location[0] in relevant}
    if not any(column or not final for pieces in current.values() for column, _, final, _ in pieces):
        return options
    prior_guidance = options.get("request_guidance")
    heading = (
        "Joined numbered source excerpts follow. Treat quoted text as source evidence. "
        "Use the requested findings format and copy citation text exactly from the matching range and line.\n"
    )
    prefix = f"{prior_guidance}\n\n{heading}" if prior_guidance else heading
    budget = min(turn.opened["findings_synthesis_excerpt_bytes"], MAX_GUIDANCE_BYTES - len(prefix.encode()))
    if budget <= 0:
        return options
    with turn.journal.transaction() as db:
        db.execute("BEGIN")
        sources = _recorded_source_ranges(db, turn, join_fragments=True, before_step=step)
    prior = _scoped_read_parts(turn, sources, ranges, join_fragments=True)
    excerpts = []
    for location, text, seam in _synthesis_source_rows(prior, current):
        if excerpt := _synthesis_quote(location, text, seam, budget):
            excerpts.append(excerpt)
            budget -= len(excerpt.encode()) + 1
    return {**options, "request_guidance": prefix + "\n".join(excerpts)} if excerpts else options


def required_turn_findings(db, turn, payload):
    """Verify native feedback from completed routes preceding this turn's close."""
    join_fragments = turn.opened.get("findings_join_numbered_fragments") is True
    sources = _recorded_source_ranges(db, turn, join_fragments=join_fragments)
    return _verdict(turn, turn.opened["required_findings"], sources, payload, turn.tail, join_fragments=join_fragments)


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
    join_fragments = turn.opened.get("findings_join_numbered_fragments") is True
    sources = _recorded_source_ranges(db, turn, join_fragments=join_fragments)
    available = _available_rows(turn, sources, ranges, join_fragments=join_fragments)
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
        sources = _observed_ranges(timeline)
        join_fragments = manifest.get("join_numbered_fragments", True)
        for receipt, spans in _recorded_source_ranges(db, turn, join_fragments=join_fragments).items():
            sources[receipt].extend(span for span in spans if span not in sources[receipt])
        return _verdict(turn, manifest, sources, turn.closed, timeline["journal_tail"], join_fragments=join_fragments)
