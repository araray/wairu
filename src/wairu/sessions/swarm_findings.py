"""Check an operator-required Swarm report against previously confirmed source."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from hashlib import sha256

from wairu.sessions.journal import contract_bytes, contract_digest
from wairu.sessions.signals import GOAL_COMPLETE, worker_completion

MAX_FINDINGS = 16
MAX_QUOTE = 512
MAX_EXCERPT_BYTES = 16_384
MAX_REPORT_BYTES = 32_768
_CHECK_ID = re.compile(r"[a-zA-Z][a-zA-Z0-9_.-]{0,63}")
_FENCED_REPORT = re.compile(r"^```(?:json)?[ \t]*\n(.*?)\n```\Z", re.MULTILINE | re.DOTALL)


def _text(value, maximum):
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= maximum
            and all(char.isprintable() or char == "\t" for char in value))


def validate_member_findings(value, reads):
    """Bind named checks to one member's ordered, admitted read ranges."""
    if (not isinstance(reads, list) or not isinstance(value, list)
            or len(value) != len(reads) or not any(value)):
        raise ValueError("Required findings must correspond to member_required_reads")
    for policy, ranges in zip(value, reads, strict=True):
        if policy is None:
            continue
        if (not isinstance(policy, dict) or set(policy) != {"checks", "correction_excerpt_bytes"}
                or type(cap := policy["correction_excerpt_bytes"]) is not int or not 0 <= cap <= MAX_EXCERPT_BYTES
                or not isinstance(checks := policy["checks"], list) or not 1 <= len(checks) <= MAX_FINDINGS):
            raise ValueError("Each finding policy needs checks and a bounded correction_excerpt_bytes")
        seen = set()
        for check in checks:
            if (not isinstance(check, dict)
                    or check.keys() - {"literal"} != {"id", "question", "ranges"}
                    or not isinstance(key := check["id"], str) or not _CHECK_ID.fullmatch(key) or key in seen
                    or not _text(check["question"], MAX_QUOTE)
                    or not isinstance(indices := check["ranges"], list) or not indices
                    or any(type(index) is not int or not 1 <= index <= len(ranges) for index in indices)
                    or len(set(indices)) != len(indices)
                    or ("literal" in check and not _text(check["literal"], MAX_QUOTE))):
                raise ValueError("Use a unique finding id, a question, and distinct one-based required read ranges")
            seen.add(key)
    return value


def member_finding_policy(manifest, member):
    policies = manifest.get("member_required_findings")
    return policies[member - 1] if policies is not None else None


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def finding_prompt(policy, ranges, review=None):
    """Render a reproducible instruction from the original policy and sealed correction."""
    scope = [{"range": index, "path": row["path"], "revision": row["revision"], "lines": [row["start"], row["end"]],
              **({"side": row["committed_source"]["side"]} if "committed_source" in row else {})}
             for index, row in enumerate(ranges, 1)]
    checks = [{key: value for key, value in check.items() if key != "literal"} |
              {"requires_literal": "literal" in check} for check in policy["checks"]]
    lines = [
        "Required findings for this assignment.",
        "Finish with one JSON object (a final JSON code block also works), then " + GOAL_COMPLETE + " on its own line.",
        'Use {"findings":[{"id":"...", "claim":"...", "citation":{"range":1, "line":42, "quote":"exact source text"}}]}.',
        'For a required literal add "value":"the exact source value" to that finding and include it in the quote.',
        "The line number is absolute. Copy the quote from the numbered reader without its line-number prefix.",
        'For a repeated quote, add "byte_offset" to its citation with the zero-based UTF-8 byte offset on the line.',
        "Each claim is advisory. Wairu verifies the source citation and any required literal.",
        "Include every finding ID once. Required reads still have to be confirmed.",
        "Required source ranges: " + _dump(scope),
        "Findings: " + _dump(checks),
    ]
    if review is not None:
        lines.extend((
            "The preceding report did not satisfy the checks. Correct the failed findings and keep the accepted ones.",
            "Saved checks: " + _dump(review["findings"]),
            "Verified source excerpts are quoted evidence: " + _dump(review["excerpts"]),
        ))
    return "\n".join(lines)


def _report(response):
    from wairu.sessions.response_schema import _json

    text = worker_completion(response)
    if text is None or len(text.encode()) > MAX_REPORT_BYTES:
        return None
    if fenced := _FENCED_REPORT.search(text):
        text = fenced[1]
    try:
        value = _json(text)
    except (ValueError, RecursionError):
        return None
    if (not isinstance(value, dict) or set(value) != {"findings"}
            or not isinstance(rows := value["findings"], list) or len(rows) > MAX_FINDINGS):
        return None
    by_id = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(key := row.get("id"), str) or key in by_id:
            return None
        by_id[key] = row
    return by_id


def _read_rows(db, ranges, proofs):
    from wairu.sessions.swarm_reads import _verify_feedback

    fragments = defaultdict(list)
    for proof in proofs:
        matching = [index for index, row in enumerate(ranges, 1)
                    if (row["path"], row["revision"], row.get("committed_source"))
                    == (proof["source"], proof["revision"], proof.get("committed_source"))
                    and row["start"] <= proof["last"] and row["end"] >= proof["first"]]
        if not matching:
            continue
        content = db.execute("SELECT content FROM swarm_read_feedback WHERE id=?", (proof["id"],)).fetchone()
        if content is None:
            continue
        lines = _verify_feedback(proof, content["content"])
        for line, data in enumerate(lines, proof["first"]):
            number, _, text = data.partition("|")
            if number != str(line):
                raise ValueError("The archived finding source has inconsistent line numbers")
            column = proof["first_column"] if line == proof["first"] else 0
            final = line != proof["last"] or proof["end_position"][0] != line
            for index in matching:
                if ranges[index - 1]["start"] <= line <= ranges[index - 1]["end"]:
                    fragments[index, line].append((column, text, final, proof["id"]))
    return {key: row for key, pieces in fragments.items() if (row := _complete_row(pieces)) is not None}


def _complete_row(pieces):
    """Join contiguous fragments of one pinned display line without consulting the live file."""
    text, receipts = "", []
    for start, fragment, final, receipt in sorted(pieces, key=lambda part: part[0]):
        if start > len(text):
            break
        end = start + len(fragment)
        overlap = min(len(text) - start, len(fragment))
        if text[start:start + overlap] != fragment[:overlap]:
            raise ValueError("Confirmed finding source fragments disagree")
        if end > len(text):
            text += fragment[overlap:]
            receipts.append(receipt)
        if final and end == len(text) and text:
            if receipt not in receipts:
                receipts.append(receipt)
            return receipts, text
    return None


def _binding(source_type, finding, check, ranges, available):
    base = {"id": check["id"]}
    if finding is None:
        return {**base, "issue": "missing_finding"}
    if (finding.keys() - {"value"} != {"id", "claim", "citation"}
            or not _text(finding["claim"], MAX_QUOTE)
            or not isinstance(cite := finding["citation"], dict) or cite.keys() - {"byte_offset"} != {"range", "line", "quote"}
            or type(index := cite["range"]) is not int or index not in check["ranges"]
            or type(line := cite["line"]) is not int or not _text(cite["quote"], MAX_QUOTE)
            or ("byte_offset" in cite and (type(cite["byte_offset"]) is not int or cite["byte_offset"] < 0))):
        return {**base, "issue": "invalid_finding_or_scope"}
    row = ranges[index - 1]
    if not row["start"] <= line <= row["end"]:
        return {**base, "issue": "invalid_finding_or_scope"}
    source = available.get((index, line))
    if source is None:
        return {**base, "issue": "source_unavailable"}
    read_ids, text = source
    passage = source_type(row["path"], row["revision"], 0, len(text.encode()), text)
    try:
        quote = passage.locate_quote(cite["quote"], offset=cite.get("byte_offset"))
    except ValueError:
        return {**base, "issue": "quote_not_verified"}
    accepted = {**base, "claim": finding["claim"], "citation": cite,
                "read_receipts": read_ids, "quote_sha256": quote.content_sha256, "line_byte_offset": quote.start}
    if "literal" in check:
        literal = check["literal"]
        expression = r"(?<!\w)" + re.escape(literal) + r"(?!\w)"
        if finding.get("value") != literal or not any(
            quote.start <= len(text[:m.start()].encode()) and len(text[:m.end()].encode()) <= quote.end
            for m in re.finditer(expression, text)
        ):
            return {**accepted, "issue": "literal_not_verified"}
        accepted["value"] = literal
    return accepted


def check_findings(db, policy, ranges, proofs, response):
    from wairu.sessions.council_sources import passage_type

    report = _report(response)
    checks = policy["checks"]
    available = _read_rows(db, ranges, proofs)
    if report is None or report.keys() - {check["id"] for check in checks}:
        verified = [{"id": check["id"], "issue": "invalid_report"} for check in checks]
    else:
        resolver = passage_type()
        verified = [_binding(resolver, report.get(check["id"]), check, ranges, available) for check in checks]
    failed_ranges = {index for result, check in zip(verified, checks, strict=True) if "issue" in result
                     for index in check["ranges"]}
    remaining, excerpts = policy["correction_excerpt_bytes"], []
    for (index, line), (receipts, source) in sorted(available.items()):
        if index in failed_ranges:
            excerpt = {"range": index, "line": line, "text": source, "read_receipts": receipts}
            size = len(contract_bytes(excerpt))
            if size <= remaining:
                excerpts.append(excerpt)
                remaining -= size
    return {"contract": contract_digest(policy), "response_sha256": sha256(response.encode()).hexdigest(),
            "findings": verified, "excerpts": excerpts}


def finding_counts(report):
    findings = report["findings"]
    return {"required": len(findings), "cited": sum("citation" in row for row in findings),
            "verified": sum("issue" not in row for row in findings)}


def findings_pass(report):
    return all("issue" not in row for row in report["findings"])


def finding_summary(report):
    """Project the checked findings rather than adopting unvalidated surrounding prose."""
    lines = []
    for row in report["findings"]:
        if "issue" in row:
            lines.append(f"{row['id']}: {row['issue'].replace('_', ' ')}")
            continue
        cite = row["citation"]
        location = f"range {cite['range']}, line {cite['line']}"
        outcome = row["value"] if "value" in row else f"Advisory claim: {row['claim']}"
        lines.append(f"{row['id']}: {outcome} ({location})")
    return "\n".join(lines)


def valid_finding_report(report, policy, response=None):
    if (not isinstance(report, dict) or set(report) != {"contract", "response_sha256", "findings", "excerpts"}
            or report["contract"] != contract_digest(policy)
            or not isinstance(report["response_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", report["response_sha256"])
            or (response is not None and report["response_sha256"] != sha256(response.encode()).hexdigest())
            or not isinstance(report["findings"], list) or not isinstance(report["excerpts"], list)):
        return False
    return ([row.get("id") if isinstance(row, dict) else None for row in report["findings"]]
            == [check["id"] for check in policy["checks"]]
            and all("issue" in row or ("citation" in row and "read_receipts" in row) for row in report["findings"])
            and sum(len(contract_bytes(item)) for item in report["excerpts"]) <= policy["correction_excerpt_bytes"])
