"""Check an operator-required Swarm report against previously confirmed source."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest

from wairu.sessions.journal import contract_bytes, contract_digest
from wairu.sessions.signals import GOAL_COMPLETE, strip_think_blocks, worker_completion

MAX_FINDINGS = 16
MAX_QUOTE = 512
MAX_EXCERPT_BYTES = 16_384
MAX_REPORT_BYTES = 32_768
DEFAULT_CALCULATION_ASSIGNMENT_BYTES = 4_096
EXPLICIT_VALUE_FINDING_PROMPT_VERSION = 2
COMPACT_FINDING_PROMPT_VERSION = 3
FINDING_PROMPT_VERSION = COMPACT_FINDING_PROMPT_VERSION
CALCULATION_FINDING_PROMPT_VERSION = 4
CALCULATION_FEEDBACK_FINDING_PROMPT_VERSION = 5
CALCULATION_CONTEXT_FINDING_PROMPT_VERSION = 6
_CALCULATION_FEEDBACK_PROMPTS = (CALCULATION_FEEDBACK_FINDING_PROMPT_VERSION, CALCULATION_CONTEXT_FINDING_PROMPT_VERSION)
_CALCULATION_FINDING_PROMPTS = (CALCULATION_FINDING_PROMPT_VERSION, *_CALCULATION_FEEDBACK_PROMPTS)
_FOCUSED_FINDING_PROMPTS = (COMPACT_FINDING_PROMPT_VERSION, *_CALCULATION_FINDING_PROMPTS)
_FINDING_PROMPT_VERSIONS = (EXPLICIT_VALUE_FINDING_PROMPT_VERSION, *_FOCUSED_FINDING_PROMPTS)
_CHECK_ID = re.compile(r"[a-zA-Z][a-zA-Z0-9_.-]{0,63}")
# Treat earlier code examples as separate blocks when the reply ends with a report.
_FENCED_REPORT = re.compile(r"^```(?:json)?[ \t]*\n((?:(?!^```).)*?)\n```\Z", re.MULTILINE | re.DOTALL)
_JSON_REPORT_ENVELOPE = re.compile(r"^```json[ \t]*\n((?:(?!^```).)*?)\n```[ \t]*$", re.MULTILINE | re.DOTALL)
_REPORT_FENCE = re.compile(r"^```", re.MULTILINE)
_COMPLETION_NOTE = re.compile(rf"\n[ \t]*{GOAL_COMPLETE}[ \t]*:[ \t]*[^\r\n]+\Z", re.IGNORECASE)
_VALUE_TYPES = {bool: "boolean", int: "integer", str: "string"}
_FINDING_ISSUES = frozenset({
    "calculation_invalid", "calculation_value_mismatch", "citation_literal_ambiguous", "citation_literal_missing",
    "expected_value_mismatch", "expected_value_type",
    "invalid_finding_or_scope", "invalid_report",
    "literal_not_verified", "missing_finding", "quote_not_verified", "source_unavailable", "source_range_incomplete",
})


def _text(value, maximum):
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= maximum
            and all(char.isprintable() or char == "\t" for char in value))


def valid_expected_value(value):
    """Accept the scalar types supported by a typed finding contract."""
    if type(value) is int:
        return -(2**53 - 1) <= value <= 2**53 - 1
    return type(value) is bool or (type(value) is str and _text(value, MAX_QUOTE))


def _matches_expected(actual, expected):
    return type(actual) is type(expected) and actual == expected


def _valid_range_indices(indices, count):
    return (isinstance(indices, list) and bool(indices)
            and all(type(index) is int and 1 <= index <= count for index in indices)
            and len(set(indices)) == len(indices))


def finding_source_ranges(checks):
    return {index for check in checks for index in check.get("evidence_ranges", check["ranges"])}


def valid_calculation_assignment_bytes(value):
    return type(value) is int and 0 <= value <= MAX_EXCERPT_BYTES


def finding_prompt_version(policy, *, calculation_feedback=False, assignment_bytes=0):
    if any(check.get("allow_calculation") is True for check in policy["checks"]):
        if calculation_feedback:
            return CALCULATION_CONTEXT_FINDING_PROMPT_VERSION if assignment_bytes else CALCULATION_FEEDBACK_FINDING_PROMPT_VERSION
        return CALCULATION_FINDING_PROMPT_VERSION
    return FINDING_PROMPT_VERSION


def correction_has_complete_sources(policy, ranges, report, retained_ids=()):
    """Test the actual bounded excerpts supplied for every pending check."""
    if policy.get("prompt_version") not in _FOCUSED_FINDING_PROMPTS:
        return False
    pending = {row["id"] for row in report["findings"] if "issue" in row}.difference(retained_ids)
    checks = [check for check in policy["checks"] if check["id"] in pending]
    if not checks or any("expected_value" in check and "evidence_ranges" not in check for check in checks):
        return False
    excerpts = defaultdict(set)
    for excerpt in report["excerpts"]:
        if excerpt["read_receipts"]:
            excerpts[excerpt["range"]].add(excerpt["line"])
    for index in finding_source_ranges(checks):
        span = ranges[index - 1]
        covered = excerpts[index]
        if sum(span["start"] <= line <= span["end"] for line in covered) != span["end"] - span["start"] + 1:
            return False
    return True


def validate_member_findings(value, reads, *, admitted=False):
    """Bind named checks to one member's ordered, admitted read ranges."""
    if (not isinstance(reads, list) or not isinstance(value, list)
            or len(value) != len(reads) or not any(value)):
        raise ValueError("Required findings must correspond to member_required_reads")
    for policy, ranges in zip(value, reads, strict=True):
        if policy is None:
            continue
        optional = {"allow_surrounding_prose", "expand_literal_citations", "synthesis_excerpt_bytes", "require_opening_read"}
        if admitted:
            optional.update(("prompt_version", "correction_assignment_bytes"))
        if (not isinstance(policy, dict) or policy.keys() - optional != {"checks", "correction_excerpt_bytes"}
                or type(policy.get("allow_surrounding_prose", False)) is not bool
                or type(policy.get("expand_literal_citations", False)) is not bool
                or type(policy.get("require_opening_read", False)) is not bool
                or type(cap := policy["correction_excerpt_bytes"]) is not int or not 0 <= cap <= MAX_EXCERPT_BYTES
                or not isinstance(checks := policy["checks"], list) or not 1 <= len(checks) <= MAX_FINDINGS):
            raise ValueError("Each finding policy needs checks and a bounded correction_excerpt_bytes")
        if "prompt_version" in policy and (type(policy["prompt_version"]) is not int
                                          or policy["prompt_version"] not in _FINDING_PROMPT_VERSIONS):
            raise ValueError("Unsupported saved finding prompt version")
        contextual = policy.get("prompt_version") == CALCULATION_CONTEXT_FINDING_PROMPT_VERSION
        assignment_bytes = policy.get("correction_assignment_bytes", 0)
        if (not valid_calculation_assignment_bytes(assignment_bytes)
                or contextual != ("correction_assignment_bytes" in policy) or contextual and not assignment_bytes):
            raise ValueError("The saved calculation prompt requires its bounded assignment byte limit")
        if (type(budget := policy.get("synthesis_excerpt_bytes", 0)) is not int
                or not 0 <= budget <= MAX_EXCERPT_BYTES):
            raise ValueError("synthesis_excerpt_bytes must be a bounded nonnegative byte count")
        seen = set()
        for check in checks:
            if (not isinstance(check, dict)
                    or check.keys() - {"literal", "citation_literal", "expected_value", "evidence_ranges", "allow_calculation"}
                    != {"id", "question", "ranges"}
                    or not isinstance(key := check["id"], str) or not _CHECK_ID.fullmatch(key) or key in seen
                    or not _text(check["question"], MAX_QUOTE)
                    or not _valid_range_indices(check["ranges"], len(ranges))
                    or any(key in check and not _text(check[key], MAX_QUOTE)
                           for key in ("literal", "citation_literal"))):
                raise ValueError("Use a unique finding id, a question, and distinct one-based required read ranges")
            if len({"literal", "citation_literal", "expected_value"} & check.keys()) > 1:
                raise ValueError("Choose one of literal, citation_literal, or an expected JSON value (expected_value)")
            if "expected_value" in check and not valid_expected_value(check["expected_value"]):
                raise ValueError("An expected JSON value must be a boolean, safe integer, or short string")
            if "evidence_ranges" in check and (
                "expected_value" not in check
                or not _valid_range_indices(check["evidence_ranges"], len(ranges))
                or not set(check["ranges"]).issubset(check["evidence_ranges"])
            ):
                raise ValueError("evidence_ranges requires an expected_value and must include all of its citation ranges")
            if type(check.get("allow_calculation", False)) is not bool:
                raise ValueError("allow_calculation must be a boolean")
            if check.get("allow_calculation") and (
                type(check.get("expected_value")) not in (int, bool) or "evidence_ranges" not in check
            ):
                raise ValueError("allow_calculation requires a Boolean or integer expected_value and explicit evidence_ranges")
            seen.add(key)
        if admitted and (
            (finding_prompt_version(policy) == CALCULATION_FINDING_PROMPT_VERSION)
            != (policy.get("prompt_version") in _CALCULATION_FINDING_PROMPTS)
        ):
            raise ValueError("The saved calculation policy and finding prompt version must agree")
    return value


def member_finding_policy(manifest, member):
    policies = manifest.get("member_required_findings")
    return policies[member - 1] if policies is not None else None


def nested_finding_schema(max_members):
    from wairu.sessions.swarm_evidence import MAX_RANGES

    text = {"type": "string", "minLength": 1, "maxLength": MAX_QUOTE}
    return {
        "type": "array", "minItems": 1, "maxItems": max_members,
        "description": "One list of checks per item, in item order. Use [] for an item with no checks. "
                       "Requires member_required_reads. Use citation_literal to extract a known literal from a quote. "
                       "Without a literal, Wairu verifies the quote and labels the claim advisory.",
        "items": {
            "type": "array", "maxItems": MAX_FINDINGS,
            "items": {
                "type": "object", "additionalProperties": False, "required": ["id", "question", "ranges"],
                "properties": {
                    "id": {"type": "string", "pattern": "^" + _CHECK_ID.pattern + "$"},
                    "question": text,
                    "ranges": {"type": "array", "minItems": 1, "maxItems": MAX_RANGES, "uniqueItems": True,
                               "items": {"type": "integer", "minimum": 1, "maximum": MAX_RANGES},
                               "description": "One-based indices into this item's required source ranges."},
                    "literal": text,
                    "citation_literal": text,
                },
            },
        },
    }


def bind_nested_findings(value, reads, policy):
    """Compile only caller checks and fill execution options from the original grant."""
    if policy is None:
        raise ValueError("The recorded root did not enable nested finding checks")
    if (not isinstance(value, list) or any(not isinstance(checks, list) for checks in value)
            or any(isinstance(check, dict) and "expected_value" in check for checks in value for check in checks)):
        raise ValueError("Use one list of quote or literal checks per nested reviewer")
    return validate_member_findings(
        [{**policy, "checks": checks, "expand_literal_citations": True} if checks else None for checks in value],
        reads, admitted=True,
    )


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _finding_answer(row):
    projected = {key: row[key] for key in _FINDING_KEYS if key in row}
    if "literal_extraction" in row:
        projected.pop("value")
    if "checked_value" in row and "calculation" not in row:
        projected["value"] = row["checked_value"]
    return projected


def accepted_findings(report):
    """Project only verified entries into the model's answer schema."""
    return [_finding_answer(row) for row in report["findings"] if "issue" not in row]


def merge_accepted_findings(response, accepted, checks, *, policy=None, completion_required=False):
    """Use the draft's verified entries while the provider supplies the failed entries."""
    if not accepted or (findings := _report(response, policy, completion_required=completion_required)) is None:
        return response
    findings.update((row["id"], row) for row in accepted)
    ordered = [findings.pop(check["id"]) for check in checks if check["id"] in findings]
    report = _dump({"findings": [*ordered, *findings.values()]})
    return f"{report}\n{GOAL_COMPLETE}" if completion_required else report


def valid_accepted_findings(rows, policy, ranges):
    if not isinstance(rows, list) or not 0 < len(rows) <= len(policy["checks"]):
        return False
    checks = {check["id"]: check for check in policy["checks"]}
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(key := row.get("id"), str)
                or key in seen or key not in checks or _corrections(row, checks[key], ranges)):
            return False
        check = checks[key]
        if "literal" in check and row.get("value") != check["literal"]:
            return False
        if "expected_value" in check:
            outcome, issue = _evaluate_typed_value(row, check["expected_value"])
            if issue or not _matches_expected(outcome, check["expected_value"]):
                return False
        seen.add(key)
    return True


def finding_prompt(policy, ranges, review=None, *, completion_required=True, retained_ids=(), assignment=""):
    """Render a reproducible instruction from the original policy and sealed correction."""
    focused = review is not None and policy.get("prompt_version") in _FOCUSED_FINDING_PROMPTS
    retained = (set(retained_ids) | {row["id"] for row in review["findings"] if "issue" not in row}) if focused else set()
    checks = [check for check in policy["checks"] if check["id"] not in retained]
    active_ranges = finding_source_ranges(checks)
    scope = [{"range": index, "path": row["path"], "revision": row["revision"], "lines": [row["start"], row["end"]],
              **({"side": row["committed_source"]["side"]} if "committed_source" in row else {})}
             for index, row in enumerate(ranges, 1) if not focused or index in active_ranges]
    typed_checks = any("expected_value" in check for check in checks)
    allows_calculation = focused and any(check.get("allow_calculation") for check in checks)
    calculation_feedback = allows_calculation and policy.get("prompt_version") in _CALCULATION_FEEDBACK_PROMPTS
    requires_value = typed_checks or any("literal" in check for check in checks)
    explicit_value = requires_value and policy.get("prompt_version") in _FINDING_PROMPT_VERSIONS
    citation_literal = any("citation_literal" in check for check in checks)
    example = 'Use {"findings":[{"id":"...", "claim":"...", "citation":{"range":1, "line":42, "quote":"exact source text"}}]}.'
    placement = 'Use only "id", "claim", "citation" and, when the check requests an exact value, "value" in each finding.'
    if explicit_value:
        example = ('Example report shape for a check that requires a value: {"findings":[{"id":"check_id",'
                   '"claim":"short claim","value":"source_name","citation":{"range":1,"line":42,'
                   '"quote":"def source_name():"}}]}')
        placement = ('Put each requested "value" directly in its finding, alongside "id", "claim" and "citation". '
                     'Inside "citation", use "range", "line", "quote" and optional "byte_offset". '
                     'Use the requested JSON type for each value. For a check without a value, include its ID, claim and citation.')
    elif citation_literal and not requires_value:
        placement = 'Include only "id", "claim" and "citation" in each finding.'
    if allows_calculation:
        placement = (
            'Every finding needs "id", "claim" and "citation".'
            ' Follow the check-specific instructions for "value" or "calculation".'
            ' Inside "citation", use "range", "line", "quote" and optional "byte_offset".'
        )
    value_guidance = ('Copy source-literal values from their quotes. Derive typed values from the assignment and its source evidence.'
                      if typed_checks else 'Copy each requested "value" exactly from within its citation quote.')
    if citation_literal:
        quote_guidance = ('For a citation-only check, use a quote from one source line with the exact requested text once. '
                          'Wairu extracts the value from that quote. Omit "value" for these checks.')
        value_guidance = f"{value_guidance} {quote_guidance}" if requires_value else quote_guidance
    lines = [
        "Correct the failed findings for this assignment." if focused else "Required findings for this assignment.",
        "Finish with one JSON object (a final JSON code block also works)"
        + (f", then {GOAL_COMPLETE} on its own line." if completion_required else "."),
        example,
        placement,
        value_guidance,
        "The line number is absolute. Copy the quote from the numbered reader without its line-number prefix.",
        'For a repeated quote, add "byte_offset" to its citation with the zero-based UTF-8 byte offset on the line.',
        f"Every finding must include a citation and a short claim. Limit each claim and quote to {MAX_QUOTE} characters on one line.",
        ("Wairu checks the citation and any required value. The claim is advisory."
         if typed_checks else "Wairu verifies the source citation and any required literal. The claim is advisory."),
        ("Include each listed finding ID once. The required reads are confirmed. Use the verified excerpts and "
         "request another scoped read only when the available evidence leaves a check unresolved."
         if focused else "Include every finding ID once. Required reads still have to be confirmed."),
        "Required source ranges: " + _dump(scope),
        "Checks to answer:",
    ]
    if allows_calculation and assignment and (assignment_bytes := policy.get("correction_assignment_bytes")):
        from wairu.sessions.headless_compaction import worker_assignment_guidance

        guidance = worker_assignment_guidance(None, assignment)
        if len(guidance.encode("utf-8")) <= assignment_bytes:
            lines.insert(1, guidance)
        else:
            lines.insert(1, "The original worker assignment exceeds the configured correction byte limit.")
    for check in checks:
        ranges_text = ", ".join(map(str, check["ranges"]))
        statement = f'- {check["id"]}: {check["question"]} Allowed citation ranges are {ranges_text}.'
        if "literal" in check:
            statement += (' Put the exact source literal in the finding\'s "value" field, beside "citation".'
                          if explicit_value else ' Include "value".')
            if check["literal"] == check["literal"].strip():
                statement += ' Omit leading and trailing whitespace in "value".'
        elif "expected_value" in check:
            result_type = _VALUE_TYPES[type(check["expected_value"])]
            if focused and check.get("allow_calculation"):
                statement += (
                    f' Prefer "calculation" for this correction. It must evaluate to a JSON {result_type}.'
                    f' If you already computed the answer, use a JSON {result_type} in "value".'
                )
            else:
                statement += f' Include "value" as a JSON {result_type}.'
            if "evidence_ranges" in check:
                evidence = ", ".join(map(str, check["evidence_ranges"]))
                statement += f" Use every line in source ranges {evidence} to derive the value."
        elif "citation_literal" in check:
            statement += ' Citation-only check. Put the source text in "citation.quote" and omit "value".'
        lines.append(statement)
    if allows_calculation:
        value_fields = 'For an enabled check, return "calculation" or "value". If you supply both, they must agree exactly.'
        if calculation_feedback:
            value_fields = 'For an enabled check, provide exactly one of "calculation" and "value" in the correction.'
        lines.append(
            f'{value_fields} A calculation is one string with numbers'
            ' from the source, parentheses, comparisons, +, -, *, //, %, min and max.'
            f' It must yield the requested integer or boolean and fit within {MAX_QUOTE} characters.'
            ' For example, "(41 - 2) * 13" yields an integer and "41 % 13 != 0" yields a boolean.'
            ' Resolve branches before writing the expression.'
            ' Use the source range and line that actually contain the quote.'
        )
    if review is not None:
        # Successful findings are valid answer examples. Keep ledger fields and
        # failed model text outside the answer-shaped projection.
        saved = []
        for row in review["findings"]:
            if row["id"] in retained:
                continue
            if "issue" in row:
                saved.append({key: row[key] for key in ("id", "issue", "correction") if key in row})
            else:
                saved.append(_finding_answer(row))
        if not focused:
            lines.append("The preceding report did not satisfy the checks. Correct the failed findings and keep the accepted ones.")
        lines.append("Saved checks: " + _dump(saved))
        if typed_checks and any(row.get("issue") == "expected_value_mismatch" for row in saved):
            lines.append("Recompute each mismatched value from the assignment and its source evidence.")
        if any(row.get("issue") == "calculation_invalid" for row in saved):
            lines.append('The previous calculation could not run. Use the listed operators or provide the typed "value".')
        if any(row.get("issue") == "calculation_value_mismatch" for row in saved):
            lines.append('The calculation and supplied value disagreed. Return one corrected "calculation" with your citation.')
        if any(row.get("issue") == "source_range_incomplete" for row in saved):
            lines.append("The referenced inputs need confirmed reads covering their full declared ranges.")
        if any(isinstance(row, dict) and "correction" in row for row in review["findings"]):
            lines.append("Each correction names a rejected field and its problem. allowed_ranges lists the range"
                         " numbers that finding may cite; lines are the absolute first and last line of a range.")
        if citation_literal and any(row.get("issue") == "citation_literal_ambiguous" for row in saved):
            lines.append("Narrow an ambiguous quote to one occurrence of the requested text. Add byte_offset if needed.")
        if explicit_value and any(
            note.get("field") == "citation" and note.get("problem") == "unexpected_field"
            for row in saved for note in row.get("correction", ())
        ):
            lines.append('For each citation with an extra field, keep only "range", "line", "quote" and optional '
                         '"byte_offset" in "citation". ' +
                         ('Place "value" or "calculation" at the finding level as the check specifies.'
                          if allows_calculation else 'Place the requested "value" at the finding level.'))
        excerpts = review["excerpts"]
        if focused:
            excerpts = [{key: row[key] for key in ("range", "line", "text")}
                        for row in excerpts if row["range"] in active_ranges]
        lines.append("Verified source excerpts are quoted evidence: " + _dump(excerpts))
    return "\n".join(lines)


def literal_repair_guidance(policy, report):
    """Give the exact value only when the worker already cited that literal."""
    literals = {check["id"]: check["literal"] for check in policy["checks"] if "literal" in check}
    lines = {(row["range"], row["line"]): row for row in report["excerpts"]
             if isinstance(row, dict) and type(row.get("range")) is int and type(row.get("line")) is int}
    repairs = []
    for row in report["findings"]:
        literal = literals.get(row["id"])
        if literal is None or row.get("issue") != "literal_not_verified":
            continue
        citation = row.get("citation")
        if (not isinstance(citation, dict) or type(citation.get("range")) is not int
                or type(citation.get("line")) is not int or not isinstance(citation.get("quote"), str)):
            continue
        excerpt = lines.get((citation["range"], citation["line"]))
        offset, receipts = row.get("line_byte_offset"), row.get("read_receipts")
        if (not excerpt or not isinstance(text := excerpt.get("text"), str)
                or not isinstance(receipts, list) or not receipts or excerpt.get("read_receipts") != receipts
                or type(offset) is not int or offset < 0):
            continue
        quote = citation["quote"].encode()
        end = offset + len(quote)
        if (sha256(quote).hexdigest() == row.get("quote_sha256") and text.encode()[offset:end] == quote
                and _contains_literal(text, literal, offset, end)):
            repairs.append({"id": row["id"], "value": literal,
                            "range": citation["range"], "line": citation["line"]})
    if not repairs:
        return ""
    return (
        "\n\nThese exact values already occur in your verified citations. Copy each listed value "
        "as JSON data into the finding's \"value\" field and keep its verified citation. "
        "Keep the accepted findings.\nVerified literal corrections: " + _dump(repairs)
    )


def finding_repair_guidance(policy, report, response):
    """Describe a rejection using verified evidence and bounded diagnostics."""
    if not any(row.get("issue") == "invalid_report" for row in report["findings"]):
        return literal_repair_guidance(policy, report) + _calculation_conflict_guidance(policy, report, response)

    from wairu.sessions.response_schema import _json

    text = _report_payload(response, policy)
    detail = ""
    if text is not None:
        try:
            _json(text)
        except json.JSONDecodeError as error:
            detail = f" The JSON parser stopped at line {error.lineno}, column {error.colno} of the report."
        except (ValueError, RecursionError):
            detail = " The previous object was outside the supported JSON bounds."
    return (
        "\n\nThe previous reply did not form a valid findings report." + detail
        + " Send one plain JSON object with only the \"findings\" field. Close each citation, finding, "
        "the array and the outer object once. Include each requested ID, then put "
        + GOAL_COMPLETE + " on its own line. Omit prefaces, code fences and afterwords."
    )


def _calculation_conflict_guidance(policy, report, response):
    """Explain conflicts using only numbers derived from the worker's preceding reply."""
    if (policy.get("prompt_version") not in _CALCULATION_FEEDBACK_PROMPTS
            or report.get("response_sha256") != sha256(response.encode()).hexdigest()):
        return ""
    rejected = {row["id"] for row in report["findings"] if row.get("issue") == "calculation_value_mismatch"
                and row.get("read_receipts") and row.get("citation")}
    if not rejected:
        return ""
    rows = _report(response, policy, completion_required=False) or {}
    conflicts = []
    for check in policy["checks"]:
        ident = check["id"]
        previous = rows.get(ident, {})
        scalar = previous.get("value")
        if (ident not in rejected or not check.get("allow_calculation") or "calculation" not in previous
                or type(scalar) not in (bool, int) or not valid_expected_value(scalar)):
            continue
        calculated, issue = _evaluate_typed_value(previous, check["expected_value"])
        if issue == "calculation_value_mismatch" and valid_expected_value(calculated):
            conflicts.append({"id": ident, "calculation_evaluated_to": calculated, "submitted_value": scalar})
    if not conflicts:
        return ""
    return (
        "\n\nThe numbers below describe only your rejected reply. Recheck the expression against the verified sources. "
        'If you submit "calculation", leave out "value" and do not repeat the previous number in your claim. '
        "Previous calculation conflicts: " + _dump(conflicts)
    )


def _literal_spans(text, literal, *, overlapping=False):
    expression = r"(?<!\w)" + re.escape(literal) + r"(?!\w)"
    expression = f"(?=({expression}))" if overlapping else f"({expression})"
    for match in re.finditer(expression, text):
        yield len(text[:match.start(1)].encode()), len(text[:match.end(1)].encode())


def _contains_literal(text, literal, start, end):
    return any(start <= first and last <= end for first, last in _literal_spans(text, literal))


def finding_completion(response, policy):
    """Parse an end marker for a worker whose report will also be checked locally."""
    result = worker_completion(response)
    if result is not None or not (policy or {}).get("allow_surrounding_prose"):
        return result
    visible = strip_think_blocks(response)
    note = _COMPLETION_NOTE.search(visible)
    return visible[:note.start()].rstrip() if note else None


def _report_payload(response, policy, *, completion_required=True):
    text = finding_completion(response, policy)
    if text is None and not completion_required:
        text = strip_think_blocks(response).strip()
    if text is None or len(text.encode()) > MAX_REPORT_BYTES:
        return None
    if (policy or {}).get("allow_fenced_prose"):
        text = text.replace("\r\n", "\n")
        # Ignore commentary around one explicit report. Do not select from possible drafts.
        fences = _REPORT_FENCE.findall(text)
        if len(fences) > 2:
            return None
        if len(fences) == 2 and (envelope := _JSON_REPORT_ENVELOPE.search(text)):
            return envelope[1]
    allow_prose = (policy or {}).get("allow_surrounding_prose")
    if allow_prose:
        text = text.replace("\r\n", "\n")
    if fenced := _FENCED_REPORT.search(text):
        text = fenced[1]
    elif allow_prose and not text.startswith("{"):
        # A plain JSON object must occupy the final paragraph in full. The
        # verified projection never carries forward the preceding prose.
        text = text.rsplit("\n\n", 1)[-1].strip()
    return text


def _report(response, policy=None, *, completion_required=True):
    text = _report_payload(response, policy, completion_required=completion_required)
    if text is None:
        return None
    return _parse_report(text)


def _parse_report(text):
    from wairu.sessions.response_schema import _json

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


def markerless_finding_report(response, policy):
    """Recognize one bare findings document or one enclosing JSON fence."""
    text = (response or "").strip()
    if len(text.encode()) > MAX_REPORT_BYTES:
        return None
    if fence := _FENCED_REPORT.fullmatch(text):
        text = fence[1]
    findings = _parse_report(text)
    if not findings or findings.keys() - {check["id"] for check in policy["checks"]}:
        return None
    return _dump({"findings": list(findings.values())}) + f"\n{GOAL_COMPLETE}"


def read_stall_finding_report(response, policy):
    """Extract one final report from the tools-disabled read-loop synthesis."""
    if len(response.encode()) > MAX_REPORT_BYTES:
        return None
    visible = worker_completion(response)
    if visible is None:
        return markerless_finding_report(response, policy)
    if report := markerless_finding_report(visible, policy):
        return report
    fence = _FENCED_REPORT.search(visible)
    # Explanatory prose may precede the final fenced object. Another fenced
    # block or an opening brace in the prefix could be a competing report.
    if fence and len(_REPORT_FENCE.findall(visible)) == 2 and "{" not in visible[:fence.start()]:
        return markerless_finding_report(fence[1], policy)
    return None


def _read_parts(db, ranges, proofs):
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
    return fragments


def _read_rows(db, ranges, proofs):
    fragments = _read_parts(db, ranges, proofs)
    return {key: row for key, pieces in fragments.items() if (row := _complete_row(pieces)) is not None}


def guide_swarm_findings_synthesis(worker, options, feedback_ids):
    """Join this member's verified and imminent native source feedback."""
    from wairu.sessions.findings_source_guidance import with_joined_source_excerpts
    from wairu.sessions.swarm_reads import pending_required_read_proofs_in, required_read_proofs_in
    from wairu.sessions.worktree_read_context import pinned_native_tool_feedback

    feedback = set(feedback_ids)
    pinned = {message.id: (message.tool_call_id, sha256(message.content.encode()).hexdigest())
              for message in pinned_native_tool_feedback(options) if message.id in feedback}
    if not pinned:
        return options
    with worker.journal.transaction() as db:
        db.execute("BEGIN")
        confirmed = required_read_proofs_in(db, worker, feedback=pinned)
        pending = pending_required_read_proofs_in(db, worker, json.dumps(list(pinned)))
        current = [row for row in sorted([*confirmed, *pending], key=lambda row: row["sequence"])
                   if pinned.get(row["feedback"]) == (row["call"], row["feedback_sha256"])]
        if not any(row["first_column"] or row["end_position"][0] == row["last"] for row in current):
            return options
        prior = [row for row in required_read_proofs_in(db, worker) if row["feedback"] not in pinned]
        earlier_parts = _read_parts(db, worker.required_reads, prior)
        current_parts = _read_parts(db, worker.required_reads, current)
    policy = worker.finding_policy
    return with_joined_source_excerpts(
        options, earlier_parts, current_parts, policy["checks"], policy["synthesis_excerpt_bytes"],
    )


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


_FINDING_KEYS = ("citation", "claim", "id", "value", "calculation")
_CITATION_KEYS = ("byte_offset", "line", "quote", "range")
# Every string a correction may carry; corrections never repeat submitted text.
_CORRECTION_WORDS = frozenset({
    "field", "problem", "allowed", "allowed_ranges", "range", "lines", "max_chars",
    "finding", "claim", "citation", "citation.range", "citation.line", "citation.quote", "citation.byte_offset",
    "missing", "unexpected_field", "not_object", "not_integer", "not_nonnegative_integer", "invalid_text",
    "out_of_scope", "out_of_range", *_FINDING_KEYS, *_CITATION_KEYS,
})


def _corrections(finding, check, ranges):
    """Describe each rejected field with closed vocabulary and policy-derived bounds only."""
    notes = []

    def note(field, problem, **detail):
        notes.append({"field": field, "problem": problem, **detail})

    def text(field, value):
        if not _text(value, MAX_QUOTE):
            note(field, "invalid_text", max_chars=MAX_QUOTE)

    scope = [{"range": index, "lines": [ranges[index - 1]["start"], ranges[index - 1]["end"]]}
             for index in check["ranges"]]
    fields = list(_FINDING_KEYS[:-1])
    if "citation_literal" in check:
        fields.remove("value")
    if check.get("allow_calculation"):
        fields.append("calculation")
    if finding.keys() - set(fields):
        note("finding", "unexpected_field", allowed=fields)
    if "calculation" in finding and check.get("allow_calculation"):
        text("calculation", finding["calculation"])
    if "claim" not in finding:
        note("claim", "missing")
    else:
        text("claim", finding["claim"])
    if "citation" not in finding:
        note("citation", "missing", allowed_ranges=scope)
        return notes
    if not isinstance(cite := finding["citation"], dict):
        note("citation", "not_object", allowed=list(_CITATION_KEYS), allowed_ranges=scope)
        return notes
    if cite.keys() - set(_CITATION_KEYS):
        note("citation", "unexpected_field", allowed=list(_CITATION_KEYS))
    for key in ("range", "line", "quote"):
        if key not in cite:
            note("citation." + key, "missing", **({"allowed_ranges": scope} if key != "quote" else {}))
    index = cite.get("range")
    if "range" in cite:
        if type(index) is not int:
            note("citation.range", "not_integer", allowed_ranges=scope)
        elif index not in check["ranges"]:
            note("citation.range", "out_of_scope", allowed_ranges=scope)
    if "line" in cite:
        line = cite["line"]
        if type(line) is not int:
            note("citation.line", "not_integer", allowed_ranges=scope)
        elif type(index) is int and index in check["ranges"]:
            row = ranges[index - 1]
            if not row["start"] <= line <= row["end"]:
                note("citation.line", "out_of_range", range=index, lines=[row["start"], row["end"]])
    if "quote" in cite:
        text("citation.quote", cite["quote"])
    if "byte_offset" in cite and (type(cite["byte_offset"]) is not int or cite["byte_offset"] < 0):
        note("citation.byte_offset", "not_nonnegative_integer")
    return notes


def _closed(value):
    if isinstance(value, dict):
        return all(key in _CORRECTION_WORDS and _closed(item) for key, item in value.items())
    if isinstance(value, list):
        return all(_closed(item) for item in value)
    return type(value) is int or (isinstance(value, str) and value in _CORRECTION_WORDS)


def _valid_correction(row):
    """Admit only archived corrections that cannot carry free text into a later prompt."""
    notes = row["correction"]
    return (row.get("issue") == "invalid_finding_or_scope" and isinstance(notes, list) and bool(notes)
            and all(isinstance(item, dict) and isinstance(item.get("field"), str)
                    and isinstance(item.get("problem"), str) for item in notes)
            and _closed(notes))


def _expand_literal_quote(passage, quote, literal):
    """Extend the verified anchor only within one occurrence of the reported value."""
    matches = [start for start, end in _literal_spans(passage.text, literal, overlapping=True)
               if start <= quote.start and quote.end <= end]
    if len(matches) == 1:
        return passage.locate_quote(literal, offset=matches[0])
    return None


def _citation_literal_spans(source, quote, literal):
    # Include adjacent characters so cropping the quote preserves word boundaries.
    # A Unicode character occupies at most four UTF-8 bytes.
    before = source[max(0, quote.start - 4):quote.start].decode(errors="ignore")[-1:]
    after = source[quote.end:quote.end + 4].decode(errors="ignore")[:1]
    prefix = len(before.encode())
    end = prefix + quote.end - quote.start
    base = quote.start - prefix
    return [(base + first, base + last) for first, last in _literal_spans(before + quote.text + after, literal, overlapping=True)
            if prefix <= first and last <= end]


def _evaluate_typed_value(finding, expected):
    if "calculation" not in finding:
        value = finding.get("value")
    else:
        from llmcore.agents.tools import calculator
        from llmcore.exceptions import ToolExecutionError

        try:
            result = calculator(finding["calculation"])
        except ToolExecutionError:
            return None, "calculation_invalid"
        if result in ("True", "False"):
            value = result == "True"
        else:
            try:
                value = int(result)
            except ValueError:
                return None, "expected_value_type"
    if type(value) is not type(expected):
        return None, "expected_value_type"
    if "calculation" in finding and "value" in finding and not _matches_expected(finding["value"], value):
        return value, "calculation_value_mismatch"
    return value, None


def _binding(source_type, finding, check, ranges, available, *, expand_literal_citations=False,
             incomplete_sources=frozenset()):
    base = {"id": check["id"]}
    if finding is None:
        return {**base, "issue": "missing_finding"}
    if notes := _corrections(finding, check, ranges):
        return {**base, "issue": "invalid_finding_or_scope", "correction": notes}
    if incomplete_sources.intersection(check.get("evidence_ranges", ())):
        return {**base, "issue": "source_range_incomplete"}
    cite = finding["citation"]
    index, line = cite["range"], cite["line"]
    row = ranges[index - 1]
    source = available.get((index, line))
    if source is None:
        return {**base, "issue": "source_unavailable"}
    read_ids, text = source
    source_bytes = text.encode()
    passage = source_type(row["path"], row["revision"], 0, len(source_bytes), text)
    try:
        quote = passage.locate_quote(cite["quote"], offset=cite.get("byte_offset"))
    except ValueError:
        return {**base, "issue": "quote_not_verified"}
    accepted = {**base, "claim": finding["claim"], "citation": cite,
                "read_receipts": read_ids, "quote_sha256": quote.content_sha256, "line_byte_offset": quote.start}
    if "literal" in check:
        literal = check["literal"]
        if finding.get("value") != literal:
            return {**accepted, "issue": "literal_not_verified"}
        if not _contains_literal(text, literal, quote.start, quote.end):
            expanded = _expand_literal_quote(passage, quote, literal) if expand_literal_citations else None
            if expanded is None:
                return {**accepted, "issue": "literal_not_verified"}
            accepted.update(
                citation={**cite, "quote": literal, "byte_offset": expanded.start},
                citation_expansion={"quote": cite["quote"], "line_byte_offset": quote.start},
                quote_sha256=expanded.content_sha256,
                line_byte_offset=expanded.start,
            )
        accepted["value"] = literal
    elif "citation_literal" in check:
        spans = _citation_literal_spans(source_bytes, quote, check["citation_literal"])
        if len(spans) != 1:
            return {**accepted, "issue": "citation_literal_ambiguous" if spans else "citation_literal_missing"}
        start, end = spans[0]
        accepted.update(value=source_bytes[start:end].decode(),
                        literal_extraction={"line_byte_offset": start, "line_byte_end": end})
    elif "expected_value" in check:
        expected = check["expected_value"]
        value, issue = _evaluate_typed_value(finding, expected)
        if issue:
            return {**accepted, "issue": issue}
        if not _matches_expected(value, expected):
            return {**accepted, "issue": "expected_value_mismatch"}
        accepted["checked_value"] = value
        if "calculation" in finding:
            accepted["calculation"] = finding["calculation"]
    return accepted


def check_findings(db, policy, ranges, proofs, response, *, retained_ids=()):
    return check_findings_from_rows(policy, ranges, _read_rows(db, ranges, proofs), response, retained_ids=retained_ids)


def _targeted_excerpt_order(available, failed, parsed, failed_ranges):
    """Place failed citation locations first, then share the budget across their ranges."""
    anchors = {}
    for check in failed:
        cite = (parsed or {}).get(check["id"], {}).get("citation")
        if not isinstance(cite, dict):
            continue
        index, line = cite.get("range"), cite.get("line")
        if type(index) is int and type(line) is int and index in check["ranges"] and (index, line) in available:
            anchors[index, line] = None
    yield from anchors
    by_range = defaultdict(list)
    for index, line in sorted(available):
        if index in failed_ranges and (index, line) not in anchors:
            by_range[index].append((index, line))
    for index, choices in by_range.items():
        nearby = [line for scope, line in anchors if scope == index]
        if nearby:
            choices.sort(key=lambda position: (min(abs(position[1] - line) for line in nearby), position[1]))
    for batch in zip_longest(*by_range.values()):
        yield from (position for position in batch if position is not None)


def check_findings_from_rows(
    policy, ranges, available, response, *, completion_required=True, prioritize_cited=False, retained_ids=(),
):
    """Evaluate the same finding shape against already verified source rows."""
    from wairu.sessions.council_sources import passage_type

    report = _report(response, policy, completion_required=completion_required)
    checks = policy["checks"]
    if report is None or report.keys() - {check["id"] for check in checks}:
        verified = [{"id": check["id"], "issue": "invalid_report"} for check in checks]
    else:
        resolver = passage_type()
        expand = policy.get("expand_literal_citations", False)
        dependencies = {index for check in checks for index in check.get("evidence_ranges", ())}
        bounds = {index: (ranges[index - 1]["start"], ranges[index - 1]["end"]) for index in dependencies}
        counts = Counter(index for index, line in available
                         if index in bounds and bounds[index][0] <= line <= bounds[index][1]) if bounds else {}
        incomplete = {index for index, (start, end) in bounds.items() if counts.get(index, 0) < end - start + 1}
        verified = [_binding(resolver, report.get(check["id"]), check, ranges, available,
                             expand_literal_citations=expand, incomplete_sources=incomplete) for check in checks]
    focused = policy.get("prompt_version") in _FOCUSED_FINDING_PROMPTS
    retained = set(retained_ids) if focused else set()
    failed = [check for result, check in zip(verified, checks, strict=True)
              if "issue" in result and check["id"] not in retained]
    failed_ranges = finding_source_ranges(failed)
    remaining, excerpts = policy["correction_excerpt_bytes"], []
    if not remaining or not failed_ranges:
        locations = ()
    elif focused:
        locations = _targeted_excerpt_order(available, failed, report, failed_ranges)
    else:
        cited = {(row["citation"]["range"], row["citation"]["line"]) for row in verified
                 if prioritize_cited and "issue" in row and "citation" in row}
        locations = sorted(available, key=lambda location: (location not in cited, location))
    for index, line in locations:
        if index in failed_ranges:
            receipts, source = available[index, line]
            excerpt = {"range": index, "line": line, "text": source, "read_receipts": receipts}
            size = len(contract_bytes(excerpt))
            if size <= remaining:
                excerpts.append(excerpt)
                remaining -= size
    return {"contract": contract_digest(policy), "response_sha256": sha256(response.encode()).hexdigest(),
            "findings": verified, "excerpts": excerpts}


def finding_counts(report):
    findings = report["findings"]
    counts = {"required": len(findings), "cited": sum("citation" in row for row in findings),
              "verified": sum("issue" not in row for row in findings)}
    if expanded := sum("citation_expansion" in row for row in findings):
        counts["expanded_citations"] = expanded
    return counts


def finding_progress(report):
    """Project check outcomes without sending any questions, quotes, or answers."""
    issues = (row["issue"] for row in report["findings"] if "issue" in row)
    counts = Counter(code if isinstance(code, str) and code in _FINDING_ISSUES else "unknown" for code in issues)
    return {**finding_counts(report), "issue_counts": dict(sorted(counts.items()))}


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
        if "checked_value" in row:
            outcome = _dump(row["checked_value"])
        else:
            outcome = row["value"] if "value" in row else f"Advisory claim: {row['claim']}"
        lines.append(f"{row['id']}: {outcome} ({location})")
    return "\n".join(lines)


def _valid_checked_value(row, check):
    if "calculation" in row and (
        check.get("allow_calculation") is not True or "issue" in row or "value" in row
        or not _text(row["calculation"], MAX_QUOTE)
    ):
        return False
    if "expected_value" not in check:
        return "checked_value" not in row
    if "value" in row:
        return False
    if "issue" in row:
        return "checked_value" not in row
    if not _matches_expected(row.get("checked_value"), check["expected_value"]):
        return False
    if "calculation" in row:
        value, issue = _evaluate_typed_value(row, check["expected_value"])
        return issue is None and value == row["checked_value"]
    return True


def _valid_citation_expansion(row, check, enabled):
    if "citation_expansion" not in row:
        return True
    original, citation = row["citation_expansion"], row.get("citation")
    literal, start = check.get("literal"), row.get("line_byte_offset")
    if (not enabled or "issue" in row or literal is None or row.get("value") != literal
            or not isinstance(citation, dict) or citation.get("quote") != literal
            or type(start) is not int or start < 0
            or type(citation.get("byte_offset")) is not int or citation["byte_offset"] != start
            or not isinstance(original, dict) or original.keys() != {"quote", "line_byte_offset"}
            or not _text(original["quote"], MAX_QUOTE)
            or type(original["line_byte_offset"]) is not int):
        return False
    data, anchor = literal.encode(), original["quote"].encode()
    offset = original["line_byte_offset"] - start
    return (offset >= 0 and len(anchor) < len(data) and data[offset:offset + len(anchor)] == anchor
            and sha256(data).hexdigest() == row.get("quote_sha256"))


def _valid_literal_extraction(row, check):
    extraction = row.get("literal_extraction")
    literal = check.get("citation_literal")
    if literal is None or "issue" in row:
        return "literal_extraction" not in row and (literal is None or "value" not in row)
    if (row.get("value") != literal or not isinstance(extraction, dict)
            or extraction.keys() != {"line_byte_offset", "line_byte_end"}):
        return False
    start, end = extraction["line_byte_offset"], extraction["line_byte_end"]
    cite, quote_start = row.get("citation"), row.get("line_byte_offset")
    if (not isinstance(cite, dict) or not _text(quoted := cite.get("quote"), MAX_QUOTE)
            or any(type(position) is not int for position in (start, end, quote_start))
            or not 0 <= quote_start <= start < end):
        return False
    quote_bytes = quoted.encode()
    return (end <= quote_start + len(quote_bytes)
            and quote_bytes[start - quote_start:end - quote_start] == literal.encode()
            and sha256(quote_bytes).hexdigest() == row.get("quote_sha256"))


def valid_finding_report(report, policy, response=None):
    if (not isinstance(report, dict) or set(report) != {"contract", "response_sha256", "findings", "excerpts"}
            or report["contract"] != contract_digest(policy)
            or not isinstance(report["response_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", report["response_sha256"])
            or (response is not None and report["response_sha256"] != sha256(response.encode()).hexdigest())
            or not isinstance(report["findings"], list) or not isinstance(report["excerpts"], list)):
        return False
    valid = (
        [row.get("id") if isinstance(row, dict) else None for row in report["findings"]]
        == [check["id"] for check in policy["checks"]]
        and all("issue" in row or ("citation" in row and "read_receipts" in row) for row in report["findings"])
        and all("correction" not in row or _valid_correction(row) for row in report["findings"])
        and all(_valid_checked_value(row, check)
                and _valid_citation_expansion(row, check, policy.get("expand_literal_citations", False))
                and _valid_literal_extraction(row, check)
                for row, check in zip(report["findings"], policy["checks"], strict=True))
        and sum(len(contract_bytes(item)) for item in report["excerpts"]) <= policy["correction_excerpt_bytes"]
    )
    if not valid or response is None or policy.get("prompt_version") not in _CALCULATION_FINDING_PROMPTS:
        return valid
    submitted = _report(response, policy, completion_required=False) or {}
    for row in report["findings"]:
        if "issue" in row:
            continue
        original = submitted.get(row["id"], {})
        if row.get("calculation") != original.get("calculation"):
            return False
        if ("calculation" in row and "value" in original
                and not _matches_expected(original["value"], row["checked_value"])):
            return False
    return True
