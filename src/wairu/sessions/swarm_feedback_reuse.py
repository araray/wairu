"""Reuse exact, mandatory file feedback in a request-local Swarm handoff."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import replace
from itertools import groupby

from wairu.plugins.line_reader import complete_numbered_rows, numbered_page_handoff
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_digest
from wairu.sessions.worktree_read_context import exact_native_numbered_feedback, native_numbered_pages

COMPLETE_PAGE_REUSE = 1
PARTIAL_PAGE_REUSE = 2
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _object(text):
    try:
        value = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def handoff_projection_digest(handoff, text):
    return contract_digest({
        "source_ids": list(handoff.source_message_ids), "source_digest": handoff.source_digest, "text": text,
    })


def required_file_results(receipts, step, options):
    """Select original numbered pages still present in the mandatory native exchange."""
    required = set(options.get("required_tool_result_ids") or ())
    rows = []
    for message in options.get("extra_messages") or ():
        if message.role != "tool" or message.id not in required:
            continue
        key = receipts.call_key(step - 1, message.tool_call_id)
        result = receipts.results.get(key)
        if result and exact_native_numbered_feedback(result, message.content, step_scoped=receipts.step_scoped):
            rows.append((receipts.result_sequences[key], result))
    return rows


def _index(results):
    pages = defaultdict(dict)
    for sequence, body in results:
        for ordinal, page in native_numbered_pages(body):
            if (complete := complete_numbered_rows(page)) is None:
                continue
            first, rows = complete
            key = page["path"], page["revision"]
            for line, text in enumerate(rows, first):
                pages[key].setdefault(line, (text, sequence, ordinal, body["result"]["call_id"]))
    return pages


def _replacement(page, indexed, version):
    if not isinstance(page, dict) or page.get("truncated") or page.get("column_offset"):
        return None
    if (checked := numbered_page_handoff(page)) is None:
        return None
    known = indexed.get((page["path"], page["revision"]), {})
    uses, selected = {}, []
    for line, text in enumerate(page["lines"], page["offset"]):
        known_row = known.get(line)
        if known_row is None:
            if version == COMPLETE_PAGE_REUSE:
                return None
            selected.append((line, text, None))
            continue
        if known_row[0] != text:
            return None
        _, receipt, ordinal, call = known_row
        uses[receipt, ordinal] = {"call": call, **({"range": ordinal} if ordinal else {})}
        selected.append((line, text, (receipt, ordinal)))
    if not uses:
        return None
    count = sum(row[2] is not None for row in selected)
    entry = {"read_again": checked["read_again"], "covered_by_required_feedback": list(uses.values())}
    if count < len(selected):
        retained, covered = [], []
        for reference, group in groupby(selected, key=lambda row: row[2]):
            run = list(group)
            if reference is None:
                retained.append({"offset": run[0][0], "lines": [text for _, text, _ in run]})
            else:
                covered.append({**uses[reference], "lines": [run[0][0], run[-1][0]]})
        entry["covered_by_required_feedback"] = covered
        entry["retained_numbered_ranges"] = retained
    return entry, {receipt for receipt, _ in uses}, count


def project_feedback_pages(handoff, results, *, version=COMPLETE_PAGE_REUSE):
    """Omit repeated rows for one request, leaving the saved cut intact."""
    if handoff is None or not results:
        return handoff, None
    indexed = _index(results)
    if not indexed:
        return handoff, None
    lines = handoff.text.split("\n")
    quotes = [_object(line) if line.startswith("{") else {} for line in lines]
    aliases = {ref for quote in quotes if isinstance(ref := quote.get("numbered_read_from"), str)}
    admitted = set(handoff.source_message_ids)
    touched = set()
    count = row_count = 0
    calls = {}
    for position, quote in enumerate(quotes):
        source = quote.get("source")
        if not isinstance(source, str) or source not in admitted:
            continue
        if quote.get("role") == "assistant":
            proposed = quote.get("calls")
            calls = {item["id"]: item.get("name") for item in proposed
                     if isinstance(item, dict) and isinstance(item.get("id"), str)} if isinstance(proposed, list) else {}
            continue
        if quote.get("role", "tool") != "tool":
            calls = {}
            continue
        result_for = quote.get("result_for")
        call = calls.pop(result_for, None) if isinstance(result_for, str) else None
        if source in aliases or call not in ("read_file_lines", "read_file_ranges"):
            continue
        before = count
        if call == "read_file_lines":
            field = "numbered_read" if "numbered_read" in quote else "text"
            page = quote.get(field) if field == "numbered_read" else _object(quote.get(field))
            if replacement := _replacement(page, indexed, version):
                entry, used, reused = replacement
                shortened = {key: value for key, value in quote.items() if key != field} | entry
                if len(json_line(shortened).encode()) < len(lines[position].encode()):
                    quote = shortened
                    count += 1
                    row_count += reused
                    touched.update(used)
        elif isinstance(ranges := quote.get("numbered_ranges"), list):
            for index, item in enumerate(ranges):
                if not isinstance(item, dict) or not (
                    replacement := _replacement(item.get("numbered_read"), indexed, version)
                ):
                    continue
                entry, used, reused = replacement
                shortened = {key: value for key, value in item.items() if key != "numbered_read"} | entry
                if len(json_line(shortened).encode()) < len(json_line(item).encode()):
                    ranges[index] = shortened
                    count += 1
                    row_count += reused
                    touched.update(used)
        if count > before:
            lines[position] = json_line(quote)
    if not count:
        return handoff, None
    text = "\n".join(lines)
    return replace(handoff, text=text), {
        "version": version, "base_sha256": handoff_projection_digest(handoff, handoff.text),
        "projection_sha256": handoff_projection_digest(handoff, text),
        "pages": count, "lines": row_count, "saved_bytes": len(handoff.text.encode()) - len(text.encode()),
        "feedback": [sequence for sequence, _ in results if sequence in touched],
    }


def feedback_reuse_version(policy):
    return policy.get("source_feedback_reuse_version", COMPLETE_PAGE_REUSE) if policy.get(
        "reuse_required_source_feedback"
    ) else 0


def reuse_required_file_feedback(handoff, receipts, step, options):
    version = feedback_reuse_version(receipts.opened.get("compaction") or {})
    return project_feedback_pages(handoff, required_file_results(receipts, step, options), version=version)


def valid_feedback_reuse(value, results, *, expected_version=None):
    return (
        isinstance(value, dict)
        and value.keys() == {"version", "base_sha256", "projection_sha256", "pages", "lines", "saved_bytes", "feedback"}
        and type(value["version"]) is int and value["version"] in (COMPLETE_PAGE_REUSE, PARTIAL_PAGE_REUSE)
        and (expected_version is None or value["version"] == expected_version)
        and all(type(value[key]) is int and 0 < value[key] <= 65_536 for key in ("pages", "lines", "saved_bytes"))
        and value["pages"] <= value["lines"]
        and all(isinstance(value[key], str) and _SHA256.fullmatch(value[key]) for key in ("base_sha256", "projection_sha256"))
        and value["base_sha256"] != value["projection_sha256"]
        and isinstance(value["feedback"], list) and bool(value["feedback"])
        and all(type(sequence) is int and sequence in results for sequence in value["feedback"])
        and len(value["feedback"]) == len(set(value["feedback"]))
    )
