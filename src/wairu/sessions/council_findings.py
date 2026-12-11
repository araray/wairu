"""Scoped Council grants for exact quotations and their sealed Swarm checks."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID

from wairu.sessions.journal import contract_bytes
from wairu.sessions.swarm_evidence import valid_read_evidence
from wairu.sessions.swarm_findings import _complete_row, valid_expected_value
from wairu.sessions.swarm_reads import inspect_read_evidence

_ID = r"[a-zA-Z][a-zA-Z0-9_.-]{0,63}"
_ADDRESS = re.compile(r"([\w.-]+)=([^:]+):([1-9][0-9]{0,2})@([1-9][0-9]{0,11})(?:#([1-9][0-9]{0,18}))?/(" + _ID + r")")
_FINDING = re.compile(r"([a-f0-9]{32})/([1-9][0-9]{0,2})(?:@([1-9][0-9]{0,11}))?")


@dataclass(frozen=True, slots=True)
class CheckedFindingGrant:
    seat: str
    batch: str
    member: int
    result_sequence: int
    identifier: str
    source: str
    coordinates: tuple[int, int, int, int]
    receipts: tuple[str, ...]
    quote_sha256: str
    value: str | None
    checked_value: str | int | bool | None = None

    def binding(self):
        first, _, start, end = self.coordinates
        return {"id": self.identifier, "result_sequence": self.result_sequence, "line": first,
                "start_column": start, "end_column": end, "quote_sha256": self.quote_sha256,
                **({"value": self.value} if self.value is not None else {}),
                **({"checked_value": self.checked_value} if self.checked_value is not None else {})}


def _read_fragment(receipt, lines, line):
    if not receipt["first"] <= line <= receipt["last"] or lines is None:
        raise ValueError("The checked quotation needs its archived numbered source")
    row = lines[line - receipt["first"]]
    prefix, _, text = row.partition("|")
    if prefix != str(line):
        raise ValueError("The archived finding has inconsistent source lines")
    start = receipt["first_column"] if line == receipt["first"] else 0
    final = line != receipt["last"] or receipt["end_position"][0] != line
    return start, text, final, receipt["id"]


def _checked_line(journal, workspace, batch, member, generation, attempt, check, source):
    result = attempt["result"]
    citation = check["citation"]
    line = citation["line"]
    if not source["start"] <= line <= source["end"]:
        raise ValueError("The checked quotation is outside its admitted range")
    pieces = []
    for identifier in check["read_receipts"]:
        read = inspect_read_evidence(journal, workspace, batch, identifier, member=member)
        row = read["receipt"]
        if (read["status"] != "verified" or row["session"] != result["session_id"]
                or (row["source"], row["revision"], row.get("committed_source"))
                != (source["path"], source["revision"], source.get("committed_source"))
                or row["confirmation"].get("confirmed_generation", row["generation"]) > generation):
            raise ValueError("The checked quotation differs from its confirmed worker reads")
        pieces.append(_read_fragment(row, read["lines"], line))
    if not (verified := _complete_row(pieces)):
        raise ValueError("The complete checked source line is unavailable")
    _, text = verified
    content, quote = text.encode(), citation["quote"].encode()
    offset = check["line_byte_offset"]
    if (type(offset) is not int or offset < 0 or content[offset:offset + len(quote)] != quote
            or sha256(quote).hexdigest() != check["quote_sha256"]):
        raise ValueError("The checked quotation differs from its archived text")
    start = len(content[:offset].decode())
    end = start + len(citation["quote"])
    receipts = tuple(identifier for column, fragment, _, identifier in pieces
                     if column < end and column + len(fragment) > start)
    return (line, line, start, end), receipts


def _checked_result(row, opening, attempt):
    result = attempt.get("result") or {}
    ranges, reading = opening.get("required_reads", []), result.get("read_evidence")
    if (attempt.get("result_sequence") != row.get("result_sequence")
            or not result.get("ok") or not valid_read_evidence(reading, ranges) or not reading["verified"]):
        raise ValueError("The checked citation differs from the sealed worker result.")
    checks = {
        record["id"]: record for record in (result.get("finding_evidence") or {}).get("findings", ())
        if "issue" not in record
    }
    return ranges, checks


def checked_quotation_rows(row, opening, attempt):
    """Read the saved quotes for the owner. Source admission verifies their current revision."""
    ranges, checks = _checked_result(row, opening, attempt)
    return {
        identifier: {"source": ranges[check["citation"]["range"] - 1]["path"],
                     **check["citation"], "value": check.get("value"),
                     **({"checked_value": check["checked_value"]} if "checked_value" in check else {})}
        for identifier, check in checks.items()
    }


def checked_finding_grants(findings, specs, seats, journal, workspace, load_attempt):
    """Resolve only the exact saved worker results the operator selected for the brief."""
    selected = {}
    for row in findings:
        if match := _FINDING.fullmatch(row["id"]):
            batch, member, _ = match.groups()
            selected[batch, int(member), row["generation"]] = row
    grants = {}
    for spec in specs:
        if not (match := _ADDRESS.fullmatch(spec)):
            raise ValueError("Use --cite-finding SEAT=BATCH:MEMBER@GENERATION[#RESULT]/CHECK_ID.")
        seat, batch, member, generation, sequence, identifier = match.groups()
        try:
            batch = UUID(batch).hex
        except ValueError:
            raise ValueError("Use a complete swarm batch ID in --cite-finding.") from None
        if seat not in seats:
            raise ValueError(f"Unknown citation recipient {seat}")
        member, generation = int(member), int(generation)
        row = selected.get((batch, member, generation))
        if row is None or (sequence and row.get("result_sequence") != int(sequence)):
            raise ValueError("A checked citation must name an exact worker result selected for this council.")
        opening, attempt = load_attempt(batch, member, generation)
        ranges, checks = _checked_result(row, opening, attempt)
        if (check := checks.get(identifier)) is None:
            raise ValueError(f"No verified check named {identifier} in the saved finding.")
        source = ranges[check["citation"]["range"] - 1]
        coords, receipts = _checked_line(journal, workspace, batch, member, generation, attempt, check, source)
        grant = CheckedFindingGrant(seat, batch, member, row["result_sequence"], identifier, source["path"],
                                    coords, receipts, check["quote_sha256"], check.get("value"), check.get("checked_value"))
        grants[grant] = None
    return list(grants)


def inspect_checked_fragment(origin, passage, report):
    """Resolve only the overlapping part of the original read for the evidence inspector."""
    binding = origin["checked_finding"]
    line, start, end = (binding[key] for key in ("line", "start_column", "end_column"))
    column, text, _, _ = _read_fragment(report["receipt"], report["lines"], line)
    first, last = max(start, column), min(end, column + len(text))
    overlap = text[first - column:last - column]
    if (first >= last or binding["quote_sha256"] != passage["content_sha256"]
            or end - start != len(passage["text"]) or overlap != passage["text"][first - start:last - start]):
        raise ValueError("The checked source passage differs from its native read")
    return {**report, "lines": [f"{line}|{overlap}"], "checked_finding": binding}


def _check_origins(origins, reads):
    for read in reads:
        if check := read.get("checked_finding"):
            key = (read["batch"], read["member"], "result", check["result_sequence"])
            for finding in origins.get(key, ()):
                yield finding, check


def checked_verification(check):
    if "checked_value" in check:
        return "expected_value"
    if "value" in check:
        return "literal"
    return "citation"


def _check_signature(check):
    value = check.get("checked_value", check.get("value"))
    return checked_verification(check), contract_bytes({"value": value} if value is not None else {})


def checked_link_key(link):
    value = {"value": link["value"]} if "value" in link else {}
    return (link["finding_id"], link["check_id"], link["entry_id"], link["source_line"], link["verification"],
            contract_bytes(value))


def checked_links(origins, packet, recipients, allowed, *, numbered=False):
    """Publish anonymous, seat-scoped links without the original worker's identity."""
    if not packet or not recipients:
        return []
    reads = packet.get("worker_reads", {})
    permitted = set(allowed)
    common = set.intersection(*(
        {(finding, check["id"], entry, check["line"], *_check_signature(check))
         for entry, records in reads.get(seat, {}).items() if entry in permitted
         for finding, check in _check_origins(origins, records)}
        for seat in recipients
    ))
    return [
        {"finding_id": finding, "check_id": identifier, "entry_id": entry, "source_line": line,
         **({"passage_line": 1} if numbered else {}),
         "verification": verification, **json.loads(value)}
        for finding, identifier, entry, line, verification, value in sorted(common)
    ]


def ballot_check_links(origins, source_reads):
    return {(finding, check["id"], entry, check["line"], *_check_signature(check))
            for entry, records in source_reads.items() for finding, check in _check_origins(origins, records)}


def has_checked_grants(packet):
    return any("checked_finding" in record for seats in (packet or {}).get("worker_reads", {}).values()
               for records in seats.values() for record in records)


def has_checked_values(packet):
    return any("checked_value" in (record.get("checked_finding") or {})
               for entries in (packet or {}).get("worker_reads", {}).values()
               for records in entries.values() for record in records)


def validate_checked_grants(packet, origins):
    """Validate the sealed shape on replay without reopening any original source."""
    seen = defaultdict(set)
    for seat, entries in packet.get("worker_reads", {}).items():
        for entry_id, records in entries.items():
            for origin in records:
                check = origin.get("checked_finding")
                if check is None:
                    continue
                entry = packet["entries"][entry_id]
                key = (origin["batch"], origin["member"], "result", check["result_sequence"])
                if (check.keys() - {"value", "checked_value"}
                    != {"id", "result_sequence", "line", "start_column", "end_column", "quote_sha256"}
                        or not isinstance(check["id"], str) or not re.fullmatch(_ID, check["id"])
                        or type(check["result_sequence"]) is not int or key not in origins
                        or entry_id not in packet["seats"][seat]
                        or type(check["line"]) is not int or check["line"] <= 0
                        or type(check["start_column"]) is not int or type(check["end_column"]) is not int
                        or check["start_column"] < 0 or check["end_column"] - check["start_column"] != len(entry["text"])
                        or check["quote_sha256"] != entry["content_sha256"]
                        or ("value" in check and (not isinstance(check["value"], str)
                                                 or not check["value"] or check["value"] not in entry["text"]))
                        or ("checked_value" in check and ("value" in check or not valid_expected_value(check["checked_value"])))):
                    raise ValueError("Invalid recorded checked finding source grant")
                seen[seat, key, check["id"]].add((entry_id, contract_bytes(check)))
    if any(len(bindings) != 1 for bindings in seen.values()):
        raise ValueError("A checked finding has different sealed grants for one recipient")
