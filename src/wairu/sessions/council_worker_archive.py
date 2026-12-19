"""Freeze confirmed numbered Swarm reads as historical Council passages."""

import re

from wairu.sessions.journal import contract_digest

WORKER_ARCHIVE_SCHEMA = "wairu.council.worker-archive.v2"
WORKER_ARCHIVE_SCHEMAS = ("wairu.council.worker-archive.v1", WORKER_ARCHIVE_SCHEMA)
_SELECTOR = re.compile(r"([\w.-]+)=([a-f0-9]{32})/([a-f0-9]{64}|#[1-9][0-9]{0,18})")


def worker_archive_reference(entry):
    receipt = entry["worker_archive"]["receipt"]
    return {
        "path": receipt["source"], "revision": receipt["revision"], "read_id": receipt["id"],
        "batch": receipt["batch"], "member": receipt["member"], "generation": receipt["generation"],
        "confirmed_generation": receipt["confirmation"].get("confirmed_generation", receipt["generation"]),
        **{key: receipt[key] for key in ("first_column", "end_column")},
        "byte_scope": "archived_passage",
    }


def archive_finding_format(contract, passages):
    citable = any(row["text"].strip() for row in passages)
    shape = {"entry_id": "<full entry_id from source_passages>", "line": 1}
    if not citable:
        citation = "Set source_citation to null when your seat has no citable source."
    else:
        citation = "Use the shown JSON object with a supporting integer line."
        if not contract.get("require_source_citations"):
            citation += " Use null when the available evidence cannot support a citation."
    return {
        "instruction": (
            "Return only this JSON structure. Replace the example label with each requested deliverable. "
            f"Keep each explanation to one short sentence within {contract['field_chars']} characters. "
            f"Leave brief_quote empty. {citation}"
        ),
        "example": {"findings": {"<deliverable>": {
            "finding": "<an observation>", "uncertainty": "<what remains unknown>",
            "objection": "<an alternative>", "verification": "<a concrete check>",
            "brief_quote": "", "source_citation": shape if citable else None,
        }}},
    }


def _archive_entry(text, proof):
    from wairu.sessions.council_sources import _file_entry, _relative_source, passage_type
    from wairu.sessions.swarm_reads import _PAIR_BOUNDARY

    receipt = proof["receipt"]
    body = {key: value for key, value in receipt.items() if key not in {"id", "confirmation", "sequence"}}
    if receipt["id"] != contract_digest(body) or receipt["confirmation"]["boundary"] != _PAIR_BOUNDARY:
        raise ValueError("The archived Council passage needs a confirmed read receipt.")
    _relative_source(receipt["source"])
    first, last = receipt["first"], receipt["last"]
    display = text.splitlines()
    rows = [f"{line}|{row}" for line, row in enumerate(display, first)]
    if (text != "\n".join(display) + "\n" or last != first + len(rows) - 1
            or contract_digest({"lines": rows}) != receipt["rows_sha256"]):
        raise ValueError("The archived Council passage differs from the worker's numbered rows.")
    span = passage_type()(receipt["source"], receipt["revision"], 0, len(text.encode("utf-8")), text)
    return {
        **_file_entry(span), "entry_id": contract_digest({"passage": span.entry_id, "read_id": receipt["id"]}),
        "origin": "worker_archive", "first_line": first, "last_line": last, "worker_archive": proof,
    }


def freeze_worker_archive(journal, workspace, conversation, specs, seats, *, check_batch):
    from wairu.sessions.council_sources import _packet
    from wairu.sessions.swarm_reads import inspect_read_evidence

    entries, grants = {}, {seat: [] for seat in seats}
    admitted_batches = set()
    scope = contract_digest({"conversation": conversation}) if conversation else None
    for spec in specs:
        if not (match := _SELECTOR.fullmatch(spec)):
            raise ValueError("Use --cite-read SEAT=BATCH/READ_ID or SEAT=BATCH/#SEQUENCE with --source-archive.")
        seat, batch, address = match.groups()
        if seat not in grants:
            raise ValueError(f"Unknown citation recipient {seat}")
        if batch not in admitted_batches:
            check_batch(batch)
            admitted_batches.add(batch)
        evidence = inspect_read_evidence(journal, workspace, batch, address)
        if evidence.get("results_audience") == "owner":
            raise ValueError("Owner-only worker reads are available for local inspection.")
        if evidence["status"] != "verified" or not evidence["lines"]:
            raise ValueError("Choose a confirmed read with verified archived rows.")
        # Reassemble the displayed rows using LF separators. Byte offsets are passage-local.
        text = "".join(row.partition("|")[2] + "\n" for row in evidence["lines"])
        proof = {"receipt": evidence["receipt"], "conversation_sha256": scope}
        entry = _archive_entry(text, proof)
        key = entry["entry_id"]
        if key in grants[seat]:
            raise ValueError("Grant an archived read only once per Council seat.")
        entries[key] = entry
        grants[seat].append(key)
    return _packet(None, list(entries), entries, grants, schema=WORKER_ARCHIVE_SCHEMA)


def verify_worker_archive(packet, conversation):
    if packet["commit"] is not None:
        raise ValueError("An archived read grant uses passage-local coordinates.")
    scope = contract_digest({"conversation": conversation}) if conversation else None
    for key, entry in packet["entries"].items():
        try:
            proof = entry["worker_archive"]
            if (proof.keys() != {"receipt", "conversation_sha256"}
                    or proof["conversation_sha256"] not in (None, scope)):
                raise ValueError("The archived read belongs to a different grant scope.")
            expected = _archive_entry(entry["text"], proof)
            if entry != expected or key != expected["entry_id"]:
                raise ValueError("The archived read passage differs from the saved receipt.")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid archived worker read grant for this conversation.") from exc
