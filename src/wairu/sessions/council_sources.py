"""Seat-scoped source evidence from a single pinned Git commit."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from wairu.sessions.journal import contract_digest, default_journal


def _passage_type():
    try:
        from semantiscan.indexing.passages import SourcePassage
    except ImportError as exc:
        raise ValueError(
            "Council citations require Semantiscan with source passage support"
        ) from exc
    return SourcePassage


def _git(*args: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "--no-replace-objects", "--literal-pathspecs", *args],
            capture_output=True,
            timeout=10,
            check=True,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
        )
    except (subprocess.SubprocessError, FileNotFoundError) as exc:
        raise ValueError("Could not read the selected Git revision in this workspace") from exc
    return result.stdout


def _commit(ref: str) -> str:
    oid = _git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").strip()
    if not re.fullmatch(rb"(?:[0-9a-f]{40}|[0-9a-f]{64})", oid):
        raise ValueError("Expected one Git commit")
    return oid.decode("ascii")


class UnsupportedSource(ValueError):
    """The entry exists but cannot supply a bounded regular text blob."""


def _blob(commit: str, source: str) -> tuple[bytes | None, str | None]:
    listing = _git("ls-tree", "-z", commit, "--", source)
    if not listing:
        return None, None
    record, _, name = listing.removesuffix(b"\0").partition(b"\t")
    mode, kind, oid = record.split()
    if name != os.fsencode(source) or kind != b"blob" or mode not in (b"100644", b"100755"):
        raise UnsupportedSource(f"Expected a regular Git file for {source}")
    revision = oid.decode("ascii")
    if int(_git("cat-file", "-s", revision)) > 8 * 1024 * 1024:
        raise UnsupportedSource(f"Cited file exceeds 8 MiB: {source}")
    return _git("cat-file", "blob", revision), revision


def freeze_sources(specs: list[str], seats: list[str], ref: str) -> dict:
    passage_type = _passage_type()
    commit = _commit(ref)
    by_source = {}
    grants = {seat: [] for seat in seats}
    selections = []
    for spec in specs:
        match = re.fullmatch(r"([\w.-]+)=(.+):([0-9]+)-([0-9]+)", spec)
        if not match:
            raise ValueError("Use --cite SEAT=PATH:FIRST-LAST with inclusive line numbers")
        seat, source, first, last = match.groups()
        if seat not in grants:
            raise ValueError(f"Unknown citation recipient {seat}")
        path = PurePosixPath(source)
        if path.is_absolute() or ".." in path.parts or not path.parts or path.as_posix() != source:
            raise ValueError("Cited paths must be relative to this workspace")
        selection = (source, int(first), int(last))
        by_source.setdefault(source, {})[selection] = None
        selections.append((seat, selection))

    entries = {}
    packet_bytes = 0
    for source, ranges in by_source.items():
        content, revision = _blob(commit, source)
        if content is None:
            raise ValueError(f"Missing cited source {source}")
        for selection in ranges:
            _, first, last = selection
            span = passage_type.from_lines(source, revision, content, first, last)
            entry_id = span.entry_id
            ranges[selection] = entry_id
            fields = {**asdict(span), "entry_id": entry_id, "content_sha256": span.content_sha256}
            packet_bytes += len(json.dumps(fields, ensure_ascii=False).encode())
            if packet_bytes > 65_536:
                raise ValueError("Selected source passages exceed 64 KiB")
            entries[entry_id] = fields
    for seat, selection in selections:
        entry_id = by_source[selection[0]][selection]
        if entry_id in grants[seat]:
            raise ValueError("Duplicate passage for the same seat")
        grants[seat].append(entry_id)
    order = list(dict.fromkeys(by_source[s[0]][s] for _, s in selections))
    return _packet(commit, order, entries, grants)


def _packet(commit, order, entries, seats):
    body = {
        "schema": "wairu.council.git-passages.v1",
        "commit": commit,
        "order": order,
        "entries": entries,
        "seats": seats,
    }
    if len(json.dumps(body, ensure_ascii=False).encode()) > 65_536:
        raise ValueError("Selected source packet exceeds 64 KiB")
    return {**body, "sha256": contract_digest(body)}


def packet_at(events, through):
    for event in reversed(events):
        if (
            event["seq"] <= through
            and event["kind"] == "owner.decided"
            and "applied_sources" in event["body"]
        ):
            return event["body"]["applied_sources"]["packet"]
    return events[0]["body"].get("source_packet")


def scoped_material(material: dict, packet: dict, allowed: list[str]) -> dict:
    """Prior ballot text may repeat any of the passages its author received."""
    scoped = dict(material)
    if previous := material.get("previous_round"):
        permitted = set(allowed)
        scoped["previous_round"] = [
            row
            if permitted.issuperset(packet["seats"][row["seat"]])
            else {"seat": row["seat"], "status": "withheld", "ballot": None}
            for row in previous
        ]
    scoped["source_passages"] = [packet["entries"][key] for key in allowed]
    return scoped


def compare_sources(
    council_id: str,
    against: str,
    allow_source: list[str],
    number: int | None,
    replace: list[str] | None = None,
) -> dict:
    events = list(default_journal().replay(str(Path.cwd().resolve()), "council", council_id))
    report, _ = prepare_comparison(council_id, events, against, allow_source, number, replace or [])
    return report


def prepare_comparison(council_id, events, against, allow_source, number, replace):
    """Freeze a proposed successor from the same Git objects used for the public comparison."""
    seals = [
        e
        for e in events
        if e["kind"] == "round.sealed" and (number is None or e["body"]["round"] == number)
    ]
    if not seals:
        raise ValueError("No matching sealed council round")
    seal = seals[-1]
    number = seal["body"]["round"]
    packet = packet_at(events, seal["seq"])
    if not packet:
        raise ValueError("This council has no recorded source passages")
    results = {
        e["body"]["record"]["seat"]: e["body"]["record"]
        for e in events
        if e["kind"] in {"seat.returned", "seat.carried"}
        and e["body"]["round"] == number
        and e["seq"] < seal["seq"]
    }
    grants = set(allow_source)
    if grants.difference(row["source"] for row in packet["entries"].values()):
        raise ValueError("A comparison grant names a source outside the recorded packet")
    replacements = {}
    for selector in replace:
        match = re.fullmatch(r"([0-9a-f]{64})=([0-9]+)-([0-9]+)", selector)
        if not match:
            raise ValueError("Use --replace ENTRY_ID=FIRST-LAST")
        key, first, last = match.groups()
        if (
            key in replacements
            or key not in packet["entries"]
            or packet["entries"][key]["source"] not in grants
        ):
            raise ValueError("Replacement requires a unique entry and a current source grant")
        replacements[key] = (int(first), int(last))
    commit = _commit(against) if grants else None
    passage_type = _passage_type()
    comparisons = {}
    successor_entries, mapping = {}, {}
    by_source = {}
    for key, row in packet["entries"].items():
        by_source.setdefault(row["source"], []).append((key, row))
    for source, rows in by_source.items():
        content = revision = None
        unsupported = False
        if source in grants:
            try:
                content, revision = _blob(commit, source)
            except UnsupportedSource:
                unsupported = True
        for key, row in rows:
            span = passage_type(
                **{k: row[k] for k in ("source", "revision", "start", "end", "text")}
            )
            comparisons[key] = (
                {"entry_id": key, "status": "unverifiable"}
                if unsupported
                else span.compare(granted=source in grants, current=content, revision=revision)
            )
            item = comparisons[key]
            if source in grants:
                item["source"] = source
            successor = None
            if key in replacements:
                if content is None:
                    raise ValueError(
                        "Replacement needs a readable regular Git file at the compared revision"
                    )
                successor = passage_type.from_lines(source, revision, content, *replacements[key])
                item.update(status="replaced", start=successor.start, end=successor.end)
            elif item["status"] in {"unchanged", "reanchored"}:
                successor = passage_type(source, revision, item["start"], item["end"], span.text)
            if successor:
                next_id = successor.entry_id
                item.update(successor_id=next_id, content_sha256=successor.content_sha256)
                successor_entries[next_id] = {
                    **asdict(successor),
                    "entry_id": next_id,
                    "content_sha256": successor.content_sha256,
                }
                mapping[key] = next_id
    seats = []
    for member in events[0]["body"]["roster"]:
        seat = member["seat"]
        record = results[seat]
        basis = record.get("source_basis", record.get("source_delivery", {}).get("entries", []))
        affected = [key for key in basis if comparisons[key]["status"] != "unchanged"]
        seats.append(
            {
                "seat": seat,
                "ballot_status": record["status"],
                "basis": basis,
                "affected": affected,
                "needs_review": bool(affected) and record["status"] in {"voted", "abstained"},
            }
        )
    report = {
        "council_id": council_id,
        "round": number,
        "seal_seq": seal["seq"],
        "brief_revision": seal["body"].get("brief_revision"),
        "packet_sha256": packet["sha256"],
        "original_commit": packet["commit"],
        "compared_commit": commit,
        "entries": [comparisons[key] for key in packet["order"]],
        "seats": seats,
        "review_seats": [seat["seat"] for seat in seats if seat["needs_review"]],
    }
    report["comparison_sha256"] = contract_digest(report)
    order = list(dict.fromkeys(mapping[key] for key in packet["order"] if key in mapping))
    seat_entries = {
        seat: list(dict.fromkeys(mapping[key] for key in ids if key in mapping))
        for seat, ids in packet["seats"].items()
    }
    removed = {
        seat: [comparisons[key]["status"] for key in ids if key not in mapping]
        for seat, ids in packet["seats"].items()
    }
    return report, {
        "packet": _packet(commit, order, successor_entries, seat_entries),
        "mapping": mapping,
        "removed": removed,
        "review_seats": report["review_seats"],
    }
