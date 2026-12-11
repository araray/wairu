"""Freeze anonymous swarm findings and keep their attribution local to the council."""

import re
from collections import defaultdict
from dataclasses import dataclass
from uuid import UUID

from wairu.sessions.council_findings import ballot_check_links, checked_link_key
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_evidence import valid_read_evidence

# Older hosts must refuse to replay a brief whose order they cannot reproduce.
BLIND_SWARM_PROTOCOL = 11
LINKED_BLIND_SWARM_PROTOCOL = 12
SCOPED_BLIND_BALLOTS_PROTOCOL = 13
CHECKED_BLIND_BALLOTS_PROTOCOL = 15
CHECKED_PASSAGE_LINES_PROTOCOL = 16
CHECKED_RESULT_VALUES_PROTOCOL = 19
NUMBERED_CHECKED_PROTOCOLS = (CHECKED_PASSAGE_LINES_PROTOCOL, CHECKED_RESULT_VALUES_PROTOCOL)
CHECKED_BLIND_BALLOTS_PROTOCOLS = (CHECKED_BLIND_BALLOTS_PROTOCOL, *NUMBERED_CHECKED_PROTOCOLS)
LINKED_BLIND_SWARM_PROTOCOLS = (LINKED_BLIND_SWARM_PROTOCOL, SCOPED_BLIND_BALLOTS_PROTOCOL, *CHECKED_BLIND_BALLOTS_PROTOCOLS)
BLIND_SWARM_PROTOCOLS = (BLIND_SWARM_PROTOCOL, *LINKED_BLIND_SWARM_PROTOCOLS)
_SCHEMA = "wairu.council.blind-swarm.v1"
_MULTI_SCHEMA = "wairu.council.blind-swarm.v2"
_CHECKED_SCHEMA = "wairu.council.blind-swarm.v3"
_CHECKED_MULTI_SCHEMA = "wairu.council.blind-swarm.v4"
_CHECKED_SCHEMAS = (_CHECKED_SCHEMA, _CHECKED_MULTI_SCHEMA)
_SAVED_ID = re.compile(r"([0-9a-f]{32})/[1-9][0-9]{0,2}@([1-9][0-9]{0,11})")
_MEMBER_ID = re.compile(r"([0-9a-f]{32})/([1-9][0-9]{0,2})(?:@([1-9][0-9]{0,11}))?")
_READ_GRANT = re.compile(r"([\w.-]+)=([^:]+):([1-9][0-9]{0,2})@([1-9][0-9]{0,11})(?:#([1-9][0-9]{0,18}))?")
_PROVENANCE = "Worker-reported findings. Refer to findings by ID. Source freshness is unverified."


@dataclass(frozen=True, slots=True)
class RequiredReadGrant:
    seat: str
    batch: str
    member: int
    receipt: str
    source: str
    revision: str
    first: int
    last: int


def passage_protocol(opening):
    version = opening.get("source_protocol", opening.get("version"))
    return opening.get("passage_protocol") if version in BLIND_SWARM_PROTOCOLS else version


def _finding_id(seed, member):
    return "finding-" + contract_digest({"seed": seed, "member": member})[:16]


def completed_finding(row):
    return row["state"] == "completed" and isinstance(row.get("summary"), str) and bool(row["summary"].strip())


def bind_swarm_budget(requested: str | None, source: str | None) -> str | None:
    """Carry a bound source swarm's spending limit into its blind council."""
    if source is None:
        return requested
    if not isinstance(source, str) or not source:
        raise ValueError("The source swarm has an invalid spending limit.")
    if requested not in (None, source):
        raise ValueError(f"The source swarm uses budget {source}. Omit --budget or use that budget.")
    return source


def swarm_finding(member):
    """Project the exact member fields used by the council evidence packet."""
    if member.get("results_audience") == "owner":
        return {"id": member["id"], "item": member["item"], "state": "owner_review",
                "generation": member.get("generation", 1), "summary": None}
    result = member.get("result") or {}
    evidence = result.get("read_evidence") if member.get("result_sequence") is not None else None
    receipts = []
    if required := member.get("required_reads"):
        if member["state"] == "completed" and valid_read_evidence(evidence, required) and evidence["verified"]:
            receipts = list(dict.fromkeys(proof for row in evidence["ranges"] for proof in row["receipts"]))
    return {
        "id": member["id"],
        "item": member["item"],
        "state": member["state"],
        "generation": member.get("generation", 1),
        "summary": result.get("summary"),
        **({"result_sequence": member["result_sequence"]} if "result_sequence" in member else {}),
        **({"required_read_receipts": receipts} if receipts else {}),
        **({key: member[key] for key in ("agent_id", "source_id", "source_generation")}
           if member.get("source_id") else {}),
        **({"requested_route": member["requested_route"]} if "requested_route" in member else {}),
        **({"worker_role": {key: member["role"][key] for key in
             ("id", "version", "layer", "sha256", "system_sha256")}} if member.get("role") else {}),
        **({"last_service": result["last_service"]} if "last_service" in result else {}),
    }


def freeze_blind_swarm(packet):
    """Split the sealed swarm snapshot into wire evidence and private attribution."""
    members = packet["members"]
    if not members or not all(completed_finding(row) for row in members):
        raise ValueError("Use --member to select completed reviewers with saved findings for blind review")
    sources = packet.get("sources")
    if any("required_read_receipts" in row for row in members):
        schema = _CHECKED_SCHEMA if sources is None else _CHECKED_MULTI_SCHEMA
    else:
        schema = _SCHEMA if sources is None else _MULTI_SCHEMA
    seed = contract_digest({"schema": schema, "source_sha256": packet["sha256"]})
    findings, attribution = [], []
    for row in members:
        identifier = _finding_id(seed, row["id"])
        findings.append({"id": identifier, "summary": row["summary"]})
        attribution.append({"finding_id": identifier, **{key: value for key, value in row.items() if key != "summary"}})
    evidence = {"schema": schema, "findings": findings, "provenance": _PROVENANCE}
    private = {
        "seed": seed, "source_sha256": packet["sha256"], "members": attribution,
        **({"sources": sources} if sources is not None else {
            "batch_id": packet["batch_id"], "through_seq": packet["through_seq"],
        }),
    }
    sealed = {**private, "sha256": contract_digest({"evidence": evidence, "attribution": private})}
    validate_blind_swarm(evidence, sealed)
    return evidence, sealed


def _validate_source_sequences(schema, private, members):
    if schema in (_MULTI_SCHEMA, _CHECKED_MULTI_SCHEMA):
        batches = {}
        seen = set()
        for member in members:
            match = _SAVED_ID.fullmatch(member["id"])
            sequence = member["result_sequence"]
            if match is None or int(match[2]) != member["generation"] or type(sequence) is not int or sequence < 1:
                raise ValueError("Invalid cross-batch swarm result")
            batch = match[1]
            if (batch, sequence) in seen:
                raise ValueError("Repeated swarm result receipt")
            seen.add((batch, sequence))
            batches[batch] = max(sequence, batches.get(batch, 0))
        expected = [{"batch_id": batch, "through_seq": batches[batch]} for batch in sorted(batches)]
        if len(expected) < 2 or private["sources"] != expected or "batch_id" in private or "through_seq" in private:
            raise ValueError("Invalid swarm source cursors")
        return
    if "sources" in private:
        raise ValueError("Unexpected cross-batch swarm attribution")
    sequences = [member.get("result_sequence") for member in members]
    if any("result_sequence" in member for member in members) and (
        not all(type(sequence) is int and sequence > 0 for sequence in sequences)
        or len(set(sequences)) != len(sequences)
        or max(sequences) != private["through_seq"]
    ):
        raise ValueError("Invalid swarm result sequence")


def validate_blind_swarm(evidence, private):
    try:
        members = private["members"]
        schema = evidence["schema"]
        _validate_source_sequences(schema, private, members)
        checked = [member for member in members if "required_read_receipts" in member]
        seed = contract_digest({"schema": schema, "source_sha256": private["source_sha256"]})
        findings = evidence["findings"]
        pairs = [
            entry["id"] == member["finding_id"] == _finding_id(seed, member["id"])
            and entry.keys() == {"id", "summary"} and isinstance(entry["summary"], str) and entry["summary"].strip()
            for entry, member in zip(findings, members, strict=True)
        ]
        if (
            evidence.keys() == {"schema", "findings", "provenance"}
            and schema in (_SCHEMA, _MULTI_SCHEMA, *_CHECKED_SCHEMAS) and evidence["provenance"] == _PROVENANCE
            and bool(checked) == (schema in _CHECKED_SCHEMAS)
            and all(_valid_required_read_receipts(member) for member in checked)
            and pairs and all(pairs) and len({entry["id"] for entry in findings}) == len(pairs)
            and private["seed"] == seed and private["sha256"] == contract_digest({
                "evidence": evidence, "attribution": {key: value for key, value in private.items() if key != "sha256"},
            })
        ):
            return
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    raise ValueError("The recorded blind swarm evidence differs from its sealed attribution")


def _valid_required_read_receipts(member):
    receipts = member["required_read_receipts"]
    return (
        _MEMBER_ID.fullmatch(member["id"]) is not None
        and type(member.get("result_sequence")) is int and member["result_sequence"] > 0
        and isinstance(receipts, list) and bool(receipts)
        and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in receipts)
        and len(set(receipts)) == len(receipts)
    )


def required_read_grants(findings, specs, seats, load_ranges):
    """Resolve checked ranges belonging to the exact selected saved findings."""
    selected = {}
    for row in findings:
        if match := _MEMBER_ID.fullmatch(row["id"]):
            batch, member, _ = match.groups()
            selected[batch, member, str(row["generation"])] = row
    grants = {}
    for spec in specs:
        if not (match := _READ_GRANT.fullmatch(spec)):
            raise ValueError("Use --cite-required-reads SEAT=BATCH:MEMBER@GENERATION[#RECEIPT].")
        seat, batch, member, generation, receipt = match.groups()
        try:
            batch = UUID(batch).hex
        except ValueError:
            raise ValueError("Use a complete swarm batch ID in --cite-required-reads.") from None
        if seat not in seats:
            raise ValueError(f"Unknown citation recipient {seat}")
        row = selected.get((batch, member, generation))
        if row is None or (receipt is not None and row.get("result_sequence") != int(receipt)):
            raise ValueError("Required reads must name one of the exact saved findings selected for this council.")
        if not row.get("required_read_receipts"):
            raise ValueError("The selected finding has no verified required reads.")
        for requirement, proof in load_ranges(batch, int(member), int(generation), row):
            for ident in proof["receipts"]:
                grant = RequiredReadGrant(
                    seat, batch, int(member), ident, requirement["path"], requirement["revision"],
                    requirement["start"], requirement["end"],
                )
                grants[grant] = None
    return list(grants)


def blind_material(material, private, recipient):
    if private is None:
        return material
    evidence = material["review_evidence"]
    findings = sorted(evidence["findings"], key=lambda row: contract_digest({
        "seed": private["seed"], "recipient": recipient, "finding": row["id"],
    }))
    return {**material, "review_evidence": {**evidence, "findings": findings}}


def finding_origins(private):
    """Index the exact source generations of the sealed anonymous findings."""
    origins = defaultdict(set)
    for member in private["members"]:
        if match := _MEMBER_ID.fullmatch(member["id"]):
            batch, ordinal, selected = match.groups()
            generation = member["generation"]
            if selected is None or int(selected) == generation:
                origins[batch, int(ordinal), generation].add(member["finding_id"])
                if type(member.get("result_sequence")) is int:
                    origins[batch, int(ordinal), "result", member["result_sequence"]].add(member["finding_id"])
                for receipt in member.get("required_read_receipts", ()):
                    origins[batch, int(ordinal), receipt].add(member["finding_id"])
    return origins


def findings_for_reads(origins, reads):
    findings = set()
    for read in reads:
        if confirmation := read.get("confirmation"):
            coordinates = (read["batch"], read["member"])
            if check := read.get("checked_finding"):
                findings.update(origins.get((*coordinates, "result", check["result_sequence"]), ()))
                continue
            generation = confirmation.get("confirmed_generation", read["generation"])
            findings.update(origins.get((*coordinates, generation), ()))
            findings.update(origins.get((*coordinates, read.get("id")), ()))
    return sorted(findings)


def finding_source_links(origins, packet, recipients, allowed):
    """Project links common to the recipients and their granted entries."""
    if not packet or not recipients:
        return {}
    allowed = set(allowed)
    reads = packet.get("worker_reads", {})
    pairs = set.intersection(*(
        {(finding, entry) for entry, proofs in reads.get(seat, {}).items()
         if entry in allowed for finding in findings_for_reads(origins, proofs)}
        for seat in recipients
    ))
    links = {}
    for finding, entry in sorted(pairs):
        links.setdefault(finding, []).append(entry)
    return links


def scoped_linked_ballots(records, origins, allowed, material, *, legacy_refresh=()):
    """Forward a ballot only within its own recorded evidence scope."""
    entries = set(allowed)
    links = material.get("finding_sources", {})
    checked = {checked_link_key(row) for row in material.get("checked_findings", ())}
    withdrawn = set(material.get("findings_with_withdrawn_sources", ()))
    visible = []
    for record in records:
        seat = record["seat"]
        ballot = record.get("ballot")
        status = record["status"]
        if ballot is not None:
            delivery = record.get("source_delivery", {})
            source_entries = record.get("source_basis", delivery.get("entries", ()))
            source_reads = record.get("source_basis_reads", delivery.get("worker_reads", {}))
            source_withdrawals = record.get("withdrawn_finding_basis", ())
            if (
                not delivery or not entries.issuperset(source_entries)
                or not withdrawn.issuperset(source_withdrawals)
                or not checked.issuperset(ballot_check_links(origins, source_reads))
                or (seat in legacy_refresh and "withdrawn_finding_basis" not in record)
                or any(entry not in links.get(finding, ()) for entry in source_entries
                       for finding in findings_for_reads(origins, source_reads.get(entry, ())))
            ):
                ballot, status = None, "withheld"
        visible.append({"seat": seat, "status": status, "ballot": ballot})
    return visible
