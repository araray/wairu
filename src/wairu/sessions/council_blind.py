"""Freeze anonymous swarm findings and keep their attribution local to the council."""

from wairu.sessions.journal import contract_digest

# Older hosts must refuse to replay a brief whose order they cannot reproduce.
BLIND_SWARM_PROTOCOL = 11
_SCHEMA = "wairu.council.blind-swarm.v1"
_PROVENANCE = "Worker-reported findings. Refer to findings by ID. Source freshness is unverified."


def passage_protocol(opening):
    version = opening.get("source_protocol", opening.get("version"))
    return opening.get("passage_protocol") if version == BLIND_SWARM_PROTOCOL else version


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
    result = member.get("result") or {}
    return {
        "id": member["id"],
        "item": member["item"],
        "state": member["state"],
        "generation": member.get("generation", 1),
        "summary": result.get("summary"),
        **({"result_sequence": member["result_sequence"]} if "result_sequence" in member else {}),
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
    seed = contract_digest({"schema": _SCHEMA, "source_sha256": packet["sha256"]})
    findings, attribution = [], []
    for row in members:
        identifier = _finding_id(seed, row["id"])
        findings.append({"id": identifier, "summary": row["summary"]})
        attribution.append({"finding_id": identifier, **{key: value for key, value in row.items() if key != "summary"}})
    evidence = {"schema": _SCHEMA, "findings": findings, "provenance": _PROVENANCE}
    private = {
        "seed": seed, "batch_id": packet["batch_id"], "through_seq": packet["through_seq"],
        "source_sha256": packet["sha256"], "members": attribution,
    }
    sealed = {**private, "sha256": contract_digest({"evidence": evidence, "attribution": private})}
    validate_blind_swarm(evidence, sealed)
    return evidence, sealed


def validate_blind_swarm(evidence, private):
    try:
        members = private["members"]
        sequences = [member.get("result_sequence") for member in members]
        if any("result_sequence" in member for member in members) and (
            not all(type(sequence) is int and sequence > 0 for sequence in sequences)
            or len(set(sequences)) != len(sequences)
            or max(sequences) != private["through_seq"]
        ):
            raise ValueError("Invalid swarm result sequence")
        seed = contract_digest({"schema": _SCHEMA, "source_sha256": private["source_sha256"]})
        findings = evidence["findings"]
        pairs = [
            entry["id"] == member["finding_id"] == _finding_id(seed, member["id"])
            and entry.keys() == {"id", "summary"} and isinstance(entry["summary"], str) and entry["summary"].strip()
            for entry, member in zip(findings, members, strict=True)
        ]
        if (
            evidence.keys() == {"schema", "findings", "provenance"}
            and evidence["schema"] == _SCHEMA and evidence["provenance"] == _PROVENANCE
            and pairs and all(pairs) and len({entry["id"] for entry in findings}) == len(pairs)
            and private["seed"] == seed and private["sha256"] == contract_digest({
                "evidence": evidence, "attribution": {key: value for key, value in private.items() if key != "sha256"},
            })
        ):
            return
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    raise ValueError("The recorded blind swarm evidence differs from its sealed attribution")


def blind_material(material, private, recipient):
    if private is None:
        return material
    evidence = material["review_evidence"]
    findings = sorted(evidence["findings"], key=lambda row: contract_digest({
        "seed": private["seed"], "recipient": recipient, "finding": row["id"],
    }))
    return {**material, "review_evidence": {**evidence, "findings": findings}}
