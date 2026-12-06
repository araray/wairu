"""Typed findings for a Council that is gathering advice."""

from itertools import islice, zip_longest

from wairu.sessions.session_redaction import redact_known_secrets

CONSULTATION_SPELL = "wairu/council/explore"
CONSULTATION_SCHEMA = "wairu.council.consultation.v1"
EXPLANATIONS = ("finding", "uncertainty", "objection", "verification")


def consultation_contract(labels, field_chars: int, max_findings: int) -> dict:
    return {"deliverables": list(labels), "field_chars": field_chars, "max_findings": max_findings}


def valid_consultation(contract: object) -> bool:
    if (not isinstance(contract, dict) or contract.keys() != {"deliverables", "field_chars", "max_findings"}
            or type(contract["field_chars"]) is not int or contract["field_chars"] < 1
            or type(contract["max_findings"]) is not int or contract["max_findings"] < 0):
        return False
    labels = contract["deliverables"]
    return (isinstance(labels, list) and bool(labels) and all(isinstance(label, str) and label.strip() for label in labels)
            and len(labels) == len(set(labels)))


def findings_response_format(contract: dict) -> dict:
    text = {"type": "string", "minLength": 1, "maxLength": contract["field_chars"]}
    properties = {
        **dict.fromkeys(EXPLANATIONS, text),
        "brief_quote": {"type": "string", "maxLength": contract["field_chars"]},
    }
    finding = {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    labels = contract["deliverables"]
    return {"type": "json_schema", "json_schema": {
        "name": "council_findings", "strict": True,
        "schema": {"type": "object", "required": ["findings"], "additionalProperties": False,
                   "properties": {"findings": {"type": "object", "properties": dict.fromkeys(labels, finding),
                                               "required": labels, "additionalProperties": False}}},
    }}


def parse_findings(payload: dict, contract: dict, question: str) -> list[dict]:
    if payload.keys() != {"findings"} or not isinstance(payload["findings"], dict):
        raise ValueError("Key every finding by its deliverable")
    rows = []
    for label, value in payload["findings"].items():
        if not isinstance(value, dict) or value.keys() != {"brief_quote", *EXPLANATIONS}:
            raise ValueError("Invalid Council finding fields")
        rows.append({"deliverable": label, **value})
    return validate_findings(rows, contract, question)


def validate_findings(value: object, contract: dict, question: str) -> list[dict]:
    labels = contract["deliverables"]
    if not isinstance(value, list) or len(value) != len(labels):
        raise ValueError("Return one finding for each deliverable")
    by_label = {}
    for row in value:
        if not isinstance(row, dict) or row.keys() != {"deliverable", "brief_quote", *EXPLANATIONS}:
            raise ValueError("Invalid Council finding fields")
        label = row["deliverable"]
        if not isinstance(label, str) or label not in labels or label in by_label:
            raise ValueError("Use each admitted deliverable exactly once")
        for field in (*EXPLANATIONS, "brief_quote"):
            text = row[field]
            if (not isinstance(text, str) or len(text) > contract["field_chars"]
                    or (field != "brief_quote" and not text.strip())):
                raise ValueError("Invalid Council finding text")
            text.encode("utf-8")
        if row["brief_quote"] and (not row["brief_quote"].strip() or row["brief_quote"] not in question):
            raise ValueError("A quote must occur literally in the admitted question")
        by_label[label] = row
    return [by_label[label] for label in labels]


def consultation_round(question: str, contract: dict, seats: list[dict]) -> dict:
    count = sum(row["status"] == "consulted" for row in seats)
    status = ("consulted" if count == len(seats) else "partial") if count else "unresolved"
    return {"schema": CONSULTATION_SCHEMA, "question": question, "consultation": contract,
            "seats": seats, "status": status}


def bounded_findings(seats: list[dict], contract: dict, *, redact: bool = True) -> list[dict]:
    """Project findings with seat attribution, giving each seat a slot before the next item."""
    grouped = [[{"seat": row["seat"], **finding} for finding in row["findings"]]
               for row in seats if row["status"] == "consulted"]
    selected = islice((finding for group in zip_longest(*grouped) for finding in group if finding is not None),
                      contract["max_findings"])
    if not redact:
        return list(selected)
    return [{key: redact_known_secrets(text) for key, text in finding.items()} for finding in selected]
