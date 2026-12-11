"""Checked Swarm quotations remain inside their Council seat grants."""

from copy import deepcopy
from hashlib import sha256

import pytest

from wairu.sessions.council_blind import finding_origins, scoped_linked_ballots
from wairu.sessions.council_findings import (
    checked_links,
    inspect_checked_fragment,
    validate_checked_grants,
)

BATCH = "b" * 32


def _fixture():
    private = {"members": [{"id": f"{BATCH}/1@2", "generation": 2,
                            "result_sequence": 13, "finding_id": "finding-review"}]}
    origin = {"batch": BATCH, "member": 1, "id": "read", "generation": 2,
              "confirmation": {"confirmed_generation": 2}}
    checked = {**origin, "checked_finding": {
        "id": "pagination", "result_sequence": 13, "line": 9, "start_column": 3, "end_column": 6,
        "quote_sha256": sha256(b"100").hexdigest(), "value": "100",
    }}
    packet = {"seats": {"reader": ["entry"], "peer": ["entry"]},
              "entries": {"entry": {"text": "100", "content_sha256": checked["checked_finding"]["quote_sha256"]}},
              "worker_reads": {"reader": {"entry": [checked]}, "peer": {"entry": [origin]}}}
    return packet, finding_origins(private), checked


def test_a_shared_passage_does_not_share_the_checked_finding_or_the_ballot():
    packet, origins, proof = _fixture()
    validate_checked_grants(packet, origins)
    assert checked_links(origins, packet, ["reader"], ["entry"]) == [
        {"finding_id": "finding-review", "check_id": "pagination", "entry_id": "entry", "source_line": 9,
         "verification": "literal", "value": "100"},
    ]
    assert checked_links(origins, packet, ["peer"], ["entry"]) == []
    assert checked_links(origins, packet, ["reader", "peer"], ["entry"]) == []
    [numbered] = checked_links(origins, packet, ["reader"], ["entry"], numbered=True)
    assert numbered["source_line"] == 9 and numbered["passage_line"] == 1
    ballot = {"seat": "reader", "status": "voted", "ballot": {"choice": "agree"},
              "source_delivery": {"entries": ["entry"], "worker_reads": {"entry": [proof]}}}
    generic = {"finding_sources": {"finding-review": ["entry"]}}
    assert scoped_linked_ballots([ballot], origins, ["entry"], generic) == [
        {"seat": "reader", "status": "withheld", "ballot": None},
    ]
    authorized = {**generic, "checked_findings": checked_links(origins, packet, ["reader"], ["entry"])}
    assert scoped_linked_ballots([ballot], origins, ["entry"], authorized)[0]["status"] == "voted"


def test_checked_grant_must_name_the_selected_saved_result():
    packet, origins, proof = _fixture()
    proof["checked_finding"]["result_sequence"] = 12
    with pytest.raises(ValueError, match="Invalid recorded checked finding"):
        validate_checked_grants(packet, origins)


@pytest.mark.parametrize("value", [False, 0, -42, "derived label"])
def test_typed_checked_values_keep_their_type_and_seat_scope(value):
    packet, origins, proof = _fixture()
    check = proof["checked_finding"]
    check.pop("value")
    check["checked_value"] = value
    validate_checked_grants(packet, origins)
    [link] = checked_links(origins, packet, ["reader"], ["entry"], numbered=True)
    assert link["verification"] == "expected_value" and link["passage_line"] == 1
    assert type(link["value"]) is type(value) and link["value"] == value
    assert not checked_links(origins, packet, ["reader", "peer"], ["entry"])
    packet["worker_reads"]["peer"]["entry"] = [deepcopy(proof)]
    assert checked_links(origins, packet, ["reader", "peer"], ["entry"], numbered=True) == [link]


def test_equal_python_values_with_different_json_types_do_not_share_proof_or_ballots():
    packet, origins, proof = _fixture()
    proof["checked_finding"].pop("value")
    proof["checked_finding"]["checked_value"] = False
    other = deepcopy(proof)
    other["checked_finding"]["checked_value"] = 0
    packet["worker_reads"]["peer"]["entry"] = [other]
    validate_checked_grants(packet, origins)
    assert not checked_links(origins, packet, ["reader", "peer"], ["entry"])
    ballot = {"seat": "reader", "status": "voted", "ballot": {"choice": "agree"},
              "source_delivery": {"entries": ["entry"], "worker_reads": {"entry": [proof]}}}
    material = {"finding_sources": {"finding-review": ["entry"]},
                "checked_findings": checked_links(origins, packet, ["peer"], ["entry"])}
    assert scoped_linked_ballots([ballot], origins, ["entry"], material)[0]["status"] == "withheld"
    packet["worker_reads"]["reader"]["entry"].append(other)
    with pytest.raises(ValueError, match="different sealed grants"):
        validate_checked_grants(packet, origins)


def test_inspecting_a_checked_read_only_returns_the_granted_overlap():
    packet, _, proof = _fixture()
    report = {"receipt": {"id": "read", "first": 9, "last": 9, "first_column": 4, "end_position": [10, 0]},
              "status": "verified", "lines": ["9|00 outside quote"]}
    assert inspect_checked_fragment(proof, packet["entries"]["entry"], report)["lines"] == ["9|00"]
