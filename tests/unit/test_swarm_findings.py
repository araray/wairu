"""Exact citation checks for required Swarm findings."""

import pytest

from wairu.sessions.swarm_findings import _binding, _complete_row


def test_finding_row_can_be_rebuilt_from_overlapping_confirmed_fragments():
    pieces = [(8, "100)", True, "later"), (0, "limit = 1", False, "first")]
    assert _complete_row(pieces) == (["first", "later"], "limit = 100)")
    assert _complete_row([(0, "limit", False, "first"), (8, "100)", True, "later")]) is None
    with pytest.raises(ValueError, match="fragments disagree"):
        _complete_row([(0, "limit = 9", False, "first"), (8, "100)", True, "later")])


def test_literal_verification_uses_exact_utf8_occurrence_and_token_boundary():
    passages = pytest.importorskip("semantiscan.indexing.passages")
    range_binding = {"path": "policy.py", "revision": "sha256:fixture", "start": 1, "end": 1}
    check = {"id": "limit", "ranges": [1], "literal": "100"}
    available = {(1, 1): (["read-id"], "é 1000 + 100 + 100")}
    finding = {"id": "limit", "claim": "The configured limit is 100.", "value": "100",
               "citation": {"range": 1, "line": 1, "quote": "100"}}

    def bind():
        return _binding(passages.SourcePassage, finding, check, [range_binding], available)

    assert bind()["issue"] == "quote_not_verified"
    finding["citation"]["byte_offset"] = len("é ".encode())
    assert bind()["issue"] == "literal_not_verified"
    offset = len("é 1000 + ".encode())
    finding["citation"]["byte_offset"] = offset
    verified = bind()
    assert verified["value"] == "100" and verified["line_byte_offset"] == offset
    assert verified["read_receipts"] == ["read-id"] and "issue" not in verified
