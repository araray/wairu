"""Keep the vote anchored to literal admitted source when normalizing an offset."""

import hashlib
import json

import pytest

from wairu.sessions.council import _vote


def _vote_with_citations(text, claims, *, correct=True):
    start = 73
    pages = {"approved": {"source": "review.txt", "revision": "fixture", "start": start,
                          "end": start + len(text.encode()), "text": text}}
    response = json.dumps({"choice": "Ship", "rationale": "The exact quote supports this choice.",
                           "strongest_objection": "Recheck the source.", "verification": "Use the numbered review.",
                           "citations": claims})
    return _vote({"status": "returned", "response": response}, ["Ship", "Hold"], pages,
                 require_citations=True, correct_citation_offsets=correct)


def test_unique_unicode_quote_keeps_exact_byte_range_after_offset_correction():
    pytest.importorskip("semantiscan.indexing.passages")
    prefix, quote = "é 🔧 ", "strict assertion"
    bad_offset = len(prefix)
    good_offset = len(prefix.encode())
    citation = {"field": "rationale", "entry_id": "approved", "quote": quote, "offset": bad_offset}
    assert _vote_with_citations(prefix + quote, [citation], correct=False)["status"] == "invalid_ballot"
    record = _vote_with_citations(prefix + quote, [citation])
    assert record["status"] == "voted"
    assert record["citation_offset_corrections"] == [
        {"citation": 1, "supplied_offset": bad_offset, "resolved_offset": good_offset},
    ]
    assert record["source_citations"] == [{
        "entry_id": "approved", "field": "rationale", "start": 73 + good_offset,
        "end": 73 + good_offset + len(quote.encode()), "quote_sha256": hashlib.sha256(quote.encode()).hexdigest(),
    }]


@pytest.mark.parametrize("change,text", [
    ({"offset": False}, "word"),
    ({"offset": -1}, "word"),
    ({"offset": 1}, "word word"),
    ({"quote": "different"}, "word"),
    ({"entry_id": "other seat"}, "word"),
])
def test_correction_does_not_count_an_ambiguous_ungranted_or_malformed_citation(change, text):
    pytest.importorskip("semantiscan.indexing.passages")
    citation = {"field": "rationale", "entry_id": "approved", "quote": "word", "offset": 0, **change}
    record = _vote_with_citations(text, [citation])
    assert record["status"] == "invalid_ballot" and record["completion_issue"] == "invalid_citation"
    assert "source_citations" not in record and "citation_offset_corrections" not in record


def test_explicit_duplicate_match_and_canonical_duplicate_validation():
    pytest.importorskip("semantiscan.indexing.passages")
    citation = {"field": "rationale", "entry_id": "approved", "quote": "word", "offset": 5}
    record = _vote_with_citations("word word", [citation])
    assert record["status"] == "voted" and record["source_citations"][0]["start"] == 78
    assert "citation_offset_corrections" not in record
    duplicate = _vote_with_citations("word", [citation, {**citation, "offset": 0}])
    assert duplicate["status"] == "invalid_ballot" and "citation_offset_corrections" not in duplicate
