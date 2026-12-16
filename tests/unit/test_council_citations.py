"""Keep the vote anchored to literal admitted source when normalizing an offset."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from wairu.sessions.council import (
    _ballot_response_format, _fit_model_generation, _previous_citation_feedback, _vote, council_generation_policy,
)
from wairu.sessions.council_memo import _voter, format_citation_entry_corrections, format_citation_rejection
from wairu.sessions.council_sources import WORKSPACE_SCHEMA, scoped_material, verify_quote_citation_bindings


def _vote_with_citations(text, claims, *, correct=True, line_citations=False, deduplicate_citations=False):
    start = 73
    pages = {"approved": {"source": "review.txt", "revision": "fixture", "start": start,
                          "end": start + len(text.encode()), "text": text}}
    response = json.dumps({"choice": "Ship", "rationale": "The exact quote supports this choice.",
                           "strongest_objection": "Recheck the source.", "verification": "Use the numbered review.",
                           "citations": claims})
    return _vote({"status": "returned", "response": response}, ["Ship", "Hold"], pages,
                 require_citations=True, correct_citation_offsets=correct, line_citations=line_citations,
                 deduplicate_citations=deduplicate_citations)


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


@pytest.mark.parametrize("change,text,reason", [
    ({"offset": False}, "word", "invalid_offset"),
    ({"offset": -1}, "word", "invalid_offset"),
    ({"offset": 1}, "word word", "unverified_quote"),
    ({"quote": "different"}, "word", "unverified_quote"),
    ({"entry_id": "other seat"}, "word", "unavailable_passage"),
])
def test_correction_does_not_count_an_ambiguous_ungranted_or_malformed_citation(change, text, reason):
    pytest.importorskip("semantiscan.indexing.passages")
    citation = {"field": "rationale", "entry_id": "approved", "quote": "word", "offset": 0, **change}
    record = _vote_with_citations(text, [citation])
    assert record["status"] == "invalid_ballot" and record["completion_issue"] == "invalid_citation"
    assert record["citation_rejection"] == {"reason": reason, "citation": 1}
    assert "source_citations" not in record and "citation_offset_corrections" not in record


def _misbound_quote():
    supplied, resolved = "a" * 64, "b" * 64
    original = {"source": "review.txt", "revision": "fixture", "commit": "snapshot",
                "start": 0, "end": 5, "text": "other"}
    target = {**original, "start": 10, "end": 21, "text": "é evidence"}
    claims = [{"field": "rationale", "entry_id": supplied, "quote": "evidence"}]
    response = json.dumps({"choice": "Ship", "rationale": "Evidence", "strongest_objection": "Risk",
                           "verification": "Check", "citations": claims})
    return {supplied: original, resolved: target}, {"seat": "reader", "status": "returned", "response": response}


def test_unique_exact_quote_repairs_only_the_passage_reference_and_reopens():
    pytest.importorskip("semantiscan.indexing.passages")
    entries, reply = _misbound_quote()
    supplied, resolved = entries
    assert _vote(reply, ["Ship"], entries, require_citations=True)["status"] == "invalid_ballot"

    record = _vote(reply, ["Ship"], entries, require_citations=True, correct_citation_entries=True)
    assert record["status"] == "voted" and record["ballot"]["choice"] == "Ship"
    assert record["response"] == reply["response"]
    assert record["citation_entry_corrections"] == [{
        "citation": 1, "supplied_entry_id": supplied, "resolved_entry_id": resolved,
    }]
    assert record["source_citations"] == [{
        "field": "rationale", "entry_id": resolved, "start": 13, "end": 21,
        "quote_sha256": hashlib.sha256(b"evidence").hexdigest(),
    }]
    assert format_citation_entry_corrections(record) == [
        "Citation 1 matched a different granted passage in the same source revision",
    ]
    private = _voter(record, {"Ship": 1}, {}, {}, {}, "Ship", shareable=False)
    public = _voter(record, {"Ship": 1}, {}, {}, {}, "Ship", shareable=True)
    assert private["citation_entry_corrections"] == record["citation_entry_corrections"]
    assert "citation_entry_corrections" not in public and supplied not in json.dumps(public)
    packet = {"entries": entries, "seats": {"reader": list(entries)}}
    verify_quote_citation_bindings(record, packet)
    changed = {**record, "citation_entry_corrections": []}
    with pytest.raises(ValueError, match="reproduced quote bindings"):
        verify_quote_citation_bindings(changed, packet)


@pytest.mark.parametrize("case", ["ungranted", "different_source", "different_commit", "multiple_grants",
                                  "repeated", "incorrect_offset", "nonliteral"])
def test_entry_correction_requires_grant_identity_and_one_literal_occurrence(case):
    pytest.importorskip("semantiscan.indexing.passages")
    entries, reply = _misbound_quote()
    _, resolved = entries
    claim = json.loads(reply["response"])
    if case == "ungranted":
        del entries[resolved]
    elif case == "different_source":
        entries[resolved]["source"] = "unrelated.txt"
    elif case == "different_commit":
        entries[resolved]["commit"] = "another"
    elif case == "multiple_grants":
        entries["c" * 64] = dict(entries[resolved], start=35, end=46)
    elif case == "repeated":
        entries[resolved].update(text="evidence evidence", end=27)
    elif case == "incorrect_offset":
        claim["citations"][0]["offset"] = 0
    elif case == "nonliteral":
        claim["citations"][0]["quote"] = "different"
    record = _vote({**reply, "response": json.dumps(claim)}, ["Ship"], entries,
                   require_citations=True, correct_citation_entries=True, correct_citation_offsets=True)
    assert record["status"] == "invalid_ballot"
    assert "source_citations" not in record and "citation_entry_corrections" not in record


def test_explicit_duplicate_match_and_canonical_duplicate_validation():
    pytest.importorskip("semantiscan.indexing.passages")
    citation = {"field": "rationale", "entry_id": "approved", "quote": "word", "offset": 5}
    record = _vote_with_citations("word word", [citation])
    assert record["status"] == "voted" and record["source_citations"][0]["start"] == 78
    assert "citation_offset_corrections" not in record
    duplicate = _vote_with_citations("word", [citation, {**citation, "offset": 0}])
    assert duplicate["status"] == "invalid_ballot" and "citation_offset_corrections" not in duplicate
    assert duplicate["citation_rejection"] == {"reason": "duplicate_citation", "citation": 2}


def test_verified_duplicate_counts_once_without_removing_invalid_or_distinct_citations():
    pytest.importorskip("semantiscan.indexing.passages")
    citation = {"field": "rationale", "entry_id": "approved", "line": 1}
    claims = [citation, citation, {**citation, "field": "verification"}, {**citation, "line": 2}]
    receipt = _vote_with_citations("same\nsame\n", claims, line_citations=True, deduplicate_citations=True)
    assert receipt["status"] == "voted"
    assert receipt["duplicate_citation_ordinals"] == [2]
    assert [(c["field"], c["start"]) for c in receipt["source_citations"]] == [
        ("rationale", 73), ("verification", 73), ("rationale", 78),
    ]
    invalid = _vote_with_citations("same\nsame\n", [*claims, {**citation, "entry_id": "withheld"}],
                                   line_citations=True, deduplicate_citations=True)
    assert invalid["citation_rejection"] == {"reason": "unavailable_passage", "citation": 5}
    assert "duplicate_citation_ordinals" not in invalid


def test_numbered_citation_binds_the_right_utf8_occurrence_without_the_separator():
    pytest.importorskip("semantiscan.indexing.passages")
    prefix, row = "é\r\n👋 check\u2028", "👋 check"
    raw = prefix + row + "\r\n"
    citation = {"field": "rationale", "entry_id": "approved", "line": 3}
    record = _vote_with_citations(raw, [citation], line_citations=True)
    assert record["status"] == "voted"
    assert record["source_citations"] == [{
        "entry_id": "approved", "field": "rationale", "start": 73 + len(prefix.encode()),
        "end": 73 + len((prefix + row).encode()), "quote_sha256": hashlib.sha256(row.encode()).hexdigest(),
    }]
    assert _vote_with_citations(raw, [citation])["citation_rejection"]["reason"] == "invalid_fields"


@pytest.mark.parametrize("changes,reason", [
    ({"line": True}, "invalid_line"), ({"line": 0}, "invalid_line"), ({"line": 2}, "invalid_line"),
    ({"line": 3}, "invalid_line"), ({"entry_id": "withheld"}, "unavailable_passage"),
    ({"quote": "word"}, "invalid_line_fields"),
])
def test_numbered_citations_reject_blank_foreign_and_invalid_rows(changes, reason):
    pytest.importorskip("semantiscan.indexing.passages")
    citation = {"field": "rationale", "entry_id": "approved", "line": 1, **changes}
    record = _vote_with_citations("word\r\n \r\n", [citation], line_citations=True)
    assert record["status"] == "invalid_ballot"
    assert record["citation_rejection"] == {"reason": reason, "citation": 1}
    assert format_citation_rejection(record).startswith("Citation 1 rejected.")


def test_numbered_brief_and_schema_use_only_granted_rows():
    packet = {"schema": WORKSPACE_SCHEMA,
              "entries": {"ok": {"entry_id": "ok", "text": "é\r\nrow"}, "withheld": {"text": "private"}}}
    material = scoped_material({}, packet, ["ok"], line_citations=True)
    assert material["source_passages"] == [
        {"entry_id": "ok", "lines": [{"line": 1, "text": "é"}, {"line": 2, "text": "row"}]},
    ]
    assert packet["entries"]["ok"]["text"] == "é\r\nrow"
    output = _ballot_response_format(["Ship"], ["ok"], with_requests=False, can_assess=False,
                                     line_citations=True, require_citations=True)
    schema = output["json_schema"]["schema"]
    assert "citations" in schema["required"]
    citation = schema["properties"]["citations"]["items"]
    assert citation["required"] == ["field", "entry_id", "line"]
    assert citation["properties"]["entry_id"]["enum"] == ["ok"]


def test_required_quote_array_applies_to_new_structured_councils_and_survives_replay():
    from jsonschema import Draft202012Validator

    original = council_generation_policy(structured_ballots=True, settings={})
    opened = council_generation_policy(structured_ballots=True, settings={}, require_citations=True)
    assert opened == {**original, "require_quote_citation_array": True, "correct_citation_entries": True}
    assert council_generation_policy(**opened) == opened
    assert council_generation_policy(**original) == original
    assert council_generation_policy(
        structured_ballots=True, settings={"require_quote_citation_array": False}, require_citations=True,
    ) == {**original, "correct_citation_entries": True}
    assert council_generation_policy(
        structured_ballots=True, settings={"correct_citation_entries": False}, require_citations=True,
    ) == {**original, "require_quote_citation_array": True}

    ballot = {"choice": "Ship", "rationale": "Evidence", "strongest_objection": "Risk", "verification": "Check"}
    for policy in (original, opened):
        schema = _ballot_response_format(
            ["Ship"], ["granted"], with_requests=False, can_assess=False, require_citations=True,
            require_quote_citation_array=policy.get("require_quote_citation_array", False),
        )["json_schema"]["schema"]
        validator = Draft202012Validator(schema)
        assert validator.is_valid(ballot) == (policy == original)
        citation = {"field": "rationale", "entry_id": "granted", "quote": "Verified text"}
        assert validator.is_valid({**ballot, "citations": [citation]})
        assert validator.is_valid({**ballot, "choice": None, "citations": []})


@pytest.mark.parametrize("field", ["rationale", "strongest_objection", "verification"])
def test_ballot_field_limit_matches_decoder_without_changing_citation_evidence(field):
    from jsonschema import Draft202012Validator

    policy = council_generation_policy(structured_ballots=True, settings={"ballot_field_chars": 8})
    assert policy["ballot_field_chars"] == 8 and council_generation_policy(**policy) == policy
    assert "ballot_field_chars" not in council_generation_policy(structured_ballots=True, settings={})
    schema = _ballot_response_format(
        ["Ship"], ["admitted"], with_requests=False, can_assess=False, ballot_field_chars=policy["ballot_field_chars"],
    )["json_schema"]["schema"]
    quote = "exact evidence from the original passage"
    entries = {"admitted": {"source": "case.txt", "revision": "rev", "start": 0, "end": len(quote), "text": quote}}
    ballot = {
        "choice": "Ship", "rationale": "é" * 8, "strongest_objection": "Risk", "verification": "Check",
        "citations": [{"field": "rationale", "entry_id": "admitted", "offset": 0, "quote": quote}],
    }
    validator = Draft202012Validator(schema)
    assert validator.is_valid(ballot)
    vote = _vote({"status": "returned", "response": json.dumps(ballot)}, ["Ship"], entries,
                 require_citations=True, ballot_field_chars=8)
    assert vote["status"] == "voted" and vote["source_citations"][0]["quote_sha256"] == hashlib.sha256(quote.encode()).hexdigest()
    over = {**ballot, field: "é" * 9}
    assert not validator.is_valid(over)
    record = {"status": "returned", "response": json.dumps(over)}
    assert _vote(record, ["Ship"], entries, ballot_field_chars=8)["completion_issue"] == "ballot_length_limit"
    assert _vote(record, ["Ship"], entries)["status"] == "voted"


@pytest.mark.parametrize("numbered", [False, True])
def test_ballot_citation_count_is_checked_before_deduplication(numbered):
    from jsonschema import Draft202012Validator

    entries = {"admitted": {"source": "case.txt", "revision": "rev", "start": 0, "end": 5, "text": "proof"}}
    policy = council_generation_policy(structured_ballots=True, settings={"ballot_max_citations": 1})
    assert policy["ballot_max_citations"] == 1 and council_generation_policy(**policy) == policy
    schema = _ballot_response_format(
        ["Ship"], ["admitted"], with_requests=False, can_assess=False, line_citations=numbered,
        line_entries=entries, require_citations=True, ballot_max_citations=1,
    )["json_schema"]["schema"]
    citation = {"field": "rationale", "entry_id": "admitted", **({"line": 1} if numbered else {"quote": "proof"})}
    ballot = {"choice": "Ship", "rationale": "Evidence", "strongest_objection": "Risk", "verification": "Check",
              "citations": [citation]}
    validator = Draft202012Validator(schema)
    assert validator.is_valid(ballot)
    params = {"require_citations": True, "line_citations": numbered, "deduplicate_citations": True,
              "ballot_max_citations": 1}
    vote = _vote({"status": "returned", "response": json.dumps(ballot)}, ["Ship"], entries, **params)
    assert vote["status"] == "voted" and len(vote["source_citations"]) == 1
    ballot["citations"].append(citation)
    assert not validator.is_valid(ballot)
    over = _vote({"status": "returned", "response": json.dumps(ballot)}, ["Ship"], entries, **params)
    assert over["completion_issue"] == "ballot_citation_limit" and "source_citations" not in over


def test_structured_citation_lines_are_scoped_to_the_named_passage():
    from jsonschema import Draft202012Validator

    schema = _ballot_response_format(
        ["Ship"], ["first", "second", "blank"], with_requests=False, can_assess=False, line_citations=True,
        require_citations=True, line_entries={
            "first": {"text": "alpha\r\n \r\nβ"}, "second": {"text": "z\nq"},
            "blank": {"text": "\n\t"}, "foreign": {"text": "private"},
        },
    )["json_schema"]["schema"]
    check = Draft202012Validator(schema)
    ballot = {"choice": "Ship", "rationale": "Evidence", "strongest_objection": "Risk", "verification": "Check"}
    for entry, line, valid in [
        ("first", 3, True), ("second", 2, True), ("first", 2, False), ("second", 3, False),
        ("blank", 1, False), ("foreign", 1, False), ("first", True, False),
    ]:
        citation = {"field": "rationale", "entry_id": entry, "line": line}
        assert check.is_valid({**ballot, "citations": [citation]}) is valid


def test_new_generation_options_are_canonical_only_when_admitted():
    from wairu.config import load_default_config

    defaults = load_default_config()["wairu"]["council"]
    reply_limit = defaults["verified_reply_max_bytes"]
    legacy = council_generation_policy(structured_ballots=True, line_citations=True)
    new = council_generation_policy(structured_ballots=True, line_citations=True, settings={})
    disabled = council_generation_policy(structured_ballots=True, line_citations=True, settings={
        "constrain_line_citations": False, "reserve_output_context": False, "include_prior_ballot_tally": False,
        "strict_numbered_ballots": False, "tokenizer_seat_time_fraction": 0.0,
        "include_prior_citation_feedback": False, "deduplicate_citations": False, "verified_reply_max_bytes": 0,
        "include_prior_output_feedback": False, "stop_on_transport_failure": False, "enforce_output_budget": False,
        "peer_ballot_field_bytes": 0, "facilitator_ballot_field_bytes": 0, "fit_darwin_advice": False,
        "shared_ballot_budget_bytes": 0,
    }, fit_model_output=False)
    assert new == {**legacy, "constrain_line_citations": True, "reserve_output_context": True,
                   "refit_output_on_context_refusal": True, "fit_darwin_advice": True,
                   "tokenizer_seat_time_fraction": defaults["tokenizer_seat_time_fraction"],
                   "strict_numbered_ballots": True,
                   "peer_ballot_field_bytes": defaults["peer_ballot_field_bytes"],
                   "facilitator_ballot_field_bytes": defaults["facilitator_ballot_field_bytes"],
                   "shared_ballot_budget_bytes": defaults["shared_ballot_budget_bytes"],
                   "include_prior_ballot_tally": True, "include_prior_citation_feedback": True, "citation_feedback_version": 2,
                   "deduplicate_citations": True, "fit_model_output": True, "verified_reply_max_bytes": reply_limit,
                   "include_prior_output_feedback": True, "stop_on_transport_failure": True,
                   "enforce_output_budget": True, "output_budget_fit": "answer_first"}
    assert disabled == {**legacy, "enforce_output_budget": False, "output_budget_fit": "answer_first",
                        "tokenizer_seat_time_fraction": 0.0,
                        "peer_ballot_field_bytes": 0, "facilitator_ballot_field_bytes": 0,
                        "shared_ballot_budget_bytes": 0}
    without_preflight = council_generation_policy(context_preflight=False, settings={})
    assert "reserve_output_context" not in without_preflight
    assert "tokenizer_seat_time_fraction" not in without_preflight
    assert "fit_darwin_advice" not in without_preflight
    assert council_generation_policy(**legacy) == legacy
    assert council_generation_policy(**disabled) == disabled
    assert council_generation_policy(**new) == new


def test_ballot_limit_feedback_preserves_the_policy_of_older_admissions():
    from wairu.sessions.council import _previous_output_feedback

    legacy = council_generation_policy(include_prior_output_feedback=True, ballot_field_chars=32)
    current = council_generation_policy(settings={}, ballot_field_chars=32)
    assert "output_feedback_version" not in legacy
    assert current["output_feedback_version"] == 2
    assert council_generation_policy(**legacy) == legacy
    assert council_generation_policy(**current) == current
    ballot = {"status": "invalid_ballot", "completion_issue": "ballot_length_limit"}
    assert _previous_output_feedback(ballot, 1, ballot_field_chars=32) is None
    assert _previous_output_feedback(ballot, 1, version=2, ballot_field_chars=32)["issue"] == "ballot_length_limit"


@pytest.mark.parametrize(("pinned", "with_requests", "numbered", "required", "strict"), [
    (True, False, True, True, True),
    (False, False, True, True, False),
    (True, True, True, True, False),
    (True, False, True, False, False),
    (True, False, False, True, False),
])
def test_strict_native_ballot_requires_a_pinned_numbered_schema(pinned, with_requests, numbered, required, strict):
    fmt = _ballot_response_format(
        ["Ship"], ["page"], with_requests=with_requests, can_assess=False,
        line_citations=numbered, require_citations=required, require_quote_citation_array=True,
        strict_numbered_ballots=pinned,
    )["json_schema"]
    assert fmt["strict"] is strict
    if strict:
        assert "citations" in fmt["schema"]["required"]
        item = fmt["schema"]["properties"]["citations"]["items"]
        assert set(item["required"]) == set(item["properties"]) == {"field", "entry_id", "line"}


@pytest.mark.parametrize(("fit", "limit", "reasoning"), [
    (None, 4096, 0),
    (None, 16384, 1384),
    ("proportional", 4096, 878),
])
def test_council_fits_separate_allowances_to_the_model_cap(fit, limit, reasoning):
    generation = {"max_output_tokens": 19096, "reasoning": "separate", "reasoning_tokens": 4096,
                  "answer_token_allowance": 15000}
    card = SimpleNamespace(context=SimpleNamespace(max_output_tokens=limit))
    assert _fit_model_generation(generation, card, council_generation_policy()) == generation
    policy = council_generation_policy(settings={}, output_budget_fit=fit)
    assert council_generation_policy(**policy) == policy
    assert _fit_model_generation(generation, card, policy) == {
        "max_output_tokens": limit, "reasoning": "separate", "reasoning_tokens": reasoning,
        "answer_token_allowance": limit - reasoning, "model_output_limit": limit,
    }
    legacy = council_generation_policy(fit_model_output=True)
    assert "output_budget_fit" not in legacy
    assert _fit_model_generation(generation, card, legacy)["reasoning_tokens"] == 4096 * limit // 19096


def test_private_memo_reports_citation_rejection_without_model_supplied_data():
    pytest.importorskip("semantiscan.indexing.passages")
    citation = {"field": "rationale", "entry_id": "unknown-source", "quote": "quoted secret"}
    vote = {"seat": "reviewer", **_vote_with_citations("word", [citation])}
    private = _voter(vote, {}, {}, {}, {}, None, shareable=False)
    assert format_citation_rejection(private) == "Citation 1 rejected. Use an entry ID from the supplied passages."
    assert "quoted secret" not in json.dumps(private) and "unknown-source" not in json.dumps(private)
    assert "citation_rejection" not in _voter(vote, {}, {}, {}, {}, None, shareable=True)


@pytest.mark.parametrize("line_citations", [False, True])
@pytest.mark.parametrize(("packet_sha", "grants", "status", "expected"), [
    ("pinned", ["page"], "returned", True),
    ("changed", ["page"], "returned", False),
    ("pinned", ["other"], "returned", False),
    ("pinned", ["page"], "unconfirmed", False),
])
def test_previous_citation_feedback_requires_the_same_delivered_evidence(
    packet_sha, grants, status, expected, line_citations,
):
    packet = {"sha256": "pinned", "seats": {"reviewer": ["page"]}}
    record = {
        "seat": "reviewer", "status": "invalid_ballot", "completion_issue": "citation_required",
        "source_delivery": {"status": status, "packet_sha256": packet_sha, "entries": grants},
    }
    feedback = _previous_citation_feedback(record, packet, 1, line_citations=line_citations, version=2)
    if expected:
        assert feedback["round"] == 1 and feedback["issue"] == "citation_required"
        instruction = feedback["instruction"]
        assert 'top-level "citations" array' in instruction and '"field" to "rationale"' in instruction
        assert '"entry_id"' in instruction
        assert ('"line"' if line_citations else '"quote"') in instruction
        assert ('"quote"' if line_citations else '"line"') not in instruction
        legacy = _previous_citation_feedback(record, packet, 1, line_citations=line_citations)
        assert legacy["instruction"] == "Include a verified rationale citation from the supplied passages for a vote."
    else:
        assert feedback is None


@pytest.mark.parametrize("finish,issue", [(None, "invalid_ballot_format"), ("length", "output_limit")])
def test_ballot_format_has_a_diagnostic_but_keeps_provider_limit_precedence(finish, issue):
    vote = _vote({"status": "returned", "response": '{"choice":', "finish_reason": finish}, ["Ship"])
    assert vote["status"] == "invalid_ballot" and vote["completion_issue"] == issue


@pytest.mark.parametrize("extra,status", [
    ({"citations": []}, "voted"),
    ({"citations": None}, "invalid_ballot"),
    ({"citations": [{"entry_id": "ungranted", "quote": "invented"}]}, "invalid_ballot"),
    ({"citations": [], "unrecognized": []}, "invalid_ballot"),
])
def test_ballot_with_no_source_grant_accepts_only_an_empty_optional_citations_array(extra, status):
    ballot = {"choice": "Ship", "rationale": "Read the patch.", "strongest_objection": "No integration test.",
              "verification": "Run the import suite."}
    response = json.dumps({**ballot, **extra})
    vote = _vote({"status": "returned", "response": response}, ["Ship"])
    assert vote["status"] == status and vote["response"] == response
    if status == "voted":
        assert vote["ballot"] == ballot and "source_citations" not in vote
        assert _vote({"status": "returned", "response": response}, ["Ship"], {}, require_citations=True)[
            "completion_issue"
        ] == "citation_required"
