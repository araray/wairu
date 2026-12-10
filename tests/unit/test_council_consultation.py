import json
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from wairu.sessions.council import Seat, _record_findings, _seat_generation, council_generation_policy
from wairu.sessions.council_consultation import (
    SOURCE_COVERAGE_V1,
    bounded_findings,
    consultation_contract,
    consultation_source_coverage,
    findings_response_format,
    parse_findings,
    require_consultation_packet,
    retain_verified_findings,
    scoped_prior_findings,
    validate_findings,
    valid_consultation,
)
from wairu.sessions.council_sources import GIT_SCHEMA, _file_entry, passage_type
from wairu.sessions.journal import contract_digest


def finding(deliverable, brief_quote="an acknowledgment is missing"):
    return {"deliverable": deliverable, "finding": "Effects could finish before the receipt commits.",
            "uncertainty": "The database transaction is unknown.", "objection": "The consumer may have timed out.",
            "verification": "Compare the effect and receipt timestamps.", "brief_quote": brief_quote}


def test_consultation_quotes_must_come_from_the_brief():
    contract = consultation_contract(["Cause", "Check"], 128, 2)
    rows = [finding("Cause"), finding("Check", "the database is offline")]
    with pytest.raises(ValueError, match="literally"):
        validate_findings(rows, contract, "What could explain why an acknowledgment is missing?")
    with pytest.raises(ValueError, match="exactly once"):
        validate_findings([rows[0], rows[0]], contract, "What if an acknowledgment is missing?")


def test_bounded_findings_admit_one_from_each_seat_before_more_deliverables():
    contract = consultation_contract(["Cause", "Check"], 128, 2)
    rows = [finding("Cause"), finding("Check")]
    seats = [{"seat": "maintainer", "status": "consulted", "findings": rows},
             {"seat": "witness", "status": "timed_out"},
             {"seat": "reviewer", "status": "consulted", "findings": rows}]
    result = bounded_findings(seats, contract)
    assert [(row["seat"], row["deliverable"]) for row in result] == [("maintainer", "Cause"), ("reviewer", "Cause")]


def test_consultation_rejects_ungranted_lines_and_changed_citations():
    pytest.importorskip("semantiscan")
    source = _file_entry(passage_type()("recover.txt", "a" * 40, 0, 11, "check\npass\n"))
    entry = source["entry_id"]
    contract = consultation_contract(["Check"], 128, 2, "a" * 64)
    question = "What if an acknowledgment is missing?"
    value = {key: text for key, text in finding("Check").items() if key != "deliverable"}
    payload = {"findings": {"Check": {**value, "source_citation": {"entry_id": entry, "line": 2}}}}
    [row] = parse_findings(payload, contract, question, {entry: source})
    assert row["source_citation"]["start"] == 6
    with pytest.raises(ValueError, match="unavailable source passage"):
        parse_findings(payload, contract, question, {})
    forged = {**row, "source_citation": {**row["source_citation"], "start": 0}}
    with pytest.raises(ValueError, match="differs from the admitted source line"):
        validate_findings([forged], contract, question, {entry: source})


def test_structured_findings_can_limit_citations_to_admitted_passage_rows():
    contract = consultation_contract(["Check"], 128, 2, "a" * 64)
    entries = {"first": {"text": "first\n   \nthird"}, "second": {"text": "\nsecond"}, "blank": {"text": " "}}
    finding_fields = {key: text for key, text in finding("Check").items() if key != "deliverable"}
    schema = findings_response_format(contract, entries, constrain_lines=True)["json_schema"]["schema"]
    check = Draft202012Validator(schema)

    def matches(citation):
        return check.is_valid({"findings": {"Check": {**finding_fields, "source_citation": citation}}})

    assert matches(None)
    for entry, line, valid in (
        ("first", 3, True), ("second", 2, True), ("first", 2, False), ("second", 3, False),
        ("blank", 1, False), ("first", 195, False), ("foreign", 1, False), ("first", True, False),
    ):
        assert matches({"entry_id": entry, "line": line}) is valid

    legacy = council_generation_policy(structured_ballots=True)
    assert "constrain_finding_lines" not in legacy
    enabled = council_generation_policy(structured_ballots=True, settings={"constrain_finding_lines": True})
    assert enabled["constrain_finding_lines"] and council_generation_policy(**enabled) == enabled
    assert "constrain_finding_lines" not in council_generation_policy(constrain_finding_lines=True)


def test_required_findings_reject_uncited_replies_with_or_without_provider_schema():
    pytest.importorskip("semantiscan")
    source = _file_entry(passage_type()("recover.txt", "a" * 40, 0, 12, "check\n\npass\n"))
    entry = source["entry_id"]
    entries = {entry: source}
    optional = consultation_contract(["Check"], 128, 2, "a" * 64)
    required = consultation_contract(["Check"], 128, 2, "a" * 64, require_source_citations=True)
    assert valid_consultation(required)
    assert not valid_consultation({**required, "source_sha256": None})
    check = Draft202012Validator(findings_response_format(required, entries)["json_schema"]["schema"])
    question = "What if an acknowledgment is missing?"
    row = finding("Check")
    del row["deliverable"]
    payload = {"findings": {"Check": row}}

    for citation in ({}, {"source_citation": None}):
        payload["findings"]["Check"] = {**row, **citation}
        assert not check.is_valid(payload)
        record = _record_findings({"status": "returned", "response": json.dumps(payload)}, required, question, entries)
        assert record["status"] == "invalid_findings" and record["completion_issue"] == "finding_citation_required"
    assert parse_findings(payload, optional, question, entries)[0]["source_citation"] is None

    for line in (2, 3):
        payload["findings"]["Check"]["source_citation"] = {"entry_id": entry, "line": line}
        assert check.is_valid(payload) is (line == 3)
    [verified] = parse_findings(payload, required, question, entries)
    assert verified["source_citation"]["line"] == 3
    with pytest.raises(ValueError, match="verified citation"):
        validate_findings([{**verified, "source_citation": None}], required, question, entries)

    response = json.dumps(payload)
    repaired = _record_findings(
        {"status": "returned", "response": response + "}"}, required, question, entries, repair_trailing_brace=True,
    )
    assert repaired["response"] == response + "}"
    assert repaired["findings"] == [verified] and repaired["finding_format_correction"] == "single_trailing_brace"
    for trailing, repair in (("}", False), ("}}", True), ("{}", True), ("} more text", True)):
        rejected = _record_findings(
            {"status": "returned", "response": response + trailing}, required, question, entries,
            repair_trailing_brace=repair,
        )
        assert rejected["status"] == "invalid_findings" and "finding_format_correction" not in rejected


def test_required_consultation_needs_a_nonblank_grant_for_every_seat():
    packet = {"schema": GIT_SCHEMA, "commit": "a" * 40, "order": ["useful", "blank"],
              "entries": {"useful": {"text": "useful", "first_line": 7, "last_line": 7},
                          "blank": {"text": " ", "first_line": 1, "last_line": 1}},
              "seats": {"lead": ["useful"], "reviewer": ["blank"]}}
    digest = contract_digest(packet)
    require_consultation_packet({**packet, "sha256": digest}, digest)
    with pytest.raises(ValueError, match="citable source line for seat reviewer"):
        require_consultation_packet({**packet, "sha256": digest}, digest, require_source_citations=True)


def test_structured_findings_can_limit_quotes_to_the_admitted_question():
    contract = consultation_contract(["Check"], 24, 2)
    question = "  Verify checksum drift. Reopen the index.\nThis line is too long for the quote field.\n"
    schema = findings_response_format(contract, question=question)["json_schema"]["schema"]
    properties = schema["properties"]["findings"]["properties"]["Check"]["properties"]
    assert properties["brief_quote"]["enum"] == ["", "Verify checksum drift.", "Reopen the index."]
    legacy = findings_response_format(contract)["json_schema"]["schema"]["properties"]["findings"]
    assert "enum" not in legacy["properties"]["Check"]["properties"]["brief_quote"]
    check = Draft202012Validator(schema)
    fields = {key: "Observed" for key in ("finding", "uncertainty", "objection", "verification")}
    for quote, valid in (("", True), ("Reopen the index.", True), ("index", False), ("computed_hash", False)):
        assert check.is_valid({"findings": {"Check": {**fields, "brief_quote": quote}}}) is valid
    enabled = council_generation_policy(structured_ballots=True, settings={"constrain_question_quotes": True})
    assert enabled["constrain_question_quotes"] and council_generation_policy(**enabled) == enabled
    assert "constrain_question_quotes" not in council_generation_policy(structured_ballots=True)


def test_consultation_preserves_earlier_citations_without_overstating_final_delivery():
    pytest.importorskip("semantiscan")
    first = _file_entry(passage_type()("recover.txt", "a" * 40, 0, 6, "check\n"))
    second = _file_entry(passage_type()("recover.txt", "a" * 40, 6, 11, "pass\n"))
    packet = {"schema": GIT_SCHEMA, "commit": "b" * 40, "entries": {row["entry_id"]: row for row in (first, second)}}
    first_id, second_id = packet["entries"]
    packet.update(order=[first_id, second_id], seats={"Analyst": [first_id], "Verifier": [second_id], "Observer": []})
    contract = consultation_contract(["Check"], 128, 2, "c" * 64)
    question = "What if an acknowledgment is missing?"
    value = {key: text for key, text in finding("Check").items() if key != "deliverable"}
    cited = parse_findings({"findings": {"Check": {**value, "source_citation": {"entry_id": first_id, "line": 1}}}},
                           contract, question, {first_id: first})
    uncited = parse_findings({"findings": {"Check": {**value, "source_citation": None}}}, contract, question)
    rounds = [{"seats": [{"seat": "Analyst", "status": "consulted", "findings": cited,
                         "source_delivery": {"status": "returned"}}]}]
    final = [{"seat": "Analyst", "status": "timed_out", "source_delivery": {"status": "unconfirmed"}},
             {"seat": "Verifier", "status": "consulted", "findings": uncited, "source_delivery": {"status": "returned"}},
             {"seat": "Observer", "status": "budget_denied", "source_delivery": {"status": "denied"}}]
    rounds.append({"seats": final})
    result = consultation_source_coverage(final, rounds, contract, packet)
    assert [(row["seat"], row["round"]) for row in result["role_findings"]] == [("Analyst", 1), ("Verifier", 2)]
    assert result["role_findings"][0]["source_citation"]["range_id"] == 1
    assert result["role_findings"][1]["source_citation"] is None
    assert [row["evidence_status"] for row in result["role_findings"]] == ["verified_citation", "uncited"]
    assert [(row["seat"], row["final_source_delivery"], row["last_source_return_round"]) for row in result["seat_outcomes"]] == [
        ("Analyst", "unconfirmed", 1), ("Verifier", "returned", 2), ("Observer", "no_grant", None),
    ]
    assert result["source_coverage"]["ranges"][1] == {"range_id": 2, "path": "recover.txt", "start": 6, "end": 11}
    reverse = [final[1], final[0], final[2]]
    constrained = consultation_source_coverage(reverse, [rounds[0], {"seats": reverse}], contract | {"max_findings": 1}, packet)
    [selected] = constrained["role_findings"]
    assert (selected["seat"], selected["round"], selected["evidence_status"]) == ("Analyst", 1, "verified_citation")
    assert constrained["finding_coverage"] == {
        "verified_citations_returned": 1, "verified_citations_omitted": 0,
        "cited_ranges_returned": 1, "cited_ranges_omitted": 0,
        "uncited_findings_returned": 0, "uncited_findings_omitted": 1,
    }
    legacy = consultation_source_coverage(
        reverse, [rounds[0], {"seats": reverse}], contract | {"max_findings": 1}, packet,
        projection=SOURCE_COVERAGE_V1,
    )
    [selected] = legacy["role_findings"]
    assert (selected["seat"], selected["round"], selected["evidence_status"]) == ("Verifier", 2, "uncited")
    assert "finding_coverage" not in legacy
    assert not consultation_source_coverage(final, rounds, contract | {"max_findings": 0}, packet)["role_findings"]
    assert not consultation_source_coverage([], rounds[:1], contract, packet)["role_findings"]

    second_finding = parse_findings(
        {"findings": {"Check": {**value, "source_citation": {"entry_id": second_id, "line": 1}}}},
        contract, question, {second_id: second},
    )
    shared_packet = {**packet, "seats": {**packet["seats"], "Auditor": [first_id]}}
    candidates = [
        {"seat": "Analyst", "status": "consulted", "findings": cited},
        {"seat": "Auditor", "status": "consulted", "findings": cited},
        {"seat": "Verifier", "status": "consulted", "findings": second_finding},
    ]
    diverse = consultation_source_coverage(candidates, [{"seats": candidates}], contract, shared_packet)
    assert [(row["seat"], row["source_citation"]["range_id"]) for row in diverse["role_findings"]] == [
        ("Analyst", 1), ("Verifier", 2),
    ]
    assert diverse["finding_coverage"]["verified_citations_omitted"] == 1


def test_parent_evidence_keeps_exact_bytes_and_prefers_cited_line_when_space_is_tight():
    pytest.importorskip("semantiscan")
    text = "before\r\n  écrit()\r\nother line\r\n"
    source = _file_entry(passage_type()("writer.py", "a" * 40, 70, 70 + len(text.encode()), text))
    source.update(first_line=20, last_line=22)
    entry_id = source["entry_id"]
    entries = {entry_id: source}
    names = ["analyst", "peer", "verifier"]
    packet = {"schema": GIT_SCHEMA, "commit": "a" * 40, "entries": entries, "order": [entry_id],
              "seats": dict.fromkeys(names, [entry_id])}
    contract = consultation_contract(["Check"], 128, 3, "b" * 64)
    question = "What if an acknowledgment is missing?"
    value = {key: item for key, item in finding("Check").items() if key != "deliverable"}
    seats = [
        {"seat": name, "status": "consulted", "findings": parse_findings(
            {"findings": {"Check": {**value, "source_citation": {"entry_id": entry_id, "line": line}}}},
            contract, question, entries,
        )}
        for name, line in zip(names, (2, 2, 3), strict=True)
    ]
    rounds = [{"seats": seats}]
    narrow = consultation_source_coverage(
        seats, rounds, contract, packet, parent_evidence_bytes=len("  écrit()".encode()),
        parent_evidence_context_lines=1,
    )
    data = narrow["source_coverage"]["parent_evidence"]
    [excerpt] = data["excerpts"]
    assert data["omitted_citations"] == 1 and data["text_bytes"] == len(excerpt["text"].encode())
    assert excerpt["text"] == "  écrit()" and excerpt["first_file_line"] == 21
    assert [row["source_citation"].get("evidence_id") for row in narrow["role_findings"]] == [1, 1, None]
    assert text.encode()[excerpt["start"] - 70:excerpt["end"] - 70] == excerpt["text"].encode()
    broad = consultation_source_coverage(
        seats, rounds, contract, packet, parent_evidence_bytes=128, parent_evidence_context_lines=1,
    )
    [window, _] = broad["source_coverage"]["parent_evidence"]["excerpts"]
    assert window["first_file_line"] == 20 and window["last_excerpt_line"] == 3
    assert window["text"] == text.removesuffix("\r\n")


def test_retained_consultation_findings_follow_source_scope_and_owner_audience():
    contract = consultation_contract(["Check"], 128, 2, "a" * 64, retain_verified_findings=True)
    alpha = {**finding("Check"), "source_citation": {"entry_id": "alpha"}}
    beta = {**finding("Check"), "source_citation": {"entry_id": "beta"}}
    revised = {**beta, "finding": "Use the updated verification step."}
    owner_only = {**alpha, "finding": "Private lesson."}
    grants = {"analyst": ["alpha"], "reviewer": ["beta"], "trained": ["alpha"]}
    initial = [
        {"seat": "analyst", "status": "consulted", "findings": [alpha]},
        {"seat": "reviewer", "status": "consulted", "findings": [beta]},
        {"seat": "trained", "status": "consulted", "findings": [owner_only], "findings_audience": "owner"},
    ]
    retained = {}
    retain_verified_findings(retained, initial, 1)
    current = [
        {"seat": "analyst", "status": "invalid_findings"},
        {"seat": "reviewer", "status": "consulted", "findings": [revised]},
        initial[2],
    ]
    retain_verified_findings(retained, current, 2)
    assert set(retained) == {("analyst", "Check"), ("reviewer", "Check")}
    [recall] = scoped_prior_findings(current, retained, 2, contract, grants, ["alpha"])
    assert recall == {**alpha, "seat": "analyst", "round": 1}
    assert not scoped_prior_findings(current, retained, 2, contract, grants, [])
    assert scoped_prior_findings(current, retained, 2, contract, grants, ["alpha", "beta"]) == [
        {**alpha, "seat": "analyst", "round": 1},
        {**revised, "seat": "reviewer", "round": 2},
    ]


@pytest.mark.parametrize(("workspace_limit", "answer", "thinking"), [(None, 1500, 800), (1700, 1500, 200),
                                                                      (1500, 1500, 0), (900, 900, 0)])
def test_workspace_cap_preserves_the_council_answer_reserve(workspace_limit, answer, thinking):
    route = SimpleNamespace(get_supported_parameters=lambda model: {"thinking_token_budget": {}})
    llm = SimpleNamespace(get_provider=lambda name: route)
    policy = {"count_reasoning_tokens": False, "reasoning_tokens": 800}
    generation = _seat_generation(llm, Seat(name="reviewer", provider="fixture", model="reasoner"),
                                  1500, policy, workspace_limit)
    assert generation == {"max_output_tokens": answer + thinking, "reasoning": "separate", "reasoning_tokens": thinking,
                          "answer_token_allowance": answer}
