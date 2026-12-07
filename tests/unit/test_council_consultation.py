from types import SimpleNamespace

import pytest

from wairu.sessions.council import Seat, _seat_generation
from wairu.sessions.council_consultation import (
    bounded_findings,
    consultation_contract,
    parse_findings,
    validate_findings,
)
from wairu.sessions.council_sources import _file_entry, passage_type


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
