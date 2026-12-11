from copy import deepcopy

import pytest

from wairu.sessions.council_decision import STABLE_ROUND_STOP, stable_round_evidence, terminal_seal


@pytest.fixture
def split_round():
    seats = [
        {"seat": name, "status": "voted", "resolved": f"deepseek:{name}",
         "ballot": {"choice": option, "rationale": "The cited receipt supports my position.",
                    "strongest_objection": "The rollout remains risky.", "verification": "Check the build."},
         "source_citations": [{"field": "rationale", "entry_id": "policy", "start": 3, "end": 4,
                               "quote_sha256": "a" * 64}]}
        for name, option in (("release", "ship"), ("operations", "wait"))
    ]
    return {"question": "Ship?", "options": ["ship", "wait"], "recommendation": None, "status": "unresolved",
            "brief_revision": 1, "seats": seats, "source_packet_sha256": "b" * 64}


def test_stable_split_remains_unresolved_and_seal_rejects_a_changed_vote(split_round):
    later = deepcopy(split_round)
    later["seats"].reverse()
    later["seats"][0]["ballot"]["rationale"] = "The same lines support my vote."
    proof = stable_round_evidence([split_round, later], 2)
    assert proof and proof["round_count"] == 2
    assert stable_round_evidence([split_round], 2) is None
    assert stable_round_evidence([split_round, later], 0) is None
    seal = {"round": 2, "decision": {**later, "stop_reason": STABLE_ROUND_STOP, "round_stability": proof}}
    assert terminal_seal(seal, 5) and seal["decision"]["recommendation"] is None
    seal["decision"]["seats"][0]["ballot"]["choice"] = "ship"
    with pytest.raises(ValueError, match="stability stop"):
        terminal_seal(seal, 5)


@pytest.mark.parametrize("change", ["choice", "objection", "verification", "citation", "source", "route", "brief"])
def test_changed_decision_or_evidence_restarts_stability_window(split_round, change):
    later = deepcopy(split_round)
    seat = later["seats"][0]
    if change == "choice":
        seat["ballot"]["choice"] = "wait"
    elif change == "objection":
        seat["ballot"]["strongest_objection"] = "Rollback is unavailable."
    elif change == "verification":
        seat["ballot"]["verification"] = "Verify the release signature."
    elif change == "citation":
        seat["source_citations"][0]["end"] += 1
    elif change == "source":
        later["source_packet_sha256"] = "c" * 64
    elif change == "route":
        seat["resolved"] = "openrouter:reviewer"
    else:
        later["brief_revision"] += 1
    assert stable_round_evidence([split_round, later], 2) is None
    assert stable_round_evidence([split_round, later, later], 2)


def test_failed_ballots_or_open_evidence_requests_cannot_stop_rounds(split_round):
    stopped = deepcopy(split_round)
    stopped["seats"][0]["status"] = "failed"
    assert stable_round_evidence([stopped, stopped], 2) is None
    split_round["seats"][0]["evidence_requests"] = [{"kind": "test"}]
    assert stable_round_evidence([split_round, split_round], 2) is None
