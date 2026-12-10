import copy

import pytest

from tests.unit.test_dialogue_lookup import _turn
from wairu.sessions.council_consultation import require_consultation_packet
from wairu.sessions.council_dialogue import freeze_dialogue_sources
from wairu.sessions.journal import SessionJournal, contract_digest


def test_dialogue_grant_checks_scope_seat_credentials_and_the_frozen_bytes(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path)
    workspace, parent = "/checkout", "owner"
    selected = _turn(journal, workspace, parent, "What did we pick?", "Choose the λ option.")
    other = _turn(journal, workspace, "other", "Separate conversation", "Keep private.")
    foreign = _turn(journal, "/other", parent, "Separate project", "Keep private.")
    pending = _turn(journal, workspace, parent, "A message still in progress")
    secret = "CredentialFixtureUnavailableToCouncil"
    monkeypatch.setenv("COUNCIL_DIALOGUE_FIXTURE_TOKEN", secret)
    protected = _turn(journal, workspace, parent, "Private settings", f"The opaque value is {secret}.")
    seats = ["reader", "observer"]

    for turn in (other, foreign, pending):
        with pytest.raises(ValueError, match="settled exchange from this conversation and workspace"):
            freeze_dialogue_sources(journal, workspace, parent, [f"reader={turn}@2"], seats, 4096)
    with pytest.raises(ValueError, match="recognized credential"):
        freeze_dialogue_sources(journal, workspace, parent, [f"reader={protected}@2"], seats, 4096)
    with pytest.raises(ValueError, match="unknown Council seat"):
        freeze_dialogue_sources(journal, workspace, parent, [f"stranger={selected}@2"], seats, 4096)
    with pytest.raises(ValueError, match="byte allowance"):
        freeze_dialogue_sources(journal, workspace, parent, [f"reader={selected}@2"], seats, 12)

    packet = freeze_dialogue_sources(journal, workspace, parent, [f"reader={selected}@2"], seats, 4096)
    assert len(packet["order"]) == 1 and packet["seats"]["observer"] == []
    require_consultation_packet(packet, packet["sha256"], seats, conversation=parent)
    with pytest.raises(ValueError, match="different private Council conversation"):
        require_consultation_packet(packet, packet["sha256"], seats, conversation="other")

    changed = copy.deepcopy(packet)
    changed["entries"][changed["order"][0]]["text"] += " More text."
    changed["sha256"] = contract_digest({key: value for key, value in changed.items() if key != "sha256"})
    with pytest.raises(ValueError, match="differs from the admitted passage"):
        require_consultation_packet(changed, changed["sha256"], seats, conversation=parent)
