import copy
import json

import pytest
from typer.testing import CliRunner

from tests.unit.test_dialogue_lookup import _turn
from wairu.cli.commands.turn import app as turn_app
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


def test_dialogue_range_matches_cli_evidence_and_pins_original_coordinates(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    workspace, parent = str(tmp_path), "owner"
    turn = _turn(journal, workspace, parent, "Review it.", "Keep λ.\r\nCheck β.\r\n" + "Off-scope. " * 200)
    monkeypatch.chdir(workspace)
    monkeypatch.setattr("wairu.cli.commands.turn.default_journal", lambda: journal)

    cli = CliRunner().invoke(turn_app, ["dialogue", parent, "--turn", turn, "--lines", "5-6"])
    assert cli.exit_code == 0, cli.output
    page = json.loads(cli.stdout)
    assert page["council_source"] == f"{turn}@2:5-6"
    assert page["lines"] == [{"number": 5, "text": "Keep λ."}, {"number": 6, "text": "Check β."}]

    required = ["reader", "observer"]
    packet = freeze_dialogue_sources(
        journal, workspace, parent, ["reader=" + page["council_source"]], required, 1024,
    )
    [entry] = packet["entries"].values()
    assert entry["text"] == "Keep λ.\r\nCheck β.\r\n"
    assert entry["end"] == len(entry["text"].encode("utf-8"))
    assert not packet["seats"]["observer"]
    require_consultation_packet(packet, packet["sha256"], required, conversation=parent)
    entry["dialogue"].update(first_exchange_line=6, last_exchange_line=7)
    packet["sha256"] = contract_digest({key: value for key, value in packet.items() if key != "sha256"})
    with pytest.raises(ValueError, match="differs from the admitted passage"):
        require_consultation_packet(packet, packet["sha256"], required, conversation=parent)

    for bounds in ("0-1", "5-4", "5-30"):
        with pytest.raises(ValueError, match="dialogue .*range"):
            freeze_dialogue_sources(journal, workspace, parent, [f"reader={turn}@2:{bounds}"], required, 1024)

    secret = "CredentialFixtureUnavailableInDialogueRanges"
    monkeypatch.setenv("COUNCIL_DIALOGUE_FIXTURE_TOKEN", secret)
    private_turn = _turn(journal, workspace, parent, "Private settings", f"Safe line.\n{secret}")
    with pytest.raises(ValueError, match="recognized credential"):
        freeze_dialogue_sources(journal, workspace, parent, [f"reader={private_turn}@2:5-5"], required, 1024)
