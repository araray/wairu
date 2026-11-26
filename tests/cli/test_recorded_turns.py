"""Inspect a turn after host exit without opening a provider or crossing workspace scope."""

import asyncio
import json

from typer.testing import CliRunner

from wairu.cli.main import app
from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn
from wairu.sessions.journal import default_journal
from wairu.sessions.mutation_preview import MutationPreview


def test_offline_inspection_cursor_scope_and_closed_output(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cli = CliRunner()
    assert json.loads(cli.invoke(app, ["turn", "list"]).stdout) == []
    assert not default_journal().path.exists()
    turn = CodingReceipts(default_journal(), str(tmp_path))
    payload = {
        "session_id": f"headless-{turn.id}",
        "turn_id": turn.id,
        "response": "Verified.",
        "tokens_used": 9,
        "tool_calls": [],
    }
    with turn.coordinate():
        asyncio.run(
            turn.add(
                "turn.opened",
                "",
                version=1,
                prompt="private question",
                attachments=None,
                binding="a",
            )
        )
        asyncio.run(turn.add("turn.closed", "", **payload))
    metadata = cli.invoke(app, ["turn", "show", turn.id])
    assert json.loads(metadata.stdout)["closed"] and "private question" not in metadata.stdout
    usage = cli.invoke(app, ["turn", "usage", turn.id, "--json"])
    assert usage.exit_code == 0, usage.output
    report = json.loads(usage.stdout)
    assert report["turn_id"] == turn.id and report["through_seq"] == 2
    assert report["model_requests"] == {} and report["steps"] == []
    assert "pending_reply" not in report and "private question" not in usage.stdout
    human_usage = cli.invoke(app, ["turn", "usage", turn.id])
    assert human_usage.exit_code == 0
    assert f"Recorded turn: {turn.id}" in human_usage.stdout
    rows = json.loads(cli.invoke(app, ["turn", "show", turn.id, "--events"]).stdout)
    assert rows[0]["body"]["prompt"] == "private question" and rows[-1]["body"] == payload
    replay = cli.invoke(app, ["--resume-turn", turn.id, "--output-format", "json"])
    assert replay.exit_code == 0 and json.loads(replay.stdout) == payload
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert cli.invoke(app, ["turn", "show", turn.id]).exit_code != 0
    assert cli.invoke(app, ["turn", "usage", turn.id]).exit_code != 0
    assert json.loads(cli.invoke(app, ["turn", "list"]).stdout) == []


async def test_durable_approval_does_not_authorize_a_changed_preview(tmp_path):
    import pytest

    from wairu.sessions.journal import SessionJournal

    turn = CodingReceipts(SessionJournal(tmp_path), str(tmp_path))
    await turn.add("turn.opened", "", version=1, binding="a", prompt="edit", attachments=None)
    accepted = MutationPreview(path="/example", revision="first", proposed_revision="second")
    await turn.approval("candidate", True, accepted)
    resumed = CodingReceipts(turn.journal, turn.workspace, turn.id)
    resumed.load()
    await resumed.approval("candidate", True, accepted)
    assert resumed.tail == 2
    with pytest.raises(UnsettledTurn, match="approval decision changed"):
        await resumed.approval("candidate", False, accepted)
    with pytest.raises(UnsettledTurn) as stale:
        await resumed.approval("candidate", True, MutationPreview(path="/different"))
    assert stale.value.state == "approval_changed"
    assert resumed.tail == 2
