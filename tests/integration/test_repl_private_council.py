"""Reopen an undecided private Council approval in a real Lite terminal."""

import json
import sys
from pathlib import Path

import pytest

import wairu
from benchmarks import replacement as fixture
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger


@pytest.mark.parametrize(("approve", "legacy"), [(False, False), (True, False), (True, True)],
                         ids=["deny", "allow", "legacy-allow"])
def test_cold_lite_terminal_reopens_private_council_approval(tmp_path, monkeypatch, approve, legacy):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = Script()
    seats = ["council-analyst", "council-auditor"]
    prompt = "Ask the private Council to choose a recovery journal format."
    question = "Which format can tolerate an interrupted write?"
    arguments = {"question": question, "options": ["SQLite", "JSON"]}
    seat_returns = []
    parent_feedback = []

    def answer(body):
        messages = body["messages"]
        if body["model"] in seats:
            assert approve and question in json.dumps(messages) and prompt not in json.dumps(messages)
            seat_returns.append(body["model"])
            return json.dumps({"choice": "SQLite", "rationale": "Use atomic commits.",
                               "strongest_objection": "A storage dependency.", "verification": "Test rollback."})
        if feedback := fixture.native_feedback(messages, "journal-advice"):
            parent_feedback.append(feedback[-1][1])
            if "No live Council consultation" in parent_feedback[-1]:
                return "LOST_COUNCIL_APPROVAL"
            if approve:
                assert "Use atomic commits." in parent_feedback[-1]
                return "RECOVERED_COUNCIL_RESULT"
            assert "Keep this change local" in parent_feedback[-1]
            return "RECOVERED_COUNCIL_DENIAL"
        assert messages[-1]["content"] == prompt
        return "journal-advice", "agent_council", arguments

    provider.answer = answer
    with fixture.serve(provider) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        profile = Path(flags[1])
        cards = tmp_path / "cards"
        (cards / "deepseek").mkdir(parents=True)
        for model in seats:
            (cards / "deepseek" / f"{model}.json").write_text(json.dumps({
                "provider": "deepseek", "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        with profile.open("a") as stream:
            stream.write(f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
                         '\n[wairu.council]\nmax_output_tokens=256\n'
                         '\n[wairu.council.presets.recovery]\nrevision=1\nmax_rounds=1\norder="fixed"\n'
                         f'seats=["analyst=deepseek:{seats[0]}","auditor=deepseek:{seats[1]}"]\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        budget = BudgetLedger(journal, str(workspace)).create(1_000_000, 256)
        entry = [str(Path(sys.executable).with_name("wairu"))]
        command = [*flags[:2], "run", "--engine", "lite",
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL]

        def tty(label, *args):
            launch = entry
            if legacy and label == "original":
                launch = [sys.executable, "-c", """
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

offer = CodingReceipts._offer_approval
async def use_legacy_review(self, call, *args, **kwargs):
    if call['name'] == 'agent_council':
        kwargs.pop('review_arguments', None)
    return await offer(self, call, *args, **kwargs)

CodingReceipts._offer_approval = use_legacy_review
main()
"""]
            return Peer([*launch, *command, *args], env, workspace, 95, tmp_path / f"{label}.log")

        with tty("original", "--session", "owner", "--record-turns") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/council tool on recovery --budget {budget}\r".encode())
            peer.terminal(b"Private Council tool enabled")
            peer.send((prompt + "\r").encode())
            peer.terminal(b"/allow 1")
            peer.kill()
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"], parent="owner")
        turn.load()
        [request] = list(turn.pending_approval_requests())
        assert request["tool"] == "agent_council" and not turn.effects
        assert not journal.streams(str(workspace), "council") and len(provider.requests) == 1

        with tty("reopened", "--resume-turn", turn.id) as peer:
            assert peer.terminal(b"/allow 1", b"LOST_COUNCIL_APPROVAL", b"HTTP 400") == b"/allow 1"
            assert ("review_arguments" in request) is not legacy
            if not legacy:
                assert request["review_arguments"]["budget"] == budget
                assert request["review_arguments"]["question"] == question
            assert len(provider.requests) == 1 and not journal.streams(str(workspace), "council")
            peer.send(b"/allow 1\r" if approve else b"/deny 1 Keep this change local\r")
            if approve:
                peer.terminal("agent_council · running".encode())
            peer.terminal(b"RECOVERED_COUNCIL_RESULT" if approve else b"RECOVERED_COUNCIL_DENIAL")
            peer.terminal(b"tokens: in")

        turn.load()
        [approval] = turn.approvals.values()
        assert approval["approved"] is approve and approval["request_id"] == request["request_id"]
        assert len(turn.requests) == 1 and len(parent_feedback) == 1 and not provider.failures
        councils = journal.streams(str(workspace), "council")
        if approve:
            [effect] = turn.effects.values()
            [council] = councils
            assert council["id"] == effect["proof"]["private_council"]["child"]
            assert sorted(seat_returns) == sorted(seats)
            sent = len(provider.requests)
            with tty("settled", "--resume-turn", turn.id) as peer:
                peer.terminal(b"RECOVERED_COUNCIL_RESULT")
            assert len(provider.requests) == sent and journal.streams(str(workspace), "council") == councils
        else:
            assert not (turn.effects or councils or seat_returns)
