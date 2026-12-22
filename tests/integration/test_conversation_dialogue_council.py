"""Grant a completed conversation exchange to one private Council seat."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from benchmarks import replacement as fixture
from tests.integration.test_repl_route_picker import Script
from wairu.repl.council_tool import council_tool_command
from wairu.repl.session import REPLSession
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.council_memo import read_council_memo
from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.journal import JournalWriter, default_journal
from wairu.sessions.spending import BudgetLedger


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["live", "reopen", "darwin-to-lite", "excerpt-reopen", "mixed-reopen", "file-read-reopen"])
async def test_private_council_shares_a_settled_exchange_with_the_selected_seat(tmp_path, monkeypatch, capsys, scenario):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    earlier = "Record the rollout choice."
    source_text = "The previous decision used rollout λ-19."
    saved_read = scenario == "file-read-reopen"
    source_file = workspace / "rollout.txt"
    if saved_read:
        source_file.write_text(f"The decision ledger.\n{source_text}\n", encoding="utf-8")
    mixed = scenario == "mixed-reopen" or saved_read
    excerpt = scenario in {"excerpt-reopen", "mixed-reopen"}
    rule_text = "Repository rule R-209 requires a rollback check."
    if mixed:
        fixture.git(workspace, "init", "-q")
        (workspace / "rules.txt").write_text(rule_text + "\n")
        fixture.git(workspace, "add", "rules.txt")
        fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "Save candidate rule")
    excluded = "Unrelated note outside the grant. " * (90 if mixed else 70)
    source_bytes = 2400 if mixed else 1600
    saved_answer = "The file read was recorded." if saved_read else f"{source_text}\n{excluded}" if excerpt else source_text
    prompt = "Ask the Council to check the earlier decision."
    question = "What evidence can be verified about the rollout?"
    provider = Script()
    briefs = []
    result = None
    earlier_engine = "darwin" if scenario == "darwin-to-lite" or saved_read else "lite"

    def answer(body):
        nonlocal result
        messages = body["messages"]
        if feedback := fixture.native_feedback(messages, "consult"):
            result = json.loads(feedback[-1][1])
            assert source_text not in json.dumps(result, ensure_ascii=False)
            return "The Council finished the review."
        last = messages[-1].get("content")
        if "strategic planning agent" in json.dumps(messages):
            return "1. Record the user's prior decision."
        if last == earlier or (earlier_engine == "darwin" and isinstance(last, str)
                               and not last.lstrip().startswith("{") and earlier in last):
            if saved_read and source_text not in json.dumps(messages, ensure_ascii=False):
                return "read-rollout", "read_file_lines", {"path": source_file.name, "limit": 2}
            return f"Final Answer: {saved_answer}" if earlier_engine == "darwin" else saved_answer
        if last == prompt:
            return "consult", "agent_council", {"question": question, "deliverables": ["Check"]}
        brief = json.loads(last)
        passages = brief["source_passages"]
        assert excluded not in json.dumps(brief, ensure_ascii=False)
        citation = None
        if passages:
            origin = "conversation_file" if saved_read else "dialogue"
            [passage] = [row for row in passages if row.get("origin") == origin]
            if mixed:
                [repository] = [row for row in passages if row is not passage]
                assert repository["lines"] == [{"line": 1, "text": rule_text}]
            else:
                assert len(passages) == 1
            [line] = [row["line"] for row in passage["lines"] if row["text"] == source_text]
            proof = passage["file_read" if saved_read else "dialogue"]
            assert passage["untrusted_content"] and "conversation_sha256" not in proof
            if saved_read:
                assert proof["path"] == source_file.name and proof["first_line"] == proof["last_line"] == 2
                assert "The decision ledger." not in json.dumps(brief)
            if excerpt:
                assert (passage["dialogue"]["first_exchange_line"], passage["dialogue"]["last_exchange_line"]) == (5, 5)
                assert passage["lines"] == [{"line": 1, "text": source_text}]
            citation = {"entry_id": passage["entry_id"], "line": line}
        else:
            assert source_text not in json.dumps(brief, ensure_ascii=False)
        assert question in json.dumps(brief)
        briefs.append(passages)
        return json.dumps({"findings": {"Check": {
            "finding": "The source records a prior decision." if citation else "I need the original decision.",
            "uncertainty": "Its current applicability is uncertain.", "objection": "The deployment may have changed.",
            "verification": "Check the current rollout settings.", "brief_quote": "", "source_citation": citation,
        }}})

    provider.answer = answer
    with fixture.serve(provider) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        config = Path(flags[1])
        cards = tmp_path / "cards"
        card = cards / "deepseek" / f"{fixture.MODEL}.json"
        card.parent.mkdir(parents=True)
        card.write_text(json.dumps({
            "provider": "deepseek", "model_id": fixture.MODEL, "model_type": "chat",
            "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
            "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
        }))
        with config.open("a") as file:
            file.write(f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
                       '[agents.reflection]\nmode="on_failure"\n'
                       '[agents.convergence]\nrequire_final_answer=true\n'
                       '[wairu.darwin]\nrepl_record_turns=true\nrepl_history_turns=0\nrepl_read_observation_bytes=4096\n'
                       + ('[wairu.history]\nlookup_bytes=1024\n'
                          f'[wairu.coordination]\ncouncil_tool_source_bytes={source_bytes}\n' if excerpt else '')
                       + '[wairu.council]\nmax_output_tokens=512\nreasoning_tokens=256\n'
                       '[wairu.council.presets.release]\nrevision=1\nmax_rounds=1\norder="fixed"\n'
                       f'seats=["reader=deepseek:{fixture.MODEL}","observer=deepseek:{fixture.MODEL}"]\n')
        source_session = REPLSession(config_path=config, provider="deepseek", model=fixture.MODEL,
                                     engine=earlier_engine, enable_tui=False, record_turns=earlier_engine == "lite")
        await source_session.initialize()
        try:
            await source_session.process_input(earlier)
            journal = default_journal()
            [exchange] = read_dialogue(journal, str(workspace), source_session.session_id, limit=1,
                                       all_native_sessions=True)
            assert exchange["engine"] == earlier_engine
            if earlier_engine == "darwin":
                conversation = source_session.session_id
                await source_session.cleanup()
                source_session = REPLSession(config_path=config, provider="deepseek", model=fixture.MODEL,
                                             session_id=conversation, engine="lite", enable_tui=False, record_turns=True)
                await source_session.initialize()
            budget = BudgetLedger(journal, str(workspace)).create(1_000_000, 256)
            turn, sequence = exchange["turn_id"], exchange["sequence"]
            await source_session.process_input(f"/history read {turn}")
            assert f"Council source · {turn}@{sequence}" in capsys.readouterr().out
            options = ["on", "release", "--budget", budget, "--consultation"]
            if saved_read:
                options.append("--cite-file-read")
                with journal.transaction() as db:
                    read_receipt, = db.execute(
                        "SELECT seq FROM events WHERE stream=? AND kind='darwin.checkpoint' "
                        "AND json_type(body,'$.pending_read_observation')='object'", (turn,),
                    ).fetchone()
                source_file.write_text("The live file changed before the grant.\n", encoding="utf-8")
                selector = f"{turn}#{read_receipt}:2-2"
            else:
                options.append("--cite-dialogue")
                with pytest.raises(ValueError, match="closing sequence"):
                    await council_tool_command(source_session, [*options, f"reader={turn}@{sequence + 1}"])
                selector = f"{turn}@{sequence}"
            if excerpt:
                with pytest.raises(ValueError, match="byte allowance"):
                    await council_tool_command(source_session, [*options, f"reader={selector}"])
                await source_session.process_input(f"/history read {turn} --lines 6-6")
                oversized = capsys.readouterr().out
                assert "display byte allowance" in oversized and "Unrelated note" not in oversized
                await source_session.process_input(f"/history read {turn} --lines 5-5")
                shown = capsys.readouterr().out
                selector += ":5-5"
                assert f"Council source · {selector}" in shown
                assert source_text in shown and "Unrelated note" not in shown
            citations = ["--cite", "reader=rules.txt:1-1"] if mixed else []
            notice = await council_tool_command(source_session, [*options, f"reader={selector}", *citations])
            assert "Conversation evidence pinned" in notice
            approval = source_session._agent_council.review_arguments({"question": question, "deliverables": ["Check"]})
            assert "observer" not in approval["source_grants"]
            [grant] = [row for row in approval["source_grants"]["reader"] if "turn_id" in row]
            assert (grant["turn_id"], grant["closing_sequence"]) == (turn, sequence)
            assert "text" not in grant
            if saved_read:
                assert grant["receipt"] == read_receipt and grant["first_line"] == grant["last_line"] == 2
            if excerpt:
                assert (grant["first_exchange_line"], grant["last_exchange_line"]) == (5, 5)
            prompts = AsyncMock(return_value="y")
            monkeypatch.setattr(source_session._prompt_session, "prompt_async", prompts)
            if saved_read or scenario in {"reopen", "excerpt-reopen", "mixed-reopen"}:
                class Interrupted(BaseException):
                    pass

                append = JournalWriter.record

                async def stop_before_child(self, command, kind, body, **kwargs):
                    if kind == "council.opened":
                        raise Interrupted()
                    return await append(self, command, kind, body, **kwargs)

                with monkeypatch.context() as crash:
                    crash.setattr(JournalWriter, "record", stop_before_child)
                    with pytest.raises(Interrupted):
                        await source_session.process_input(prompt)
                assert not briefs
                [pending] = journal.streams(str(workspace), "coding", limit=1)
                original = journal.events(str(workspace), "coding", pending["id"])
                [child] = [event["body"]["proof"]["private_council"]["child"]
                           for event in original if event["kind"] == "effect.started"]
                conversation = source_session.session_id
                await source_session.cleanup()
                source_session = REPLSession(config_path=config, provider="deepseek", model=fixture.MODEL,
                                             session_id=conversation, engine="lite", enable_tui=False, record_turns=True)
                await source_session.initialize()
                monkeypatch.setattr(source_session._prompt_session, "prompt_async", prompts)

                def reject_new_source_scan(*args, **kwargs):
                    pytest.fail("Council recovery must use its pinned exchange")

                monkeypatch.setattr("wairu.sessions.council_dialogue.read_dialogue", reject_new_source_scan)
                if saved_read:
                    source_file.write_text("The live file changed again after approval.\n", encoding="utf-8")
                    monkeypatch.setattr("wairu.sessions.dialogue_file_reads.read_conversation_file_range", reject_new_source_scan)
                if mixed:
                    (workspace / "rules.txt").write_text("A newer uncommitted statement.\n")
                    monkeypatch.setattr("wairu.sessions.council_sources.freeze_evidence", reject_new_source_scan)
                await source_session.process_input(f"/council resume {child}")
                await source_session.process_input("/resume-turn")
                selection = source_session.session_selection
                assert selection and selection.turn_id == pending["id"]
                await source_session.cleanup()
                receipts = CodingReceipts(journal, str(workspace), selection.turn_id, parent=conversation)
                receipts.load()
                source_session = REPLSession(config_path=config, provider="deepseek", model=fixture.MODEL,
                                             session_id=conversation, engine="lite", enable_tui=False,
                                             record_turns=True, resume_turn=receipts)
                await source_session.initialize()
                assert await source_session.resume_recorded_turn()
            else:
                await source_session.process_input(prompt)
            assert source_session.get_transcript()[-1]["content"] == "The Council finished the review."
            assert not provider.failures and sorted(map(len, briefs)) == [0, 2 if mixed else 1]
            ranges = result["source_coverage"]["ranges"]
            [scope] = [row for row in ranges if "turn_id" in row]
            if mixed:
                assert {row["origin"] for row in ranges} == {"conversation_file" if saved_read else "dialogue", "git"}
            assert (scope["turn_id"], scope["closing_sequence"], scope["engine"]) == (turn, sequence, earlier_engine)
            if excerpt:
                [cited] = [row["source_citation"] for row in result["role_findings"] if row.get("source_citation")]
                assert (scope["first_exchange_line"], scope["last_exchange_line"], cited["exchange_line"]) == (5, 5, 5)
            if saved_read:
                assert scope["receipt"] == read_receipt and scope["origin"] == "conversation_file"
                [cited] = [row["source_citation"] for row in result["role_findings"] if row.get("source_citation")]
                assert cited["file_line"] == 2 and cited["byte_scope"] == "archived_passage"
            memo = read_council_memo(journal, str(workspace), result["council_id"])
            assert memo["rounds"][0]["status"] == "consulted"
            findings = {row["seat"]: row for row in memo["rounds"][0]["role_findings"]}
            assert findings["reader"]["source_citation"]["closing_sequence"] == sequence
            assert findings["observer"].get("source_citation") is None
        finally:
            await source_session.cleanup()
