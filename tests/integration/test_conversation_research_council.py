"""Carry a real interactive research result into the same session's private Council."""

import asyncio
import hashlib
import json
from pathlib import Path
from threading import Event, Lock
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from llmcore.research import FetchRequest, ResearchClient

from benchmarks import replacement as fixture
from tests.unit.test_council_research import CLAIM_QUOTES, ArchiveOrigin, archive_finding
from wairu.repl.council_tool import council_tool_command
from wairu.repl.session import REPLSession
from wairu.repl.swarm_launch import operator_swarm_command
from wairu.repl.tool_inventory import inventory_report
from wairu.sessions.council_consultation import require_consultation_packet
from wairu.sessions.council_memo import read_council_memo
from wairu.sessions.council_polls import prepare_poll
from wairu.sessions.council_research import research_entries
from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.journal import default_journal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_timeline import read_swarm_research_findings


class ConversationModel:
    def __init__(self, finding=False, swarm=False, dialogue=False):
        self.lock = Lock()
        self.failures, self.requests = [], []
        self.reader_args = {}
        self.vote_sources = []
        self.consultation = None
        self.finding = finding
        self.swarm = swarm
        self.dialogue = dialogue
        self.batch_id = None

    def answer(self, body):
        messages = body["messages"]
        if returned := fixture.native_feedback(messages, "consult"):
            result = json.loads(returned[-1][1])
            assert result["status"] == "consulted"
            self.consultation = result
            return "Both reviewers checked the migration."
        last = messages[-1].get("content")
        try:
            brief = json.loads(last)
        except (TypeError, ValueError):
            brief = {}
        if isinstance(brief, dict) and "source_passages" in brief:
            entry, *other = brief["source_passages"]
            [line] = entry["lines"]
            self.vote_sources.append(entry["origin"])
            if entry["origin"] == "research":
                if self.dialogue:
                    dialogue = other.pop()
                    assert dialogue["origin"] == "dialogue" and dialogue["untrusted_content"]
                    assert dialogue["lines"] == [{"line": 1, "text": "I read the archived source."}]
                    assert "conversation_sha256" not in dialogue["dialogue"]
                    assert "source_commit" not in brief
                assert entry["untrusted_content"]
                if self.finding:
                    assert [(row["research"]["claim"]["stance"], row["lines"][0]["text"])
                            for row in (entry, *other)] == list(CLAIM_QUOTES.items())
                    assert "Evaluate each stance" in brief["research_source_policy"]
                    if self.swarm:
                        assert all(not ({"batch", "turn", "result", "conversation_sha256"} & row["research"].keys())
                                   for row in (entry, *other))
                else:
                    assert not other and line["text"] == "λ café."
                assert "Local migration check" not in json.dumps(brief, ensure_ascii=False)
            else:
                assert not other
                assert entry["origin"] == "git" and line["text"] == "Local migration check."
                assert "dialogue_source_policy" not in brief
                assert "λ café." not in json.dumps(brief, ensure_ascii=False)
                assert not any(text in json.dumps(brief) for text in CLAIM_QUOTES.values())
            return json.dumps({"findings": {"Check": {
                "finding": "The cited line records a migration detail.",
                "uncertainty": "The excerpt is limited.", "objection": "Other requirements may apply.",
                "verification": "Check the cited line.", "brief_quote": "",
                "source_citation": {"entry_id": entry["entry_id"], "line": 1},
            }}})
        tools = {entry["function"]["name"] for entry in body.get("tools", ())}
        if "agent_council" in tools:
            return "consult", "agent_council", {"question": "Which details support the migration?", "deliverables": ["Check"]}
        if self.swarm and "agent_swarm" in tools:
            if returned := fixture.native_feedback(messages, "delegate"):
                result = json.loads(returned[-1][1])
                assert result["ok"]
                self.batch_id = result["batch_id"]
                return "I read the archived source."
            return "delegate", "agent_swarm", {
                "description": "Open the archived finding",
                "prompt_template": "Verify the archived migration finding for {{item}}.",
                "items": ["the rollout", "the rollback"],
            }
        if fixture.native_feedback(messages, "page"):
            return "I read the archived source. GOAL_COMPLETE" if self.swarm else "I read the archived source."
        tool = "research_read_claim" if self.finding else "research_read"
        assert tool in tools
        return "page", tool, self.reader_args


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["passage", "finding", "swarm", "swarm-and-dialogue"])
async def test_same_conversation_research_is_available_to_private_council(tmp_path, monkeypatch, capsys, source):
    dialogue = source == "swarm-and-dialogue"
    finding, swarm = source != "passage", source in {"swarm", "swarm-and-dialogue"}
    workspace = tmp_path / "repo"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    fixture.git(workspace, "init", "-q")
    (workspace / "rules.txt").write_text("Local migration check.\n")
    fixture.git(workspace, "add", "rules.txt")
    fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                "commit", "-qm", "Record local migration check")
    host_store = tmp_path / "host-store"
    model = ConversationModel(finding, swarm, dialogue)
    with fixture.serve(model) as endpoint:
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
        with config.open("a") as profile:
            profile.write(
                f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
                f'[wairu.research]\nhost_store_dir={json.dumps(str(host_store))}\n'
                '[wairu.council]\nmax_output_tokens=512\nreasoning_tokens=256\n'
                '[wairu.council.presets.release]\nrevision=1\nmax_rounds=1\norder="fixed"\n'
                f'seats=["reader=deepseek:{fixture.MODEL}","observer=deepseek:{fixture.MODEL}"]\n'
                + ('\n[wairu.subagents]\nresearch_tools=["research_read_claim"]\n' if swarm else "")
            )
        session = REPLSession(config_path=config, provider="deepseek", model=fixture.MODEL,
                              engine="lite", enable_tui=False, record_turns=True)
        namespace = hashlib.sha256(session.session_id.encode()).hexdigest()
        if finding:
            archived = await archive_finding(host_store / namespace)
            model.reader_args = {"job_id": archived["job_id"], "claim_id": archived["claim"]["claim_id"]}
        else:
            archive = ResearchClient(host_store / namespace, transport=ArchiveOrigin())
            try:
                source = await archive.fetch(FetchRequest("https://archive.example/evidence"))
                model.reader_args = {
                    "snapshot_id": source.snapshot.snapshot_id, "extraction_id": source.extraction.extraction.extraction_id,
                    "start": 9, "max_chars": 7,
                }
            finally:
                await archive.aclose()
        await session.initialize()
        try:
            assert session._wairu_config_section("research").get("host_store_dir") == str(host_store)
            assert "research_read" in {tool.name for tool in session._plugin_registry.get("web").get_tools()}
            prompts = AsyncMock(return_value="y")
            monkeypatch.setattr(session._prompt_session, "prompt_async", prompts)
            if swarm:
                await session.process_input(f"/swarm on --route deepseek:{fixture.MODEL}")
            await session.process_input("Read the archived migration passage.")
            assert session.get_transcript()[-1]["content"] == "I read the archived source."
            journal = default_journal()
            if swarm:
                batch_id = model.batch_id
                assert batch_id
                before = len(model.requests)
                conversation = session.session_id
                await session.cleanup()
                session = REPLSession(config_path=config, provider="deepseek", model=fixture.MODEL,
                                      session_id=conversation, engine="lite", enable_tui=False, record_turns=True)
                await session.initialize()
                monkeypatch.setattr(session._prompt_session, "prompt_async", prompts)
                await session.process_input(f"/swarm research-findings {batch_id} --member 1")
                assert "Recorded research findings" in capsys.readouterr().out
                listing = await operator_swarm_command(session, "research-findings", f"{batch_id} --json")
                [worker_finding] = json.loads(listing)["findings"]
                assert worker_finding["claim_id"] == archived["claim"]["claim_id"]
                assert {row["member"] for row in worker_finding["observations"]} == {1, 2}
                latest = worker_finding["observations"][0]
                address = f"research:session/{batch_id}/{latest['turn_id']}/{latest['receipt']}"
                selector = latest["council_selector"].replace("SEAT=", "reader=", 1)
                assert selector == f"reader={address}" and len(model.requests) == before
                with pytest.raises(ValueError, match="operator Swarm"):
                    read_swarm_research_findings(journal, str(workspace), batch_id)
                with pytest.raises(ValueError, match="launched by this conversation"):
                    read_swarm_research_findings(journal, str(workspace), batch_id, conversation=uuid4().hex)
                with pytest.raises(ValueError, match="operator Swarm"):
                    research_entries([selector.replace("research:session/", "research:")], ["reader"], config)
                unbound = uuid4().hex
                journal.append(workspace=str(workspace), parent=session.session_id, category="swarm", stream=unbound,
                               command="open", kind="batch.opened", body={"items": ["Not a parent effect"]}, expected_tail=0)
                with pytest.raises(ValueError, match="launched by this conversation"):
                    read_swarm_research_findings(journal, str(workspace), unbound, conversation=session.session_id)
                await session.process_input("/swarm off")
            else:
                [turn] = [row["id"] for row in journal.streams(str(workspace), "coding") if row["parent"] == session.session_id]
                [receipt] = [event["seq"] for event in journal.events(str(workspace), "coding", turn)
                             if event["kind"] == "tool.result"]
                selector = f"reader=research:session/{turn}/{receipt}"
                receipt_view = inventory_report(session, f"receipt #{receipt} --turn {turn}")
                assert f"use --cite-receipt {selector.replace('reader=', 'SEAT=', 1)}" in receipt_view
            with pytest.raises(ValueError, match="same recorded Lite session"):
                research_entries([selector], ["reader"], config)
            wrong_conversation = "launched by this conversation" if swarm else "this conversation and workspace"
            wrong_workspace = "Unknown swarm in this workspace" if swarm else wrong_conversation
            with pytest.raises(ValueError, match=wrong_conversation):
                research_entries([selector], ["reader"], config, conversation=uuid4().hex)
            other_workspace = tmp_path / "other"
            other_workspace.mkdir()
            with monkeypatch.context() as other:
                other.chdir(other_workspace)
                with pytest.raises(ValueError, match=wrong_workspace):
                    research_entries([selector], ["reader"], config, conversation=session.session_id)

            budget = BudgetLedger(journal, str(workspace)).create(1_000_000, 256)
            dialogue_options = []
            if dialogue:
                [exchange] = read_dialogue(journal, str(workspace), session.session_id, limit=1,
                                           all_native_sessions=True)
                locator = f"{exchange['turn_id']}@{exchange['sequence']}:5-5"
                dialogue_options = ["--cite-dialogue", f"reader={locator}"]
            activated = await council_tool_command(
                session, ["on", "release", "--budget", budget, "--consultation", "--require-source-citations",
                          "--cite-receipt", selector, "--cite", "observer=rules.txt:1-1", *dialogue_options],
            )
            assert "Archived web evidence pinned" in activated
            approval = session._agent_council.review_arguments(
                {"question": "Which details support the migration?", "deliverables": ["Check"]},
            )
            reviews = approval["source_grants"]["reader"]
            if dialogue:
                history = reviews.pop()
                assert history["first_exchange_line"] == history["last_exchange_line"] == 5
                assert not ({"text", "conversation_sha256"} & history.keys())
            assert len(reviews) == (2 if finding else 1)
            assert all(review["receipt_scope"] == "conversation" and "text" not in review for review in reviews)
            if finding:
                assert [review["stance"] for review in reviews] == list(CLAIM_QUOTES)
            saved = session._agent_council.recorded_scope()["launch"]["source_packet"]
            if swarm:
                research = [row["research"] for row in saved["entries"].values() if row.get("origin") == "research"]
                assert len(research) == 2 and {proof["batch"] for proof in research} == {batch_id}
                assert {proof["conversation_sha256"] for proof in research} == {
                    hashlib.sha256(json.dumps({"conversation": session.session_id}, sort_keys=True,
                                             separators=(",", ":")).encode()).hexdigest(),
                }
            with pytest.raises(ValueError, match="different private Council conversation"):
                require_consultation_packet(saved, saved["sha256"], conversation=uuid4().hex)

            missing_namespace = host_store / namespace
            missing_namespace.rename(host_store / "unavailable")
            await session.process_input("Ask the private Council to verify the migration.")
            assert session.get_transcript()[-1]["content"] == "Both reviewers checked the migration."
            assert set(model.vote_sources) == {"research", "git"} and len(model.vote_sources) == 2
            if dialogue:
                summary = model.consultation["source_coverage"]
                assert summary["dialogue_sources"] is True
                assert {row["origin"] for row in summary["ranges"]} == {"dialogue", "research", "git"}
            assert not model.failures
            child = model.consultation["council_id"]
            memo = read_council_memo(journal, str(workspace), child)
            findings = {row["seat"]: row for row in memo["rounds"][0]["role_findings"]}
            citation = findings["reader"]["source_citation"]
            assert citation["receipt_scope"] == "conversation"
            quote = CLAIM_QUOTES["supports"] if finding else "λ café."
            assert citation["quote_sha256"] == hashlib.sha256(quote.encode()).hexdigest()
            assert citation["extraction_text_start"] == (0 if finding else 9)
            if finding:
                assert citation["claim_id"] == archived["claim"]["claim_id"]
                assert citation["stance"] == "supports"
            if swarm:
                (tmp_path / "private-swarm-research-grant.json").write_text(json.dumps({
                    "batch_id": batch_id, "receipt_turn": latest["turn_id"], "receipt": latest["receipt"],
                    "viewer": "reader", "stances": [proof["claim"]["stance"] for proof in research],
                    "sealed_source_sha256": saved["sha256"], "citation": citation,
                }, indent=2))
            with pytest.raises(ValueError, match="stays in its private Council"):
                prepare_poll(journal, str(workspace), child, "recheck", "Confirm the result?", ["A", "B"],
                             [], reuse_evidence=True)
        finally:
            await session.cleanup()


async def test_unavailable_research_store_keeps_coding_tools_available(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    blocked_store = tmp_path / "archive-file"
    blocked_store.write_text("not a directory")
    model = ConversationModel()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write(f"\n[wairu.research]\nhost_store_dir = {json.dumps(str(blocked_store))}\n")
        session = REPLSession(config_path=config, provider="deepseek", model=fixture.MODEL,
                              engine="lite", enable_tui=False, record_turns=True)
        await session.initialize()
        try:
            assert session._tool_dispatcher is not None
            names = {tool.name for tool in session._plugin_registry.get_all_tools()}
            assert "read_file" in names
            assert names.isdisjoint({"web_fetch", "web_search", "research_read"})
            warning = next(message for message in caplog.messages if "Web tools disabled" in message)
            assert str(blocked_store) not in warning
            report = inventory_report(session, "sources web")
            assert "web · enabled · research setup failed" in report
            assert "Owner grants · inactive" in report
            assert str(blocked_store) not in report
            assert not session._plugin_registry.enable("web")
            assert not model.requests
        finally:
            await session.cleanup()


@pytest.mark.parametrize("cancel", [False, True])
async def test_repl_can_run_other_tasks_while_research_store_opens(tmp_path, monkeypatch, cancel):
    monkeypatch.chdir(tmp_path)
    model = ConversationModel()
    opening = asyncio.Event()
    release = Event()
    loop = asyncio.get_running_loop()
    original_open = ResearchClient.from_config
    opened = []

    def slow_open(directory, config):
        loop.call_soon_threadsafe(opening.set)
        if not release.wait(3):
            raise TimeoutError("The event loop could not release the research store")
        client = original_open(directory, config)
        client.aclose = AsyncMock(wraps=client.aclose)
        opened.append(client)
        return client

    monkeypatch.setattr(ResearchClient, "from_config", staticmethod(slow_open))
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        config = Path(flags[1])
        archive = tmp_path / "archive"
        with config.open("a") as profile:
            profile.write(f"\n[wairu.research]\nhost_store_dir = {json.dumps(str(archive))}\n")
        session = REPLSession(config_path=config, provider="deepseek", model=fixture.MODEL,
                              engine="lite", enable_tui=False, record_turns=True)
        startup = asyncio.create_task(session.initialize())
        try:
            await asyncio.wait_for(opening.wait(), 5)
            assert not startup.done() and not opened
            if cancel:
                startup.cancel()
                await asyncio.sleep(0)
                startup.cancel()
                await asyncio.sleep(0)
                assert not startup.done()
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await startup
                assert session._plugin_registry is None
                opened[0].aclose.assert_awaited_once()
            else:
                await startup
                names = {tool.name for tool in session._plugin_registry.get_all_tools()}
                assert {"read_file", "research_read"}.issubset(names)
                assert opened[0].store.path.parent == archive / hashlib.sha256(session.session_id.encode()).hexdigest()
                opened[0].aclose.assert_not_awaited()
            assert not model.requests
        finally:
            release.set()
            await asyncio.gather(startup, return_exceptions=True)
            await session.cleanup()
        if not cancel:
            opened[0].aclose.assert_awaited_once()
