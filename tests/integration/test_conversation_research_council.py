"""Carry a real interactive research result into the same session's private Council."""

import hashlib
import json
from pathlib import Path
from threading import Lock
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from llmcore.research import FetchRequest, ResearchClient

from benchmarks import replacement as fixture
from tests.unit.test_council_research import CLAIM_QUOTES, ArchiveOrigin, archive_finding
from wairu.repl.council_tool import council_tool_command
from wairu.repl.session import REPLSession
from wairu.repl.tool_inventory import inventory_report
from wairu.sessions.council_consultation import require_consultation_packet
from wairu.sessions.council_memo import read_council_memo
from wairu.sessions.council_polls import prepare_poll
from wairu.sessions.council_research import research_entries
from wairu.sessions.journal import default_journal
from wairu.sessions.spending import BudgetLedger


class ConversationModel:
    def __init__(self, finding=False):
        self.lock = Lock()
        self.failures, self.requests = [], []
        self.reader_args = {}
        self.vote_sources = []
        self.consultation = None
        self.finding = finding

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
                assert entry["untrusted_content"]
                if self.finding:
                    assert [(row["research"]["claim"]["stance"], row["lines"][0]["text"])
                            for row in (entry, *other)] == list(CLAIM_QUOTES.items())
                    assert "Evaluate each stance" in brief["research_source_policy"]
                else:
                    assert not other and line["text"] == "λ café."
                assert "Local migration check" not in json.dumps(brief, ensure_ascii=False)
            else:
                assert not other
                assert entry["origin"] == "git" and line["text"] == "Local migration check."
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
        if fixture.native_feedback(messages, "page"):
            return "I read the archived source."
        tool = "research_read_claim" if self.finding else "research_read"
        assert tool in tools
        return "page", tool, self.reader_args


@pytest.mark.asyncio
@pytest.mark.parametrize("finding", [False, True])
async def test_same_conversation_research_is_available_to_private_council(tmp_path, monkeypatch, finding):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    fixture.git(workspace, "init", "-q")
    (workspace / "rules.txt").write_text("Local migration check.\n")
    fixture.git(workspace, "add", "rules.txt")
    fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                "commit", "-qm", "Record local migration check")
    host_store = tmp_path / "host-store"
    model = ConversationModel(finding)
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
            await session.process_input("Read the archived migration passage.")
            assert session.get_transcript()[-1]["content"] == "I read the archived source."
            journal = default_journal()
            [turn] = [row["id"] for row in journal.streams(str(workspace), "coding") if row["parent"] == session.session_id]
            [receipt] = [event["seq"] for event in journal.events(str(workspace), "coding", turn)
                         if event["kind"] == "tool.result"]
            selector = f"reader=research:session/{turn}/{receipt}"
            receipt_view = inventory_report(session, f"receipt #{receipt} --turn {turn}")
            assert f"use --cite-receipt {selector.replace('reader=', 'SEAT=', 1)}" in receipt_view
            with pytest.raises(ValueError, match="same recorded Lite session"):
                research_entries([selector], ["reader"], config)
            with pytest.raises(ValueError, match="this conversation and workspace"):
                research_entries([selector], ["reader"], config, conversation=uuid4().hex)
            other_workspace = tmp_path / "other"
            other_workspace.mkdir()
            with monkeypatch.context() as other:
                other.chdir(other_workspace)
                with pytest.raises(ValueError, match="this conversation and workspace"):
                    research_entries([selector], ["reader"], config, conversation=session.session_id)

            budget = BudgetLedger(journal, str(workspace)).create(1_000_000, 256)
            activated = await council_tool_command(
                session, ["on", "release", "--budget", budget, "--consultation", "--require-source-citations",
                          "--cite-receipt", selector, "--cite", "observer=rules.txt:1-1"],
            )
            assert "Archived web evidence pinned" in activated
            approval = session._agent_council.review_arguments(
                {"question": "Which details support the migration?", "deliverables": ["Check"]},
            )
            reviews = approval["source_grants"]["reader"]
            assert len(reviews) == (2 if finding else 1)
            assert all(review["receipt_scope"] == "conversation" and "text" not in review for review in reviews)
            if finding:
                assert [review["stance"] for review in reviews] == list(CLAIM_QUOTES)
            saved = session._agent_council.recorded_scope()["launch"]["source_packet"]
            with pytest.raises(ValueError, match="different private Council conversation"):
                require_consultation_packet(saved, saved["sha256"], conversation=uuid4().hex)

            missing_namespace = host_store / namespace
            missing_namespace.rename(host_store / "unavailable")
            await session.process_input("Ask the private Council to verify the migration.")
            assert session.get_transcript()[-1]["content"] == "Both reviewers checked the migration."
            assert set(model.vote_sources) == {"research", "git"} and len(model.vote_sources) == 2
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
            with pytest.raises(ValueError, match="stays in its private Council"):
                prepare_poll(journal, str(workspace), child, "recheck", "Confirm the result?", ["A", "B"],
                             [], reuse_evidence=True)
        finally:
            await session.cleanup()
