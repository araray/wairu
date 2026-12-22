"""Resume private Council effects through the installed headless CLI."""

import json
import os
import re
import shlex
import signal
import stat
import subprocess
import sys
import threading
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pytest

from benchmarks import replacement as fixture
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.private_council import council_effect
from wairu.sessions.spending import BudgetLedger

CUT = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalWriter
from wairu.sessions.spending import BudgetGuard

boundary = os.environ['WAIRU_FIXTURE_COUNCIL_CUT']
add = CodingReceipts.add_call
record = JournalWriter.record
finish = BudgetGuard.finish

async def finish_attempt(self, *args, **kwargs):
    if boundary in ('verified.reply', 'verified.tamper') and self.owner.startswith('council/') and kwargs.get('usage') is not None:
        os.kill(os.getpid(), signal.SIGKILL)
    await finish(self, *args, **kwargs)

async def add_call(self, kind, step, identifier, **body):
    await add(self, kind, step, identifier, **body)
    if kind == boundary == 'effect.started' and 'private_council' in body.get('proof', {}):
        os.kill(os.getpid(), signal.SIGKILL)

async def record_event(self, command, kind, body, **kwargs):
    sequence = await record(self, command, kind, body, **kwargs)
    if boundary == 'memory.withdraw' and kind == 'seat.started' and body.get('memory_selection'):
        from wairu.sessions.participant_memory import owner_participant_memory

        [pin] = body['memory_selection']
        with self.journal.transaction(write=True) as db:
            owner_participant_memory(db, self.workspace, os.environ['WAIRU_FIXTURE_MEMORY_SPACE']).change(
                'withdraw', operation='withdraw', lesson=pin['id'], expected_revision=pin['revision'],
            )
    if kind == 'seat.returned' and boundary in ('seat.returned', 'memory.withdraw'):
        os.kill(os.getpid(), signal.SIGKILL)
    if kind == boundary == 'round.sealed' and body['round'] == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    if kind == boundary == 'approval.decided' and body.get('approved') is True:
        os.kill(os.getpid(), signal.SIGKILL)
    return sequence

CodingReceipts.add_call = add_call
JournalWriter.record = record_event
BudgetGuard.finish = finish_attempt
main()
"""


@pytest.mark.parametrize("continuation", ["remaining", "expired"])
def test_headless_lite_keeps_the_original_council_allowance_after_restart(tmp_path, continuation):
    from tests.integration.test_repl_route_picker import Script

    project = tmp_path / "checkout"
    project.mkdir()
    cli = Path(sys.executable).with_name("wairu")
    models = ("reviewer-storage", "reviewer-verification")
    questions = ("Which layout should hold the journal?", "Which check proves the recovery?")
    options = ["A", "B"]
    appeals = []
    ballots = []
    first_result = {}
    provider = Script()

    def response(body):
        messages = body["messages"]
        wire = json.dumps(messages)
        if body["model"] in models:
            assert not body.get("tools")
            [question] = [item for item in questions if item in wire]
            ballots.append((question, body["model"]))
            return json.dumps({"choice": "A", "rationale": "The recorded result is reproducible.",
                               "strongest_objection": "Needs a fixture.", "verification": "Replay the receipt."})
        if feedback := fixture.native_feedback(messages, "original-council"):
            report = json.loads(feedback[-1][1])
            assert report["votes"] == {"A": 2, "B": 0}
            if first_result:
                assert report == first_result
            else:
                first_result.update(report)
        if not appeals:
            if not fixture.native_feedback(messages, "inspect-notes"):
                return "inspect-notes", "note_load", {}
            appeals.append("original")
            return "original-council", "agent_council", {"question": questions[0], "options": options}
        assert first_result
        if continuation == "expired":
            if not fixture.native_feedback(messages, "expired-council"):
                return "expired-council", "agent_council", {"question": questions[1], "options": options}
            assert "No live Council" in fixture.native_feedback(messages, "expired-council")[-1][1]
            return "Reused the first memo after the consultation expired."
        if not fixture.native_feedback(messages, "repeated-question"):
            return "repeated-question", "agent_council", {"question": questions[0], "options": options}
        assert "already used" in fixture.native_feedback(messages, "repeated-question")[-1][1]
        if not (followup := fixture.native_feedback(messages, "new-council")):
            return "new-council", "agent_council", {"question": questions[1], "options": options}
        second = json.loads(followup[-1][1])
        assert second["votes"] == {"A": 2, "B": 0} and second["council_id"] != first_result["council_id"]
        if not fixture.native_feedback(messages, "extra-council"):
            return "extra-council", "agent_council", {"question": "Should we ask again?", "options": options}
        assert "No live Council" in fixture.native_feedback(messages, "extra-council")[-1][1]
        return "Reused the original memo and obtained one new consultation."

    provider.answer = response
    stop_after_result = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add_call

async def cut(self, kind, step, identifier, **body):
    await add(self, kind, step, identifier, **body)
    if kind == 'tool.result' and body['result']['tool_name'] == 'agent_council':
        assert body['result']['success']
        os._exit(75)

CodingReceipts.add_call = cut
main()
"""
    with fixture.serve(provider) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            "[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"',
        ).replace('thinking="disabled"\n', ""))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(project))
        budget = ledger.create(1_000_000_000, 512)
        cards = tmp_path / "cards" / "deepseek"
        cards.mkdir(parents=True)
        for model in models:
            (cards / f"{model}.json").write_text(json.dumps({
                "provider": "deepseek", "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        with profile.open("a") as settings:
            settings.write(f"""
[model_cards]
user_cards_path={json.dumps(str(cards.parent))}
[wairu.coordination]
council_tool_calls=2
council_tool_ttl_seconds=120
[wairu.council]
max_output_tokens=256
[wairu.council.presets.release]
revision=1
order="fixed"
seats=["storage=deepseek:{models[0]}","verification=deepseek:{models[1]}"]
""")
        common = [*flags[:2], "--engine", "lite", "--output-format", "json"]

        def run(*args, launcher=cli, expected=0):
            code, timeout, output, error = fixture.invoke(launcher, list(args), env, project, 85)
            assert (code, timeout) == (expected, False) and not provider.failures, (output, error, provider.failures)
            return json.loads(output) if not expected else output

        run("-B", "-c", stop_after_result, *common, "-p", "Consult the Council about storage and verification.",
            "--council-preset", "release", "--council-budget", budget, "--allowed-tools", "agent_council,note_load",
            "--max-tool-rounds", "6", launcher=sys.executable, expected=75)
        [parent] = journal.streams(str(project), "coding")
        before = journal.events(str(project), "coding", parent["id"])
        assert before[-1]["kind"] == "tool.result" and len(ballots) == 2
        assert any(event["kind"] == "effect.started" and event["body"]["call_id"] == "inspect-notes"
                   and event["body"]["proof"] is None for event in before)
        requests_before = ledger.status(budget, attempts=True)["attempts"]
        assert len(requests_before) == 2
        profile.write_text(profile.read_text().replace("revision=1", "revision=2").replace(
            "council_tool_calls=2", "council_tool_calls=1",
        ).replace(models[1], "unadmitted-route"))
        args = [*common, "--resume-turn", parent["id"]]
        if continuation == "expired":
            after_deadline = """
import time
from types import SimpleNamespace
from wairu.cli.commands import print_council
from wairu.cli.main import main

print_council.time = SimpleNamespace(time=lambda: time.time() + 300, monotonic=time.monotonic)
main()
"""
            result = run("-B", "-c", after_deadline, *args, launcher=sys.executable)
            assert result["response"] == "Reused the first memo after the consultation expired."
        else:
            trace = tmp_path / "successor.jsonl"
            result = run(*args, "--trace-file", str(trace), "--trace-council")
            assert result["response"] == "Reused the original memo and obtained one new consultation."
            [capture] = list((tmp_path / "successor.jsonl.councils").glob("*.jsonl"))
            assert json.loads(capture.read_text().splitlines()[0])["council"] != first_result["council_id"]

        events = journal.events(str(project), "coding", parent["id"])
        assert events[:len(before)] == before
        attempts = ledger.status(budget, attempts=True)["attempts"]
        expected_questions = questions if continuation == "remaining" else questions[:1]
        assert sorted(ballots) == sorted((question, model) for question in expected_questions for model in models)
        assert len(attempts) == len(ballots) and all(attempt in attempts for attempt in requests_before)
        assert all(attempt["state"] == "settled" for attempt in attempts)
        council_effects = [event for event in events if "private_council" in (event["body"].get("proof") or {})]
        assert len(council_effects) == len(expected_questions)
        assert run(*args) == result and journal.events(str(project), "coding", parent["id"]) == events


@pytest.mark.parametrize(("boundary", "mode"), [("approval.decided", "decision"), ("effect.started", "decision"),
                                               ("effect.started", "retired-role"),
                                               (None, "sourced"), (None, "ranked"), (None, "owner-memory"),
                                               ("verified.reply", "decision"),
                                               ("verified.tamper", "decision"),
                                               ("seat.returned", "decision"), ("seat.returned", "consultation"),
                                               ("seat.returned", "owner-memory"), ("memory.withdraw", "owner-memory"),
                                               ("effect.started", "sourced"), ("effect.started", "ranked"),
                                               ("effect.started", "ranked-strict"),
                                               ("seat.returned", "sourced"),
                                               ("seat.returned", "sourced-tight"),
                                               ("round.sealed", "sourced-history"),
                                               ("round.sealed", "sourced-history-previous")])
def test_owner_can_continue_the_original_headless_council(tmp_path, monkeypatch, boundary, mode):
    memory = mode == "owner-memory"
    retired_role = mode == "retired-role"
    cut_at_settlement = boundary in {"verified.reply", "verified.tamper"}
    memory_withdrawn = boundary == "memory.withdraw"
    cut_at_seat_return = boundary in {"seat.returned", "memory.withdraw"}
    explore = mode not in {"decision", "retired-role"}
    tight = mode == "sourced-tight"
    history = mode in {"sourced-history", "sourced-history-previous"}
    preserve = mode == "sourced-history"
    strict = mode == "ranked-strict"
    ranked = mode in {"ranked", "ranked-strict"}
    sourced = mode == "sourced" or tight or history or ranked
    partial_sources = sourced and cut_at_seat_return
    legacy = sourced and not ranked and boundary == "effect.started"
    if memory:
        pytest.importorskip("semantiscan.memory.persona")
    deliverables = ["Failure mode", "Verification"]
    rounds = 3 if history else 2 if explore else 1
    answer = "Both recorded roles discussed recovery." if explore else "Both recorded seats preferred SQLite."
    affected = "ORCHID-QUEUE"
    revised = "COBALT-QUEUE"
    source_texts = ["Preserve original receipt bytes.", "Compare against a historical digest."]

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.ballots = 0

        def answer(self, body):
            messages = body["messages"]
            if feedback := fixture.native_feedback(messages, "council-call"):
                report = json.loads(feedback[-1][1])
                if memory:
                    assert report == {"council_id": report["council_id"], "mode": "consultation", "status": "owner_review"}
                    assert affected not in json.dumps(messages) and revised not in json.dumps(messages)
                elif explore:
                    assert report["mode"] == "consultation" and report["status"] == ("partial" if partial_sources else "consulted")
                    assert report["deliverables"] == deliverables and "votes" not in report
                    findings = report["role_findings"]
                    assert {f["seat"] for f in findings} == {"analyst", "reviewer"}
                    assert all(f["brief_quote"] == "storage format" for f in findings)
                    if sourced:
                        assert ("finding_coverage" in report) is not legacy
                        if tight:
                            assert len(findings) == 2 and all(f["deliverable"] == "Verification" for f in findings)
                            assert report["finding_coverage"] == {
                                "verified_citations_returned": 2, "verified_citations_omitted": 0,
                                "cited_ranges_returned": 2, "cited_ranges_omitted": 0,
                                "uncited_findings_returned": 0, "uncited_findings_omitted": 1,
                            }
                        assert {f["source_citation"]["file_line"] for f in findings} == {1, 2}
                        scope = report["source_coverage"]
                        assert scope["basis"] == ("selected_workspace_ranges" if ranked else "selected_git_ranges")
                        assert scope["final_round"] == rounds and len(scope["ranges"]) == 2
                        assert scope.get("commit") == (None if ranked else commit)
                        outcomes = {row["seat"]: row for row in report["seat_outcomes"]}
                        ranges = {row["range_id"]: row for row in scope["ranges"]}
                        if strict:
                            evidence = scope["parent_evidence"]
                            assert evidence["text_bytes"] == sum(len(value.encode()) for value in source_texts)
                            assert evidence["omitted_citations"] == 0
                            assert {row["text"] for row in evidence["excerpts"]} == set(source_texts)
                            excerpts = {row["evidence_id"]: row for row in evidence["excerpts"]}
                            for finding in findings:
                                citation = finding["source_citation"]
                                excerpt = excerpts[citation["evidence_id"]]
                                assert excerpt["range_id"] == citation["range_id"]
                                assert excerpt["first_file_line"] == citation["file_line"]
                                assert (excerpt["start"], excerpt["end"]) == (citation["start"], citation["end"])
                        else:
                            assert "parent_evidence" not in scope
                        for name, index in (("analyst", 0), ("reviewer", 1)):
                            [range_id] = outcomes[name]["granted_ranges"]
                            assert ranges[range_id] == {"range_id": range_id, "path": "recovery.txt", **source_range(index)}
                            if ranked:
                                assert outcomes[name]["ranked_ranges"] == [{"range_id": range_id, "ranks": [1]}]
                            assert {f["source_citation"]["range_id"] for f in findings if f["seat"] == name} == {range_id}
                            assert outcomes[name]["last_source_return_round"] == rounds
                            assert {f["round"] for f in findings if f["seat"] == name} == (
                                {1} if partial_sources and name == "analyst" else {rounds}
                            )
                        assert outcomes["analyst"]["status"] == ("invalid_findings" if partial_sources else "consulted")
                        assert outcomes["analyst"]["final_source_delivery"] == "returned"
                else:
                    assert report["votes"] == {"SQLite": 2, "JSON": 0}
                    assert set(report) == {"council_id", "recommendation", "votes", "role_findings"}
                return answer
            if any(tool["function"]["name"] == "agent_council" for tool in body.get("tools", ())):
                labels = {"deliverables": deliverables} if explore else {"options": ["SQLite", "JSON"]}
                return "council-call", "agent_council", {"question": "Choose a storage format.", **labels}
            self.ballots += 1
            if retired_role:
                assert ("Analyze durable storage." in json.dumps(messages)) is (self.ballots == 1)
            if explore:
                content = messages[-1]["content"]
                assert '"options"' not in content
                statement = "Interrupted writes lose data."
                citation = {}
                if memory:
                    brief = json.loads(content)
                    analyst = any("Analyze durable storage." in row["content"] for row in messages if row["role"] == "system")
                    second_round = "previous_findings" in brief
                    prior_findings = brief.get("previous_findings", [])
                    assert {row["seat"] for row in prior_findings} == ({"reviewer"} if second_round else set())
                    assert affected not in json.dumps(prior_findings) and revised not in json.dumps(prior_findings)
                    if not analyst:
                        assert "private_owner_taught_lessons" not in brief
                        assert affected not in content and revised not in content
                    else:
                        assert second_round or not memory_withdrawn
                        [lesson] = brief["private_owner_taught_lessons"]
                        revised_round = second_round and cut_at_seat_return
                        assert lesson["revision"] == (2 if revised_round and not memory_withdrawn else 1)
                        statement = revised if revised_round else affected
                        assert statement in lesson["text"]
                elif sourced:
                    index = (self.ballots - 1) % 2
                    alias = ("analyst", "reviewer")[index]
                    brief = json.loads(content)
                    [entry] = brief["source_passages"]
                    assert brief["consultation"].get("require_source_citations", False) is strict
                    if strict:
                        assert "response_format" not in body
                        assert brief["consultation"]["prompt_finding_words"] == 20
                        instructions = brief["finding_reply_format"]
                        assert "20 words" in instructions["instruction"]
                        example = instructions["example"]["findings"]["<deliverable>"]
                        assert example["brief_quote"] == "" and set(example["source_citation"]) == {"entry_id", "line"}
                    assert entry["lines"] == [{"line": 1, "text": source_texts[index]}]
                    assert "Moved HEAD" not in content and source_texts[1 - index] not in content
                    previous = brief.get("previous_findings", [])
                    missing_previous = history and not preserve and self.ballots == 5
                    assert {row["seat"] for row in previous} == ({alias} if self.ballots > 2 and not missing_previous else set())
                    if history:
                        if preserve and self.ballots > 2:
                            assert {row["round"] for row in previous} == {2 if self.ballots == 6 else 1}
                            assert all(row["source_citation"]["entry_id"] == entry["entry_id"] for row in previous)
                        else:
                            assert all("round" not in row for row in previous)
                    statement = source_texts[index]
                    line = 2 if (partial_sources or history) and self.ballots == 3 else 1
                    citation = {"source_citation": {"entry_id": entry["entry_id"], "line": line}}
                elif self.ballots > 2:
                    assert all(term in content for term in ('"previous_findings"', '"analyst"', '"reviewer"'))
                reply = json.dumps({"findings": {name: {"finding": statement,
                                                       "uncertainty": "Disk guarantees vary.", "objection": "More dependencies.",
                                                       "verification": "Test recovery.", "brief_quote": "storage format",
                                                       **({"source_citation": None}
                                                          if tight and name == "Failure mode" else citation)}
                                                for name in deliverables}})
                return reply + "}" if strict and self.ballots == 1 else reply
            return json.dumps({"choice": "SQLite", "rationale": "Stable transactional writes.",
                               "strongest_objection": "More dependencies.", "verification": "Test recovery."})

    model = Model()
    project = tmp_path / "project"
    project.mkdir()

    def source_range(index):
        start = sum(len(text.encode()) + 1 for text in source_texts[:index])
        return {"start": start, "end": start + len(source_texts[index].encode()) + int(not ranked),
                "first_line": index + 1, "last_line": index + 1,
                **({"revision": original_revision} if ranked else {})}

    if sourced:
        source = project / "recovery.txt"
        source.write_text("\n".join(source_texts) + "\n")
        fixture.git(project, "init", "-qb", "main")
        fixture.git(project, "config", "user.name", "Fixture")
        fixture.git(project, "config", "user.email", "fixture@example.invalid")
        fixture.git(project, "add", source.name)
        fixture.git(project, "commit", "-qm", "record recovery invariants")
        commit = fixture.git(project, "rev-parse", "HEAD").strip()
        if ranked:
            from wairu.plugins.text_edits import byte_revision

            original_revision = byte_revision(source.read_bytes())
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        config = Path(flags[1])
        cards = tmp_path / "cards"
        seat_provider = "vllm" if cut_at_settlement else "deepseek"
        (cards / seat_provider).mkdir(parents=True)
        (cards / seat_provider / f"{fixture.MODEL}.json").write_text(json.dumps({
            "provider": seat_provider, "model_id": fixture.MODEL, "model_type": "chat",
            "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
            "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
        }))
        sources = 'council_tool_citations=["analyst=recovery.txt:1-1","reviewer=recovery.txt:2-2"]\n' if sourced else ""
        ranked_files = []
        if ranked:
            executable = Path(sys.executable).with_name("wairu")
            for seat, text in zip(("analyst", "reviewer"), source_texts, strict=True):
                path = tmp_path / f"{seat}-ranked.json"
                command = [*flags[:2], "index", "search", re.escape(text), "--strategy", "regex", "--path", source.name,
                           "--top", "1", "--receipt", str(path)]
                status, expired, output, error = fixture.invoke(executable, command, env, project, 30)
                assert status == 0 and not expired, (output, error)
                ranked_files.append(path)
            sources = "council_tool_search_receipts=" + json.dumps([
                f"{seat}={path}#1" for seat, path in zip(("analyst", "reviewer"), ranked_files, strict=True)
            ]) + "\n"
        if strict:
            sources += ("council_tool_require_source_citations=true\ncouncil_tool_prompt_finding_words=20\n"
                        "council_tool_parent_evidence_bytes=256\ncouncil_tool_parent_evidence_context_lines=0\n")
        if tight:
            sources += "council_tool_max_findings=2\n"
        if legacy:
            sources += 'council_tool_source_projection="source-coverage-v1"\n'
        if history and not preserve:
            sources += "council_tool_retain_verified_findings=false\n"
        structured = "structured_ballots=false\n" if strict else ""
        with config.open("a") as profile:
            if cut_at_settlement:
                profile.write(f'\n[providers.vllm]\ntype="vllm"\ntransport="httpx"\nbase_url="{endpoint}/v1"\n'
                              f'default_model="{fixture.MODEL}"\nfallback_context_length=65536\n')
            profile.write(f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
                          '[wairu.council]\nmax_output_tokens=256\nreasoning_tokens=256\n'
                          f'{structured}'
                          f'[wairu.coordination]\ncouncil_tool_mode="{"consultation" if explore else "decision"}"\n'
                          f'{sources}'
                          f'[wairu.council.presets.release]\nrevision=1\nmax_rounds={rounds}\norder="fixed"\n'
                          f'seats=["analyst={seat_provider}:{fixture.MODEL}","reviewer={seat_provider}:{fixture.MODEL}"]\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(project))
        budget = ledger.create(1_000_000, 256)
        if memory or retired_role:
            from grimoire import Grimoire
            from grimoire.models import MessageBlock, MessageRole, Spell
            from grimoire.personas import PersonaDraft
            from grimoire.store.repo import GrimoireRepo

            from wairu.integrations.grimoire_runtime import build_grimoire_runtime
            from wairu.sessions.coordination_roles import persona_catalog
            from wairu.sessions.council_roles import BALLOT
            from wairu.sessions.participant_memory import (
                create_participant_memory,
                owner_participant_memory,
            )

            pack = tmp_path / "roles"
            pack.mkdir()
            GrimoireRepo.load(pack).write_spell(Spell(
                id="review/storage", name="Storage analyst", version="1.0.0",
                attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": BALLOT, "effects": []}},
                raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content="Analyze durable storage.")],
            ))
            catalog = Grimoire(pack).persona_catalog()
            persona = catalog.publish_persona(PersonaDraft.model_validate({
                "display_name": "Storage analyst",
                "modes": [{"purpose": "council_vote", "role_id": "review/storage", "output": BALLOT}],
            }), operation_id="publish")
            with config.open("a") as profile:
                profile.write(
                    f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n'
                    '\n[wairu.council.presets.release.roles]\n'
                    f'analyst="persona:{persona.persona_id}@{persona.sha256}"\n'
                )
        if memory:
            origin = persona_catalog(build_grimoire_runtime({"user_repo_path": str(pack)})).origin
            monkeypatch.setenv("HOME", env["HOME"])
            with journal.transaction(write=True) as db:
                space = create_participant_memory(db, str(project), {"id": persona.persona_id, "origin": origin})
                taught = owner_participant_memory(db, str(project), space).change(
                    "teach", operation="teach", text=f"Use {affected} to validate the storage format.",
                )
                unrelated = owner_participant_memory(db, str(project), space).change(
                    "teach", operation="unrelated", text="Water the basil.",
                )
            with config.open("a") as profile:
                profile.write(f'\n[wairu.council.presets.release.seat_memory.spaces]\nanalyst="{space}"\n')
        common = [*flags[:2], "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
                  "--allowed-tools", "agent_council", "--output-format", "json"]
        cli = Path(sys.executable).with_name("wairu")
        opening = [*common, "--print", "Consult the release Council.",
                   "--council-preset", "release", "--council-budget", budget]

        def invoke(program, args, *, expected=0, cut_env=None):
            code, expired, output, error = fixture.invoke(program, args, cut_env or env, project, 120)
            assert code == expected and not expired and not model.failures, (output, error, model.failures)
            return output + error if expected else json.loads(output)

        if memory:
            balance = ledger.status(budget, attempts=True)
            args = ["preview-memory", "release", "  Choose a storage format.  ", "--details", "1"]
            preview = invoke(cli, [*flags[:2], "council", *args])
            assert list(preview["seats"]) == ["analyst"]
            recall = preview["seats"]["analyst"]
            assert recall["selected"] == [{"id": taught.id, "revision": taught.revision}]
            assert recall["omitted"] == {"no_match": 1}
            assert recall["omission_examples"] == [{"id": unrelated.id, "revision": 1, "reason": "no_match"}]
            assert affected not in json.dumps(preview) and space not in json.dumps(preview)
            assert model.requests == [] and ledger.status(budget, attempts=True) == balance
            assert journal.streams(str(project), "council") == []

        if boundary is None:
            parent_trace = tmp_path / "parent.jsonl"
            result = invoke(cli, [*opening, "--trace-file", str(parent_trace),
                                  "--trace-council", "--trace-context", "--trace-http-bodies", "1"])
            assert result["response"] == answer
            parent = CodingReceipts(journal, str(project), result["turn_id"])
            parent.load()
            [call] = parent.steps[0]["calls"]
            child = council_effect(parent, 0, call)["child"]
            [capture] = list((tmp_path / "parent.jsonl.councils").glob("*.jsonl"))
            assert stat.S_IMODE(capture.stat().st_mode) == 0o600
            rows = [json.loads(line) for line in capture.read_text().splitlines()]
            assert rows[0]["council"] == child and rows[0]["context_comparison"]
            assert "http_bodies" not in rows[0]
            assert "http_bodies" in json.loads(parent_trace.read_text().splitlines()[0])
            assert sum(row["kind"] == "seat.returned" for row in rows) == model.ballots == 2 * rounds
            assert sum(row["kind"] == "provider.observation" and row["phase"] == "finished"
                       for row in rows) == model.ballots
            assert any(row["kind"] == "provider.transport" for row in rows)
            if sourced:
                from wairu.sessions.trace import inspect_trace
                from wairu.sessions.trace_council_inputs import inspect_local_council_inputs

                captured = inspect_trace(capture, include_context=True)
                assert len(captured["provider_attempts"]) == 2 * rounds
                for attempt in captured["provider_attempts"]:
                    report = inspect_local_council_inputs(
                        captured, attempt["provider_attempt"], journal=journal, workspace=project,
                    )
                    expected = [{"status": "matched", "position": 1}]
                    assert report["adapter_passages"]["passages"] == expected
                    [wire] = report["wire_exchanges"]
                    assert wire["passages"] == expected and wire["grant_scope"]["unadmitted_count"] == 0
                    if ranked:
                        assert report["code_search_ranks"] == [{"ordinal": 1, "rank_count": 1, "ranks": [1]}]
            if memory:
                from wairu.sessions.trace import inspect_trace
                from wairu.sessions.trace_council_inputs import COUNCIL_MEMORY_INPUT, inspect_local_council_inputs
                from wairu.sessions.trace_council_wire import PREPARED_MEMORY
                from wairu.sessions.trace_export import export_shareable_trace
                from tests.unit.test_avui_app import run_terminal_case

                captured = inspect_trace(capture, include_context=True)
                assert len(captured["provider_attempts"]) == 2 * rounds
                assert captured["provider_capture"]["missing_observations"] == 0
                trained = [attempt for attempt in captured["provider_attempts"] if COUNCIL_MEMORY_INPUT in attempt]
                assert len(trained) == rounds
                for attempt in trained:
                    report = inspect_local_council_inputs(
                        captured, attempt["provider_attempt"], journal=journal, workspace=project,
                    )
                    assert report["private_memory"] == {
                        "selected_count": 1, "at_adapter": "confirmed",
                        "adapter_lessons": {"state": "observed", "prepared_count": 1, "unadmitted_count": 0,
                                            "positions": [], "lessons": [{"status": "matched", "position": 1}]},
                    }
                    assert report["local_sources"]["memory_lessons"] == [{"ordinal": 1, "id": taught.id, "revision": 1}]
                    assert report["adapter_slots"]["query"]["status"] == "matched"
                    assert "context_manifest" not in attempt and "wire_exchanges" not in report
                    assert not any(row["kind"] == "provider.transport"
                                   and row.get("provider_attempt") == attempt["provider_attempt"] for row in rows)
                assert all(secret not in capture.read_text()
                           for secret in (affected, revised, space, taught.id, taught.sha256))
                attempt_id = trained[0]["provider_attempt"]
                inspected = invoke(cli, [*flags[:2], "trace", "inputs", str(capture), attempt_id, "--sources"])
                assert inspected["private_memory"]["adapter_lessons"]["lessons"] == [{"status": "matched", "position": 1}]
                inspect = f"/trace inputs {shlex.quote(str(capture))} {attempt_id}"
                classic = subprocess.run([str(cli), *flags[:2]], cwd=project, env=env, text=True,
                                         input=f"{inspect}\n/quit\n", capture_output=True, timeout=30)
                assert classic.returncode == 0 and "Lesson 1 · matched · prepared position 1" in classic.stdout
                run_terminal_case(
                    [str(cli.with_name("wairu-next")), *flags[:2]],
                    {**env, "TERM": "xterm-256color", "COLORTERM": "truecolor"},
                    [("Enter sends", f"{inspect}\r".encode()), ("Lesson 1 · matched", b"/quit\r")],
                    cwd=project, dimensions=(24, 80), visible=True, line_input=False, shutdown_timeout=15,
                )
                trained[0].pop(PREPARED_MEMORY)
                trained[0][COUNCIL_MEMORY_INPUT] = {"selected_count": 2}
                with pytest.raises(ValueError, match="memory count differs"):
                    inspect_local_council_inputs(captured, trained[0]["provider_attempt"], journal=journal, workspace=project)
                shareable = tmp_path / "shareable.jsonl"
                export_shareable_trace(capture, shareable)
                assert all(secret not in shareable.read_text()
                           for secret in (COUNCIL_MEMORY_INPUT, PREPARED_MEMORY, affected, revised,
                                          space, taught.id, taught.sha256))
            assert rows[-1]["kind"] == "run.closed" and rows[-1]["exit_code"] == 0
            timeline = invoke(cli, [*flags[:2], "council", "timeline", child, "--recorded-captures"])
            [indexed] = timeline["captures"]
            assert indexed["path"] == str(capture) and timeline["catalog"]["unavailable"] == []
            assert not indexed["unlinked_routes"] and not indexed["unavailable_links"]
            return

        invoke(sys.executable, ["-B", "-c", CUT, *opening],
               expected=-signal.SIGKILL, cut_env={**env, "WAIRU_FIXTURE_COUNCIL_CUT": boundary,
                                                 **({"WAIRU_FIXTURE_MEMORY_SPACE": space} if memory_withdrawn else {})})
        [stream] = journal.streams(str(project), "coding")
        parent = stream["id"]
        turn = CodingReceipts(journal, str(project), parent)
        turn.load()
        [call] = turn.steps[0]["calls"]
        child = council_effect(turn, 0, call)["child"]
        assert bool(turn.effects) is (boundary != "approval.decided")
        approval_at = turn.approval_sequences[turn.call_key(0, call["id"])]
        prior = ledger.status(budget, attempts=True)["attempts"]
        expected_prior = 4 if history else 1 if boundary == "seat.returned" or cut_at_settlement else 0
        assert len(prior) == model.ballots == expected_prior
        if cut_at_settlement:
            assert prior[0]["state"] == "started" and prior[0]["completion_saved"] is True
        if sourced:
            for path in ranked_files:
                path.unlink()
            source.write_text("Moved HEAD and replaced both source lines.\n")
            fixture.git(project, "commit", "-qam", "replace recovery invariants")
            packet = turn.opened["private_council_scope"]["launch"]["source_packet"]
            assert packet["commit"] == (None if ranked else commit)
            if ranked:
                assert {row["revision"] for row in packet["entries"].values()} == {original_revision}
        if strict:
            assert turn.opened["private_council_scope"]["require_source_citations"] is True
            assert turn.opened["private_council_scope"]["prompt_finding_words"] == 20
            assert turn.opened["private_council_scope"]["parent_evidence_bytes"] == 256
            assert turn.opened["private_council_scope"]["parent_evidence_context_lines"] == 0
            revised_config = config.read_text().replace(
                "council_tool_require_source_citations=true", "council_tool_require_source_citations=false",
            )
            revised_config = revised_config.replace("council_tool_prompt_finding_words=20", "council_tool_prompt_finding_words=0")
            config.write_text(revised_config.replace("council_tool_parent_evidence_bytes=256", "council_tool_parent_evidence_bytes=0"))
        if tight:
            assert turn.opened["private_council_scope"]["source_projection"] == "source-coverage-v2"
            config.write_text(config.read_text().replace(
                "council_tool_max_findings=2\n", 'council_tool_max_findings=1\ncouncil_tool_source_projection="source-coverage-v1"\n',
            ))
        if legacy:
            assert turn.opened["private_council_scope"]["source_projection"] == "source-coverage-v1"
            config.write_text(config.read_text().replace('source-coverage-v1', 'source-coverage-v2'))
        if history:
            assert turn.opened["private_council_scope"].get("retain_verified_findings", False) is preserve
            assert turn.opened["private_council_scope"].get("record_prior_findings", False) is preserve
            content = config.read_text()
            if preserve:
                content = content.replace('[wairu.coordination]\n',
                                          '[wairu.coordination]\ncouncil_tool_retain_verified_findings=false\n')
            else:
                content = content.replace("council_tool_retain_verified_findings=false",
                                          "council_tool_retain_verified_findings=true")
            config.write_text(content)
        if retired_role:
            assert not journal.streams(str(project), "council")
            assert not prior and len(model.requests) == 1
            retired = catalog.publish_persona(None, operation_id="retire", persona_id=persona.persona_id,
                                              expected_sha256=persona.sha256, retire=True)
            assert retired.retired
        if memory:
            with journal.transaction(write=True) as db:
                owner_participant_memory(db, str(project), space).change(
                    "teach" if memory_withdrawn else "correct", operation="after-cut",
                    **({} if memory_withdrawn else {"lesson": taught.id, "expected_revision": 1}),
                    text=f"Use {revised} to validate the storage format.",
                )

        before_requests = len(model.requests)
        pending = invoke(cli, [*common, "--resume-turn", parent], expected=1)
        assert f"wairu council resume {child} --parent-turn {parent}".encode() in pending
        [effect] = [event for event in journal.events(str(project), "coding", parent)
                    if "private_council" in event["body"].get("proof", {})]
        assert effect["body"].get("private_council_approval_at") == (approval_at if boundary == "approval.decided" else None)
        assert invoke(cli, [*flags[:2], "council", "resume", child, "--parent-turn", uuid4().hex], expected=2)
        assert len(model.requests) == before_requests

        resumed = [*flags[:2], "council", "resume", child, "--parent-turn", parent]
        inspect = [*flags[:2], "turn", "recovery", parent, "--json"]
        if mode == "decision" and boundary in {"effect.started", "seat.returned"}:
            recovery = invoke(cli, inspect)["private_council"]
            assert recovery["started"] == 1
            [link] = recovery["pending"]
            assert link == {"council_id": child, "state": "open" if cut_at_seat_return else "unopened",
                            "command": ["wairu", *resumed[2:]]}
            assert len(model.requests) == before_requests
        if mode == "decision" and boundary == "seat.returned":
            from importlib.util import find_spec

            from wairu.sessions.journal import JournalWriter
            from wairu.sessions.turn_recovery import turn_recovery_in

            child_writer = JournalWriter(journal, str(project), f"session/headless-{parent}", "council", child)
            with child_writer.claim():
                [live] = invoke(cli, inspect)["private_council"]["pending"]
                assert live["command"] == ["wairu", "council", "watch", child]
            with journal.transaction(write=True) as db:
                db.execute("UPDATE events SET body=json_set(body, '$.question', 'Unrelated question') "
                           "WHERE stream=? AND kind='council.opened'", (child,))
                damaged = turn_recovery_in(db, turn, live=False)["private_council"]
                assert damaged["pending"] == [{"state": "unavailable"}]
                db.rollback()

            log_env = dict(env, TERM="xterm-256color", COLORTERM="truecolor")
            log_env.pop("NO_COLOR", None)
            saved_config = config.read_bytes()
            saved_events = journal.events(str(project), "coding", parent)
            if find_spec("avui"):
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [str(cli.with_name("wairu-next")), *flags[:2]], log_env,
                    [
                        ("Enter sends", b"/status workspace view\r"),
                        ((child, "awaiting Council result"), b"\x1bv"),
                        (("FAROL", child, "awaiting Council result"), b"\x1b"),
                        ("Enter sends", b"/quit\r"),
                    ],
                    cwd=project, visible=True, line_input=False, dimensions=(24, 80),
                )
            classic = subprocess.run(
                [str(cli), *flags[:2]], env=log_env, cwd=project, capture_output=True,
                input="/status workspace\n/quit\n", text=True, timeout=25,
            )
            assert classic.returncode == 0, classic.stderr
            terminal_text = " ".join(classic.stdout.split())
            assert "Private Council grant" in terminal_text and "awaiting Council result" in terminal_text
            assert f"wairu council resume {child} --parent-turn {parent}" in terminal_text
            assert config.read_bytes() == saved_config
            assert journal.events(str(project), "coding", parent) == saved_events
            assert len(model.requests) == before_requests
        if boundary == "verified.tamper":
            with journal.transaction(write=True) as db:
                db.execute("UPDATE council_verified_text_replies SET reply=json_set(reply, '$.text', 'changed')")
            error = invoke(cli, resumed, expected=2)
            assert b"no longer matches" in error and b"attempt" in error
            assert len(model.requests) == before_requests
            assert ledger.status(budget, attempts=True)["attempts"] == prior
            return
        report = invoke(cli, resumed)
        assert report["council_id"] == child
        if mode == "decision" and boundary in {"effect.started", "seat.returned"}:
            [link] = invoke(cli, inspect)["private_council"]["pending"]
            assert link == {"council_id": child, "state": "sealed", "command": ["wairu", "--resume-turn", parent]}
        if retired_role:
            [opening_event] = journal.events(str(project), "council", child, limit=1)
            assert opening_event["body"]["voter_roles"]["analyst"]["persona"]["sha256"] == persona.sha256
        if explore:
            statuses = ["consulted", "partial", "consulted"] if history else [
                "partial" if memory_withdrawn else "consulted", "partial" if partial_sources else "consulted",
            ]
            assert [row["status"] for row in report["rounds"]] == statuses
            if strict:
                [corrected] = [seat for round_ in report["rounds"] for seat in round_["seats"]
                               if seat.get("finding_format_correction")]
                assert corrected["seat"] == "analyst"
                assert corrected["finding_format_correction"] == "single_trailing_brace"
            exported = invoke(cli, [*flags[:2], "council", "memo", child, "--format", "json"])
            assert exported["source"]["id"] == child
            counts = [4, 2, 4] if history else [
                2 if memory_withdrawn or tight else 4, 2 if partial_sources else 4,
            ]
            assert [len(row["role_findings"]) for row in exported["rounds"]] == counts
            if sourced:
                if tight:
                    assert any(finding["source_citation"] is None for row in exported["rounds"]
                               for finding in row["role_findings"])
                else:
                    assert all(finding.get("source_citation") is not None for row in exported["rounds"]
                               for finding in row["role_findings"])
                revision_field, revision = ("revision", original_revision) if ranked else ("commit", commit)
                assert all(citation[revision_field] == revision for row in exported["rounds"] for finding in row["role_findings"]
                           if (citation := finding["source_citation"]) is not None)
            if memory:
                assert (affected in json.dumps(exported["rounds"][0])) is not memory_withdrawn
                assert revised in json.dumps(exported["rounds"][1])
                trained = [round_["seats"][0] for round_ in report["rounds"]]
                assert [row["findings_audience"] for row in trained] == ["owner", "owner"]
                assert [row["status"] for row in trained] == [
                    "memory_changed" if memory_withdrawn else "consulted", "consulted",
                ]
                assert [[pin["revision"] for pin in row["memory_admitted"]] for row in trained] == (
                    [[], [1]] if memory_withdrawn else [[1], [2]]
                )
        else:
            assert report["votes"] == {"SQLite": 2, "JSON": 0}
        charges = ledger.status(budget, attempts=True)["attempts"]
        if cut_at_settlement:
            assert charges[0]["id"] == prior[0]["id"] and charges[0]["state"] == "settled"
            assert "completion_saved" not in charges[0]
            assert report["rounds"][0]["seats"][0]["completion_recovered"] is True
        else:
            assert charges[:len(prior)] == prior
        assert len(ledger.status(budget, attempts=True)["attempts"]) == model.ballots == 2 * rounds - memory_withdrawn
        events = journal.events(str(project), "council", child)
        if partial_sources:
            from wairu.sessions.council_review import CouncilReview

            changed = deepcopy(events)
            first_return = next(event for event in changed if event["kind"] == "seat.returned")
            first_return["body"]["record"]["source_delivery"]["entries"] = []
            with pytest.raises(ValueError, match="source delivery differs from its request"):
                CouncilReview(child, changed)
        if history:
            resumed_starts = [event for event in events
                              if event["kind"] == "seat.started" and "private_resumed_from" in event["body"]]
            assert {event["body"]["round"] for event in resumed_starts} == {3}
            assert len(resumed_starts) == 2
            watch = invoke(cli, [*flags[:2], "council", "watch", child, "--once", "--json"])
            timeline = invoke(cli, [*flags[:2], "council", "timeline", child])
            rows = {row["sequence"]: row for row in timeline["events"]}
            for ordinal, (seat, start) in enumerate(zip(watch["seats"], resumed_starts, strict=True), 1):
                assert seat["start_sequence"] == start["seq"] and seat["ordinal"] == ordinal
                assert ("prior_findings" in seat) is preserve
                assert ("prior_findings" in rows[start["seq"]]) is preserve
                if preserve:
                    prior = seat["prior_findings"]
                    assert prior == rows[start["seq"]]["prior_findings"] and len(prior) == 2
                    assert [(item["round"], item["ordinal"], item["deliverable"], item["cited"]) for item in prior] == [
                        (ordinal, ordinal, 1, True), (ordinal, ordinal, 2, True),
                    ]
                    for link in prior:
                        assert rows[link["seal_sequence"]]["kind"] == "round.sealed"
                        assert rows[link["return_sequence"]]["kind"] == "seat.returned"
                        assert rows[link["return_sequence"]]["round"] == ordinal
                        assert rows[link["return_sequence"]]["ordinal"] == ordinal
            if preserve:
                from wairu.sessions.council_review import CouncilReview

                changed = deepcopy(events)
                analyst_start = next(event for event in changed if event["seq"] == resumed_starts[0]["seq"])
                analyst_start["body"]["prior_finding_refs"][0]["seat"] = "reviewer"
                with pytest.raises(ValueError, match="prior findings differ from the scoped sealed selection"):
                    CouncilReview(child, changed)
                analyst_start["body"].pop("prior_finding_refs")
                with pytest.raises(ValueError, match="prior findings differ from the scoped sealed selection"):
                    CouncilReview(child, changed)
        elif not cut_at_seat_return and not cut_at_settlement:
            assert events[0]["body"]["private_resumed_parent_at"] == effect["seq"]
        else:
            resumed_starts = [event for event in events
                              if event["kind"] == "seat.started" and "private_resumed_from" in event["body"]]
            assert len(resumed_starts) == 2 * rounds - 1
            assert resumed_starts[0]["body"]["seat"] == "reviewer"

        result = invoke(cli, [*common, "--resume-turn", parent])
        assert result["turn_id"] == parent and result["response"] == answer
        requests = len(model.requests)
        assert invoke(cli, [*common, "--resume-turn", parent]) == result
        assert len(model.requests) == requests
