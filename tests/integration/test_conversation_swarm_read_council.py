"""Pass exact file evidence from a recorded Swarm to a private Council."""

import json
import re
import shlex
import sys
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

import wairu
from benchmarks import replacement as fixture
from tests.integration.test_repl_route_picker import Script
from wairu.repl.council_tool import council_tool_command
from wairu.repl.session import REPLSession
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.council_archive_proposals import propose_archived_reads, saved_archive_proposal
from wairu.sessions.council_consultation import require_consultation_packet
from wairu.sessions.journal import JournalWriter, default_journal
from wairu.sessions.private_council import _check_worker_read_batch
from wairu.sessions.process_jobs import ProcessJobs
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_job_results import read_job_swarm_result
from wairu.sessions.swarm_reads import read_receipts


@pytest.mark.parametrize("source", ["git", "workspace", "archive", "headless", "proposed", "grouped"])
async def test_private_council_uses_confirmed_swarm_bytes_after_reopen(tmp_path, monkeypatch, source):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    reports = {"primary.txt": "Primary latency budget λ19.", "other.txt": "Unrelated result β27."}
    grouped = source == "grouped"
    archive = source in {"archive", "proposed", "grouped"}
    for path, text in reports.items():
        (workspace / path).write_text(f"Heading\n{text}\n")
    if source != "workspace" and not archive:
        fixture.git(workspace, "init", "-q")
        fixture.git(workspace, "add", *reports)
        fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Pin inputs")
    task = "Run two independent checks."
    review = "Ask the Council to review the observed budget."
    question = "What limit is supported by the admitted evidence?"
    repeat_prompts = {"Propose the existing read for the observer.": "observer", "Propose it for the reader.": "reader"}
    proposal_arguments = {}
    proposal_targets = []
    grouped_prompt = "Propose both source reads for their named Council seats."
    provider = Script()
    briefs = []
    result = None

    def answer(body):
        nonlocal result
        messages = body["messages"]
        last = messages[-1]["content"]
        if feedback := fixture.native_feedback(messages, "consult"):
            result = json.loads(feedback[-1][1])
            return "Council reviewed the evidence."
        if last == review:
            return "consult", "agent_council", {"question": question, "deliverables": ["Limit"]}
        if last == grouped_prompt:
            assert any(tool["function"]["name"] == "propose_council_reads" for tool in body["tools"])
            return "propose-group", "propose_council_reads", {"reads": proposal_targets}
        if feedback := fixture.native_feedback(messages, "propose-group"):
            group = json.loads(feedback[-1][1])["council_archive_proposal"]
            assert [row["read_id"] for row in group["reads"]] == [row["read_id"] for row in proposal_targets]
            assert all(text not in feedback[-1][1] for text in reports.values())
            return "Saved the grouped proposal."
        if isinstance(last, str) and last in repeat_prompts:
            seat = repeat_prompts[last]
            return f"repeat-{seat}", "read_swarm_result", {**proposal_arguments, "council_seats": [seat]}
        if messages[-1]["role"] == "tool" and messages[-1].get("tool_call_id") in {"repeat-reader", "repeat-observer"}:
            assert json.loads(last)["council_archive_proposal"]
            return "Saved the selected evidence proposal."
        if feedback := fixture.native_feedback(messages, "propose-read"):
            proposed = json.loads(feedback[-1][1])["council_archive_proposal"]
            assert proposed["seats"] == ["reader"]
            return "Both file checks finished."
        if feedback := fixture.native_feedback(messages, "open-archive"):
            page = json.loads(feedback[-1][1])
            [quote] = page["historical_sources"]["quotes"]
            assert reports["primary.txt"] in quote and reports["other.txt"] not in quote
            return "propose-read", "read_swarm_result", {
                **{key: page[key] for key in ("batch_id", "member", "generation", "receipt")},
                "council_read_id": re.search(r"Read ID ([a-f0-9]{64})", quote)[1], "council_seats": ["reader"],
            }
        if feedback := fixture.native_feedback(messages, "delegate"):
            if source == "proposed":
                swarm = json.loads(feedback[-1][1])
                return "open-archive", "read_swarm_result", {
                    "batch_id": swarm["batch_id"], "member": 1, "generation": swarm["generation"],
                    "read_bytes": 4096, "source_cursor": "start",
                }
            return "Both file checks finished."
        if last == task:
            return "delegate", "agent_swarm", {
                "description": "Read assigned file", "prompt_template": "Only read {{item}}.", "items": list(reports),
            }
        for path, text in reports.items():
            if any(f"Only read {path}." in message.get("content", "") for message in messages if message["role"] == "user"):
                if feedback := fixture.native_feedback(messages, "read"):
                    assert text in json.dumps(json.loads(feedback[-1][1]), ensure_ascii=False)
                    return "I checked my assigned source. GOAL_COMPLETE"
                return "read", "read_file_lines", {"path": path, "offset": 2, "limit": 1}
        brief = json.loads(last)
        passages = brief["source_passages"]
        citation = None
        if passages:
            [passage] = passages
            granted = passage["worker_archive"]["path"] if grouped else "primary.txt"
            assert passage["lines"] == [{"line": 1, "text": reports[granted]}]
            assert all(text not in last for path, text in reports.items() if path != granted)
            assert "worker_reads" not in brief and "private_conversation_sha256" not in last
            if archive:
                assert passage["origin"] == "worker_archive" and passage["untrusted_content"] is True
                assert passage["worker_archive"]["byte_scope"] == "archived_passage"
                assert "receipt" not in passage["worker_archive"] and "conversation_sha256" not in last
            citation = {"entry_id": passage["entry_id"], "line": 1}
        if archive:
            template = brief["finding_reply_format"]["example"]["findings"]["<deliverable>"]
            assert (isinstance(template["source_citation"], dict) if passages else template["source_citation"] is None)
        assert "Changed on disk" not in last
        if not grouped:
            assert reports["other.txt"] not in last
        briefs.append(passages)
        reply = json.dumps({"findings": {"Limit": {
            "finding": "The observed limit is recorded." if citation else "No observation was granted.",
            "uncertainty": "The system may have changed.", "objection": "Check runtime configuration.",
            "verification": "Recheck the configured limit.", "brief_quote": "", "source_citation": citation,
        }}})
        return reply + "}" if grouped and not passages else reply

    provider.answer = answer
    with fixture.serve(provider) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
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
        seats = [f"reader=deepseek:{fixture.MODEL}", f"observer=deepseek:{fixture.MODEL}"]
        if grouped:
            seats.append(f"witness=deepseek:{fixture.MODEL}")
        with config.open("a") as profile:
            profile.write(
                f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
                '[wairu.council]\nmax_output_tokens=512\nreasoning_tokens=256\n'
                '[wairu.council.presets.release]\nrevision=1\nmax_rounds=1\norder="fixed"\n'
                f"seats={json.dumps(seats)}\n",
            )
        if source == "headless":
            executable = Path(sys.executable).with_name("wairu")
            code, expired, stdout, stderr = fixture.invoke(
                executable, [*flags[:2], "swarm", "run", "--model", f"deepseek:{fixture.MODEL}",
                             "--task", "Only read primary.txt.", "--require-complete"], env, workspace, 80,
            )
            assert code == 0 and not expired and not provider.failures, (stdout, stderr, provider.failures)
            journal = default_journal()
            [batch] = journal.streams(str(workspace), "swarm")
            [receipt] = read_receipts(journal, str(workspace), batch["id"])
            assert receipt["confirmation"]
            selector = f"reader={batch['id']}/{receipt['id']}"
            with config.open("a") as profile:
                profile.write('\n[wairu.coordination]\ncouncil_tool_mode="consultation"\n'
                              f'council_tool_read_receipts=[{json.dumps(selector)}]\n')
            budget = BudgetLedger(journal, str(workspace)).create(1_000_000, 256)
            code, expired, stdout, stderr = fixture.invoke(
                executable, [*flags[:2], "--engine", "lite", "--model", f"deepseek:{fixture.MODEL}",
                             "--council-preset", "release", "--council-budget", budget,
                             "--allowed-tools", "agent_council", "--output-format", "json", "-p", review], env, workspace, 80,
            )
            assert code == 0 and not expired and not provider.failures, (stdout, stderr, provider.failures)
            assert result["source_coverage"]["ranges"][0]["first_line"] == 2
            assert sorted(map(len, briefs)) == [0, 1]
            return

        opts = dict(config_path=config, provider="deepseek", model=fixture.MODEL, engine="lite", enable_tui=False, record_turns=True)
        session = REPLSession(**opts)
        await session.initialize()
        try:
            monkeypatch.setattr(session._prompt_session, "prompt_async", AsyncMock(return_value="y"))
            await session.process_input(f"/swarm on --route deepseek:{fixture.MODEL}")
            await session.process_input(task)
            assert not provider.failures, provider.failures
            assert session.get_transcript()[-1]["content"] == "Both file checks finished."
            await session.process_input("/swarm off")
            journal = default_journal()
            [batch] = journal.streams(str(workspace), "swarm")
            [receipt] = [row for row in read_receipts(journal, str(workspace), batch["id"]) if row["source"] == "primary.txt"]
            assert receipt["confirmation"]
            with pytest.raises(ValueError, match="launched by this conversation"):
                _check_worker_read_batch(uuid4().hex, batch["id"])
            with pytest.raises(ValueError, match="operator Swarm"):
                _check_worker_read_batch(None, batch["id"])
            selector = f"reader={batch['id']}/" + (receipt["id"] if source == "git" else f"#{receipt['sequence']}")
            budget = BudgetLedger(journal, str(workspace)).create(1_000_000, 256)
            args = ["on", "release", "--budget", budget, "--consultation", "--cite-read", selector]
            if source == "workspace" or archive:
                (workspace / "primary.txt").write_text("Changed on disk.\n")
                with pytest.raises(ValueError, match="differs from the worker read"):
                    await council_tool_command(session, [*args, "--source-workspace"])
                if source == "workspace":
                    args += ["--source-workspace"]
                    (workspace / "primary.txt").write_text(f"Heading\n{reports['primary.txt']}\n")
                else:
                    args += ["--source-archive"]
            if source == "proposed":
                workspace_path = str(workspace)
                reader_selector = f"reader={batch['id']}/{receipt['id']}"
                observer_selector = f"observer={batch['id']}/{receipt['id']}"
                _, selectors = saved_archive_proposal(journal, workspace_path, session.session_id)
                assert selectors == [reader_selector]
                proposal_arguments.update(batch_id=batch["id"], member=1, generation=1, council_read_id=receipt["id"])
                observer_prompt, reader_prompt = repeat_prompts
                await session.process_input(observer_prompt)
                earlier, earlier_selectors = saved_archive_proposal(journal, workspace_path, session.session_id)
                assert earlier_selectors == [observer_selector]
                await session.process_input(reader_prompt)
                latest, latest_selectors = saved_archive_proposal(journal, workspace_path, session.session_id)
                assert latest_selectors == [reader_selector]
                assert latest != earlier and latest.split("#")[1] == earlier.split("#")[1]
                with pytest.raises(ValueError, match="More than one turn"):
                    saved_archive_proposal(journal, workspace_path, session.session_id, latest.split("#")[1])
                assert saved_archive_proposal(journal, workspace_path, session.session_id, earlier) == (
                    earlier, [observer_selector],
                )
                foreign_jobs = ProcessJobs(journal, workspace_path, uuid4().hex)
                with pytest.raises(ValueError, match="launched by this conversation"):
                    read_job_swarm_result(journal, foreign_jobs, None, 1, 1, batch_id=batch["id"], read_bytes=4096)
                preview = await council_tool_command(session, ["proposal", "release", "--budget", budget])
                assert 'reader receives "primary.txt"' in preview and "observer receives no archived rows" in preview
                assert latest in preview
                assert getattr(session, "_agent_council", None) is None and not briefs
                args = shlex.split(preview.splitlines()[-1])[2:]
            if grouped:
                (workspace / "other.txt").write_text("Changed on disk.\n")
                [other] = [row for row in read_receipts(journal, str(workspace), batch["id"]) if row["source"] == "other.txt"]
                for saved, seat in ((receipt, "reader"), (other, "observer")):
                    proposal_targets.append({"batch_id": batch["id"], "member": saved["member"],
                                             "generation": saved["generation"], "read_id": saved["id"], "seats": [seat]})
                jobs = ProcessJobs(journal, workspace, session.session_id)
                with pytest.raises(ValueError, match="Selection 2"):
                    propose_archived_reads(journal, jobs, [proposal_targets[0], {**proposal_targets[1], "member": 1}])
                with pytest.raises(ValueError, match="List each archived read once"):
                    propose_archived_reads(journal, jobs, proposal_targets[:1] * 2)
                await session.process_input(grouped_prompt)
                assert session.get_transcript()[-1]["content"] == "Saved the grouped proposal."
                _, selectors = saved_archive_proposal(journal, str(workspace), session.session_id)
                assert selectors == [f"reader={batch['id']}/{receipt['id']}", f"observer={batch['id']}/{other['id']}"]
                preview = await council_tool_command(session, ["proposal", "release", "--budget", budget])
                assert 'reader receives "primary.txt"' in preview and 'observer receives "other.txt"' in preview
                assert "witness receives no archived rows" in preview
                args = shlex.split(preview.splitlines()[-1])[2:]
            note = "Archived Swarm reads pinned" if archive else "Confirmed Swarm reads pinned"
            assert note in await council_tool_command(session, args)
            admission = session._agent_council
            packet = admission.recorded_scope()["launch"]["source_packet"]
            [key] = packet["seats"]["reader"]
            if grouped:
                [observer_key] = packet["seats"]["observer"]
                assert packet["entries"][observer_key]["worker_archive"]["receipt"]["id"] == other["id"]
            else:
                assert packet["seats"]["observer"] == []
            assert packet["entries"][key]["first_line"] == 2
            if archive:
                origin = packet["entries"][key]["worker_archive"]["receipt"]
            else:
                [origin] = packet["worker_reads"]["reader"][key]
            assert origin["id"] == receipt["id"] and origin["confirmation"] == receipt["confirmation"]
            with pytest.raises(ValueError, match="different|differs from|for this conversation"):
                require_consultation_packet(packet, packet["sha256"], conversation=uuid4().hex)
            approval = admission.review_arguments({"question": question, "deliverables": ["Limit"]})
            grant = approval["source_grants"]["reader"][0]
            if archive:
                assert grant["read_id"] == receipt["id"] and grant["byte_scope"] == "archived_passage"
            else:
                assert grant["worker_reads"][0]["id"] == receipt["id"]
            assert ("observer" in approval["source_grants"]) == grouped

            class Interrupted(BaseException):
                pass

            append = JournalWriter.record

            async def cut(self, command, kind, body, **kwargs):
                if kind == "council.opened":
                    raise Interrupted()
                return await append(self, command, kind, body, **kwargs)

            with monkeypatch.context() as fault:
                fault.setattr(JournalWriter, "record", cut)
                with pytest.raises(Interrupted):
                    await session.process_input(review)
            assert not briefs
            [pending] = journal.streams(str(workspace), "coding", limit=1)
            [child] = [e["body"]["proof"]["private_council"]["child"] for e in
                       journal.events(str(workspace), "coding", pending["id"]) if e["kind"] == "effect.started"]
            conversation = session.session_id
            await session.cleanup()
            session = REPLSession(**opts, session_id=conversation)
            await session.initialize()
            monkeypatch.setattr(session._prompt_session, "prompt_async", AsyncMock(return_value="y"))
            (workspace / "primary.txt").write_text("Changed on disk.\n")

            def reject_scan(*args, **kwargs):
                pytest.fail("A resumed Council must use the sealed Swarm passage.")

            monkeypatch.setattr("wairu.sessions.council_sources.freeze_evidence", reject_scan)
            await session.process_input(f"/council resume {child}")
            await session.process_input("/resume-turn")
            selection = session.session_selection
            assert selection and selection.turn_id == pending["id"]
            await session.cleanup()
            parent = CodingReceipts(journal, str(workspace), pending["id"], parent=conversation)
            parent.load()
            session = REPLSession(**opts, session_id=conversation, resume_turn=parent)
            await session.initialize()
            assert await session.resume_recorded_turn()
            assert not provider.failures and sorted(map(len, briefs)) == ([0, 1, 1] if grouped else [0, 1])
            assert result["council_id"] == child
            cited_by_seat = {line["seat"]: line["source_citation"] for line in result["role_findings"] if line.get("source_citation")}
            assert set(cited_by_seat) == ({"reader", "observer"} if grouped else {"reader"})
            cited = cited_by_seat["reader"]
            if grouped:
                assert cited_by_seat["observer"]["read_id"] == other["id"]
                events = journal.events(str(workspace), "council", child)
                assert events[0]["body"]["consultation"]["repair_finding_brace"] is True
                [witness] = [e["body"]["record"] for e in events
                             if e["kind"] == "seat.returned" and e["body"]["record"]["seat"] == "witness"]
                assert witness["status"] == "consulted" and witness["finding_format_correction"] == "single_trailing_brace"
                assert witness["source_delivery"]["entries"] == []
            assert cited["file_line"] == 2
            if archive:
                assert cited["read_id"] == receipt["id"] and cited["byte_scope"] == "archived_passage"
                assert result["source_coverage"]["basis"] == "archived_worker_reads"
            [reader] = [seat for seat in result["seat_outcomes"] if seat["seat"] == "reader"]
            assert reader["worker_read_ranges"][0]["id"] == receipt["id"]
            assert reports["primary.txt"] not in json.dumps(result, ensure_ascii=False)
        finally:
            await session.cleanup()
