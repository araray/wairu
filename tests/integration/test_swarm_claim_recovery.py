"""Recover a native finding at either side of its durable commit boundary."""

import asyncio
import hashlib
import json
import signal
import sys
from pathlib import Path
from threading import Lock

import pytest
from llmcore.research.ledger import ResearchLedger

from benchmarks import replacement as fixture
from tests.unit.test_council_research import archive_finding
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_submissions import operator_parent


@pytest.mark.parametrize("committed", [False, True], ids=["before-commit", "after-commit"])
def test_swarm_recovers_an_interrupted_native_claim(tmp_path, committed):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu CLI")
    root = tmp_path / "archive"
    namespace = hashlib.sha256(operator_parent(str(workspace)).encode()).hexdigest()
    directory = root / namespace
    previous = asyncio.run(archive_finding(directory))
    job = previous["job_id"]
    references, bindings = [], []
    for evidence in previous["claim"]["evidence"]:
        anchor = evidence["anchor"]
        reference = {
            key: anchor[key]
            for key in ("snapshot_id", "extraction_id", "text_start", "text_end", "quote_sha256")
        }
        references.append({**reference, "stance": evidence["stance"]})
        bindings.append(reference)
    arguments = {
        "job_id": job, "entity_id": "fixture-product", "feature_key": "recovery",
        "statement": "Fixture Product enables SSO", "evidence": references, "entity_anchors": bindings,
    }

    class ClaimWriter:
        def __init__(self):
            self.requests, self.failures = [], []
            self.feedback = None
            self.lock = Lock()

        def answer(self, body):
            if returned := fixture.native_feedback(body["messages"], "claim-once"):
                self.feedback = json.loads(returned[-1][1])
                assert self.feedback["status"] == "success" and self.feedback["claim_status"] == "contested"
                return "Checked the disputed finding. GOAL_COMPLETE"
            assert "research_claim" in {item["function"]["name"] for item in body["tools"]}
            return "claim-once", "research_claim", arguments

    cut = """
import os
import signal
from llmcore.research import ResearchClient
from wairu.cli.main import next_main

original = ResearchClient.propose_claim

async def interrupt(self, *args, **kwargs):
    assert kwargs['request_id']
    if os.environ['WAIRU_TEST_CLAIM_COMMIT'] == 'after':
        await original(self, *args, **kwargs)
    os.kill(os.getpid(), signal.SIGKILL)

ResearchClient.propose_claim = interrupt
next_main()
"""
    with fixture.serve(model := ClaimWriter()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["WAIRU_TEST_CLAIM_COMMIT"] = "after" if committed else "before"
        profile = Path(flags[1])
        config = ["--config", str(profile)]
        with profile.open("a") as file:
            file.write(f"\n[wairu.research]\nhost_store_dir={json.dumps(str(root))}\n"
                       "\n[wairu.subagents]\nresearch_tools=[\"research_claim\"]\n")
        status, expired, _, stderr = fixture.invoke(
            sys.executable, ["-c", cut, *config, "swarm", "run", "--task", "Record the contested SSO finding.",
                             "--model", f"deepseek:{fixture.MODEL}"],
            env, workspace, 45,
        )
        assert status == -signal.SIGKILL and not expired and len(model.requests) == 1, stderr
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [worker] = journal.streams(str(workspace), "swarm-turn")
        events = journal.events(str(workspace), "swarm-turn", worker["id"])
        [started] = [event for event in events if event["kind"] == "effect.started"]
        assert "research_job" in started["body"]["proof"]
        assert not any(event["kind"] == "tool.result" for event in events)
        ledger = ResearchLedger(directory)
        before = [event.payload for event in ledger.events(job) if event.kind == "claim.submitted"]
        assert len(before) == int(committed)

        status, expired, stdout, stderr = fixture.invoke(
            entry, [*config, "swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown"],
            env, workspace, 45,
        )
        assert status == 0 and not expired and len(model.requests) == 2 and not model.failures, (stdout, stderr)
        state = read_swarm(journal, str(workspace), batch["id"])
        assert state["generation"] == 2
        [stored] = [event.payload for event in ledger.events(job) if event.kind == "claim.submitted"]
        assert model.feedback["claim_id"] == stored["claim_id"]
        if committed:
            assert stored == before[0]
        [saved] = [event for event in journal.events(str(workspace), "swarm-turn", worker["id"])
                   if event["kind"] == "tool.result"]
        result = saved["body"]["result"]
        assert result["recovery"] == "research_claim_reconciled"
        assert result["result"] == model.feedback

        receipt_command = ["swarm", "receipt", batch["id"], worker["id"], str(saved["seq"])]
        status, expired, stdout, stderr = fixture.invoke(entry, [*config, *receipt_command, "--json"], env, workspace, 45)
        assert status == 0 and not expired, stderr
        report = json.loads(stdout)
        reference = report["research"]
        selector = f"SEAT=research:{batch['id']}/{worker['id']}/{saved['seq']}"
        assert reference == {
            "kind": "finding", "job_id": job, "claim_id": stored["claim_id"], "claim_status": "contested",
            "council_selector": selector,
        }
        assert "output" not in report
        if committed:
            status, expired, stdout, stderr = fixture.invoke(entry, [*config, *receipt_command], env, workspace, 45)
            assert status == 0 and not expired, stderr
            assert f"use --cite-receipt {selector}".encode() in stdout
            assert b"Fixture Product enables SSO." not in stdout

        status, expired, stdout, stderr = fixture.invoke(
            entry, [*config, "council", "run", "--question", "Which SSO claim is supported?", "--option", "A",
                    "--option", "B", "--seat", f"reader=deepseek:{fixture.MODEL}",
                    "--seat", f"other=deepseek:{fixture.MODEL}", "--cite-receipt",
                    selector.replace("SEAT=", "reader=", 1), "--preview-roster"],
            env, workspace, 45,
        )
        assert status == 0 and not expired and len(model.requests) == 2, (stdout, stderr)
        preview = json.loads(stdout)["evidence_preview"]
        packet = preview["sources"]
        assert packet["seats"]["other"] == []
        proofs = [packet["entries"][key]["research"]["claim"] for key in packet["seats"]["reader"]]
        assert [proof["stance"] for proof in proofs] == ["supports", "contradicts"]
        assert {proof["claim_id"] for proof in proofs} == {stored["claim_id"]}
        (tmp_path / "council-preview.json").write_text(json.dumps(preview, indent=2))
