"""Qualify a pinned, budgeted reviewer pool across Darwin process loss."""

import json
import os
import shlex
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_parent import darwin_parent_start
from wairu.sessions.swarm_receipts import read_swarm


@pytest.mark.parametrize("boundary", ["launch", "partial", "saved-fallback", "saved-fallback-parent", "saved-final"])
def test_headless_darwin_recovers_the_original_swarm_pool(tmp_path, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    findings = {"alpha.txt": "POOL-ALPHA-048", "beta.txt": "POOL-BETA-582"}
    for name, finding in findings.items():
        (workspace / name).write_text(f"{finding}\n", encoding="utf-8")
    prompt = "Have the reviewers check the two receipts using their original pool."
    final = "Both receipts were independently verified through the admitted pool."
    proposed = False
    calls = []
    saved_fallback = boundary in {"saved-fallback", "saved-fallback-parent"}
    parent, primary, fallback, replacement_route = (Script() for _ in range(4))

    def unexpected_request(_):
        raise AssertionError("The unadmitted endpoint received a request.")

    replacement_route.answer = unexpected_request

    def review(body, instance):
        messages = body["messages"]
        wire = json.dumps(messages)
        assert prompt not in wire and body["stream"]
        assert body["model"] == (replacement.MODEL if instance == "primary" else "moonshot-v1-8k")
        assert {tool["function"]["name"] for tool in body.get("tools", ())} <= {"read_file_lines"}
        [name] = [name for name in findings if f"Inspect only {name}" in wire]
        feedback = replacement.native_feedback(messages, "read-receipt")
        calls.append((instance, name, bool(feedback)))
        assert all(finding not in wire for other, finding in findings.items() if other != name)
        if not feedback:
            return "read-receipt", "read_file_lines", {"path": name, "limit": 1}
        assert findings[name] in json.dumps(feedback)
        if instance == "primary" and name == "alpha.txt":
            return replacement.HttpFailure(429, {"message": "Fixture rate limit", "type": "rate_limit_error"},
                                           headers={"Retry-After": "1"})
        return f"Verified {findings[name]}\nGOAL_COMPLETE"

    primary.answer = lambda body: review(body, "primary")
    fallback.answer = lambda body: review(body, "fallback")

    def respond(body):
        nonlocal proposed
        wire = json.dumps(body["messages"])
        assert prompt in wire and not body.get("stream")
        if "strategic planning agent" in wire:
            return "1. Request two independent reviews.\n2. Report their findings."
        if not proposed:
            [swarm] = [tool["function"] for tool in body["tools"] if tool["function"]["name"] == "agent_swarm"]
            assert swarm["parameters"]["properties"]["model"]["enum"] == ["pool:review"]
            proposed = True
            return "review-receipts", "agent_swarm", {
                "description": "Check the original receipts",
                "items": list(findings),
                "prompt_template": "Inspect only {{item}}.",
            }
        assert all(finding in wire for finding in findings.values())
        if "You are a reflective AI agent" in wire:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
        return f"Final Answer: {final}"

    parent.answer = respond
    marker = tmp_path / "interrupted"
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from llmcore.sessions.manager import SessionManager
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
save = SessionManager.save_session

async def save_reply(self, session):
    await save(self, session)
    if ({saved_fallback!r} or {boundary == "saved-final"!r}) and session.messages:
        message = session.messages[-1]
        completion = message.metadata.get('llmcore_saved_completion', {{}})
        target = 'POOL-ALPHA-048' if {saved_fallback!r} else 'POOL-BETA-582'
        if completion.get('version') == 4 and completion.get('tool_results') and f'Verified {{target}}' in message.content:
            Path({str(marker)!r}).touch()
            await asyncio.Event().wait()

async def checkpoint(self, command, kind, body, **kwargs):
    sequence = await record(self, command, kind, body, **kwargs)
    effect = body.get('darwin_effect') or {{}}
    if ({boundary!r} == 'partial' and kind == 'member.result' and body['ordinal'] == 1
            or {boundary!r} == 'launch' and kind == 'darwin.checkpoint' and effect.get('swarm') and effect['state'] == 'started'):
        Path({str(marker)!r}).touch()
        await asyncio.Event().wait()
    return sequence

JournalWriter.record = checkpoint
SessionManager.save_session = save_reply
main()
"""]
    with (replacement.serve(parent) as parent_url, replacement.serve(primary) as primary_url,
          replacement.serve(fallback) as fallback_url, replacement.serve(replacement_route) as changed_url):
        env, profile = profile_for(tmp_path, parent_url)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(2_000_000_000, 256)
        with profile.open("a") as settings:
            settings.write(f"""
[providers.primary]
type="deepseek"
base_url="{primary_url}/v1"
api_key="{replacement.KEY}"
default_model="{replacement.MODEL}"
thinking="disabled"
[providers.fallback]
type="kimi"
base_url="{fallback_url}/v1"
api_key="{replacement.KEY}"
default_model="moonshot-v1-8k"
responses_api="never"
[routing.pools.review]
strategy="priority"
targets=["primary:{replacement.MODEL}", "fallback:moonshot-v1-8k"]
[wairu.subagents]
max_parallel=1
allow_tools=["read_file_lines"]
""")

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=90)

        def read(*args):
            result = run(*args)
            assert result.returncode == 0, (result.stdout, result.stderr)
            return json.loads(result.stdout)

        args = ["--engine", "darwin", "--swarm", "--swarm-route", "pool:review",
                "-p", prompt, "--allowed-tools", "agent_swarm", "--output-format", "jsonl"]
        if boundary == "launch":
            refused = run(*args)
            assert refused.returncode != 0 and "reviewer pool requires --swarm-budget" in refused.stderr
            assert not parent.requests and not calls
        turn = cut(workspace, env, profile, [*args, "--swarm-budget", budget], marker.is_file, cli=launcher, timeout=120)
        status = read("turn", "recovery", turn, "--json")
        assert status["swarm_reviewer"] == {"route": "pool:review", "budget_id": budget, "guarded": True}
        batch = status["swarm_batch"]
        resume = ["--resume-turn", turn, "--output-format", "json"]
        alpha = [("primary", "alpha.txt", False), ("primary", "alpha.txt", True), ("fallback", "alpha.txt", True)]

        def reviewed_selection(member):
            recovery = read("swarm", "recovery", batch)
            [choice] = [row for row in recovery["choices"] if row["action"] == "resume"
                        and row["members"] == [member] and not row["retry_unknown"]]
            return shlex.split(choice["command"])[3:]

        if boundary == "launch":
            assert not calls and status["recovery"]["kind"] == "recover_swarm"
            selection = ["--swarm-retry", batch]
        elif boundary == "saved-final":
            assert [(name, used_tool) for _, name, used_tool in calls[3:]] == [("beta.txt", False), ("beta.txt", True)]
            assert calls[:3] == alpha and status["recovery"]["kind"] == "resume"
            assert "saved worker reply" in status["recovery"]["detail"]
            roster = read_swarm(journal, str(workspace), batch)
            assert roster["generation"] == 1 and not roster.get("coding_result_sealed")
            assert [row["state"] for row in roster["members"]] == ["completed", "started"]
            before = list(calls)
            attempts = ledger.status(budget, attempts=True)["attempts"]
            result = read(*resume)
            assert calls == before and result["response"] == final
            assert ledger.status(budget, attempts=True)["attempts"] == attempts
            roster = read_swarm(journal, str(workspace), batch)
            assert roster["generation"] == 1 and roster["coding_result_sealed"]
            assert [row["state"] for row in roster["members"]] == ["completed", "completed"]
            [effect] = result["native_effects"]
            assert effect["tool"] == "agent_swarm" and effect["recovered"]
            assert not (parent.failures or primary.failures or fallback.failures)
            return
        else:
            assert calls == alpha and status["recovery"]["kind"] == "review_swarm"
            selection = reviewed_selection(1 if saved_fallback else 2)
        attempts = ledger.status(budget, attempts=True)["attempts"]
        if boundary == "launch":
            assert not attempts
        else:
            assert sorted(attempt["state"] for attempt in attempts) == ["settled", "settled", "unknown"]

        config = profile.read_text()
        if boundary == "launch":
            targets = f'"primary:{replacement.MODEL}", "fallback:moonshot-v1-8k"'
            profile.write_text(config.replace(targets, f'"fallback:moonshot-v1-8k", "primary:{replacement.MODEL}"'))
        else:
            profile.write_text(config.replace(fallback_url, changed_url))
        before = list(calls), len(parent.requests)
        refused = run(*resume, *selection)
        assert refused.returncode != 0 and "recorded default worker route changed" in refused.stderr.lower(), refused.stderr
        assert (calls, len(parent.requests)) == before and not replacement_route.requests
        assert ledger.status(budget, attempts=True)["attempts"] == attempts
        profile.write_text(config)

        if saved_fallback:
            before = list(calls), len(parent.requests)
            if boundary == "saved-fallback-parent":
                blocked = run(*resume)
                assert blocked.returncode != 0
                detail = blocked.stdout + blocked.stderr
                assert "1 of 2 workers settled" in detail and f"wairu swarm recovery {batch} --text" in detail
            else:
                run(*resume, *selection)
            assert (calls, len(parent.requests)) == before
            assert ledger.status(budget, attempts=True)["attempts"] == attempts
            first, second = read_swarm(journal, str(workspace), batch)["members"]
            assert first["state"] == "completed" and second["state"] == "queued"
            selection = reviewed_selection(2)

        result = read(*resume, *selection)
        assert result["response"] == final and not (parent.failures or primary.failures or fallback.failures)
        assert calls[:3] == alpha and [(name, used_tool) for _, name, used_tool in calls[3:]] == [
            ("beta.txt", False), ("beta.txt", True),
        ]
        settled = ledger.status(budget, attempts=True)["attempts"]
        assert settled[:len(attempts)] == attempts
        assert sorted(attempt["state"] for attempt in settled) == ["settled"] * 4 + ["unknown"]
        saved = read_swarm(journal, str(workspace), batch)
        assert all(member["state"] == "completed" for member in saved["members"])
        assert any(row["instance"] == "fallback" and row["state"] == "settled"
                   for row in saved["members"][0]["pool_spending"]["recent"])
        [record] = journal.events(str(workspace), "swarm", batch, limit=1)
        manifest = record["body"]
        [first, second] = manifest["member_routes"]
        assert first == second and first["grant"] == "pool:review"
        assert [offer["instance"] for offer in first["pool"]["offers"]] == ["primary", "fallback"]
        assert all(offer["destination_revision"] for offer in first["pool"]["offers"])

        replaced = deepcopy(manifest)
        for route in replaced["member_routes"]:
            route["pool"]["offers"].reverse()
        replaced["pool_binding"] = contract_digest({"member_routes": replaced["member_routes"]})
        batch_receipt = SimpleNamespace(id=batch, workspace=str(workspace), parent=manifest["session_id"])
        with journal.transaction() as db, pytest.raises(ValueError, match="recorded Darwin route or transport"):
            darwin_parent_start(db, batch_receipt, manifest["parent_effect"], opened=replaced)
        before = list(calls), len(parent.requests)
        assert read(*resume) == result and (calls, len(parent.requests)) == before
        assert ledger.status(budget, attempts=True)["attempts"] == settled
