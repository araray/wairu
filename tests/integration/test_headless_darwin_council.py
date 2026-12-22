"""Exercise headless native Council effects through the CLI and its journal."""

import json
import os
import sys
import uuid
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger


@pytest.mark.parametrize("boundary", ["approval", "approval-retired-role", "parent", "seat", "seal", "swarm-seal", "metered-swarm-seal", "denied",
                                      "guarded-parent-swarm-seal"])
def test_headless_darwin_recovers_its_original_private_council(tmp_path, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    evidence = {"format.txt": "CHECKED-JOURNAL-RECORD-261", "rollback.txt": "VERIFIED-ROLLBACK-913"}
    for path, finding in evidence.items():
        (workspace / path).write_text(f"{finding}\n")
    prompt = "Audit the recovery journal and ask the private Council about durability."
    question = "Which storage format supports safe transactional writes?"
    rationale = "Atomic rollback keeps the original journal readable."
    final = "The recovered Council preferred SQLite."
    denied_final = "The Council consultation was denied."
    seats = ("council-analyst", "council-reviewer")
    retired_role = boundary == "approval-retired-role"
    approval_cut = boundary == "approval" or retired_role
    role_instruction = "For each viable option, identify an observable acceptance condition."
    guarded_parent = boundary == "guarded-parent-swarm-seal"
    metered = guarded_parent or boundary == "metered-swarm-seal"
    mixed = metered or boundary == "swarm-seal"
    proposed_council = challenged_limit = False
    ballots = []
    worker_requests = dict.fromkeys(evidence, 0)
    provider = Script()

    def respond(body):
        nonlocal proposed_council, challenged_limit
        messages = body["messages"]
        wire = json.dumps(messages)
        names = {tool["function"]["name"] for tool in body.get("tools", ())}
        if body["model"] in seats:
            assert question in wire and prompt not in wire and not names
            if retired_role:
                assert (role_instruction in wire) is (body["model"] == seats[0])
            assert all((finding in wire) is mixed for finding in evidence.values())
            assert body["model"] not in ballots
            ballots.append(body["model"])
            return json.dumps({"choice": "SQLite", "rationale": rationale,
                               "strongest_objection": "More dependencies.", "verification": "Test rollback."})
        if prompt not in wire:
            assert mixed and names <= {"read_file_lines"}
            assert bool(body.get("stream")) is metered
            [path] = [path for path in evidence if f"Inspect only {path}" in wire]
            worker_requests[path] += 1
            if worker_requests[path] == 1:
                return "read-evidence", "read_file_lines", {"path": path, "limit": 1}
            assert worker_requests[path] == 2
            assert evidence[path] in json.dumps(replacement.native_feedback(messages, "read-evidence"))
            assert all(finding not in wire for other, finding in evidence.items() if other != path)
            return f"Verified {evidence[path]}\nGOAL_COMPLETE"
        if "strategic planning agent" in wire:
            return "1. Obtain the necessary review.\n2. Report the Council advice."
        if mixed and not any(worker_requests.values()):
            assert "agent_swarm" in names
            return "check-source", "agent_swarm", {
                "description": "Check journal evidence", "items": list(evidence), "prompt_template": "Inspect only {{item}}.",
            }
        if "You are a reflective AI agent" in wire:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.8"
        if not proposed_council:
            assert "agent_council" in names
            assert all((finding in wire) is mixed for finding in evidence.values())
            proposed_council = True
            return "consult-storage", "agent_council", {
                "question": f"{question} Input: {', '.join(evidence.values())}" if mixed else question,
                "options": ["SQLite", "JSON"],
            }
        if boundary == "denied":
            assert "denied" in wire.lower() and not ballots
            return f"Final Answer: {denied_final}"
        if challenged_limit:
            assert "No live Council consultation" in wire
            return f"Final Answer: {final}"
        assert len(ballots) == 2 and rationale in wire and "Executed agent_council" in wire
        if boundary == "seal" and not challenged_limit:
            challenged_limit = True
            return "consult-again", "agent_council", {"question": "What should we do next?", "options": ["A", "B"]}
        return f"Final Answer: {final}"

    provider.answer = respond
    barrier = tmp_path / "interrupted"
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record

async def checkpoint(self, command, kind, body, **kwargs):
    sequence = await record(self, command, kind, body, **kwargs)
    effect = body.get('darwin_effect') or {{}}
    approval = body.get('pending_approval') or {{}}
    if ({approval_cut!r} and kind == 'darwin.checkpoint' and approval.get('kind') == 'coordination'
            and approval['decision'] == 'approved'
            or {boundary!r} == 'parent' and kind == 'darwin.checkpoint' and effect.get('private_council')
            and effect['state'] == 'started'
            or {boundary!r} == 'seat' and kind == 'seat.returned'
            or {boundary!r} == 'seal' and kind == 'council.closed'
            or {mixed!r} and kind == 'batch.closed' and body.get('coding_result')):
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return sequence

JournalWriter.record = checkpoint
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        if retired_role:
            from grimoire.personas import PersonaDraft

            from wairu.integrations.grimoire_runtime import build_grimoire_runtime
            from wairu.sessions.coordination_roles import persona_catalog
            from wairu.sessions.council_roles import BALLOT

            pack = tmp_path / "roles"
            catalog = persona_catalog(build_grimoire_runtime({"user_repo_path": str(pack)}))
            persona = catalog.publish_persona(PersonaDraft.model_validate({
                "display_name": "Storage verifier",
                "modes": [{"purpose": "council_vote", "role_id": "wairu/council/roles/verifier", "output": BALLOT}],
            }), operation_id="publish")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(1_000_000, 256)
        reviewer_budget = ledger.create(500_000_000, 256) if metered else None
        parent_budget = ledger.create(500_000_000, 256) if guarded_parent else None
        cards = tmp_path / "cards"
        (cards / "deepseek").mkdir(parents=True)
        for model in seats:
            (cards / "deepseek" / f"{model}.json").write_text(json.dumps({
                "provider": "deepseek", "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        with profile.open("a") as settings:
            if mixed:
                settings.write("headless_stream_decision_bytes=4096\n")
            settings.write(f"""[model_cards]
user_cards_path={json.dumps(str(cards))}
[wairu.coordination]
council_tool_calls=1
[wairu.council]
max_output_tokens=256
[wairu.council.presets.recovery]
revision=1
order="fixed"
seats=["analyst=deepseek:{seats[0]}","reviewer=deepseek:{seats[1]}"]
[wairu.subagents]
max_parallel=1
allow_tools=["read_file_lines"]
""")
            if retired_role:
                settings.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n'
                               '\n[wairu.council.presets.recovery.roles]\n'
                               f'analyst="persona:{persona.persona_id}@{persona.sha256}"\n')
        args = ["--engine", "darwin", "-p", prompt,
                "--council-preset", "recovery", "--council-budget", budget]

        def run(*options):
            return invoke(workspace, env, profile, *options, timeout=90)

        if boundary == "denied":
            output = run(*args, "--permission-mode", "deny-all", "--output-format", "json")
            assert output.returncode == 0 and not provider.failures, (output.stderr, provider.failures)
            result = json.loads(output.stdout)
            assert result["response"] == denied_final and not result["native_effects"] and not ballots
            assert not ledger.status(budget, attempts=True)["attempts"]
            assert "council" not in json.loads(run("turn", "usage", result["turn_id"], "--json").stdout)
            return

        args.extend(("--output-format", "jsonl", "--allowed-tools", "agent_swarm,agent_council" if mixed else "agent_council"))
        if mixed:
            args.append("--swarm")
        if metered:
            args.extend(("--swarm-budget", reviewer_budget))
        if guarded_parent:
            args.extend(("--budget", parent_budget))
        trace = tmp_path / "trace.jsonl"
        if boundary == "seal":
            args += ["--trace-file", str(trace), "--trace-council"]
        turn = cut(workspace, env, profile, args, barrier.is_file, cli=launcher, timeout=120)

        assert len(ballots) == {"seat": 1, "seal": 2}.get(boundary, 0)
        if metered:
            reviewer_charges = ledger.status(reviewer_budget, attempts=True)["attempts"]
            assert len(reviewer_charges) == 4 and all(charge["state"] == "settled" for charge in reviewer_charges)
            assert not ledger.status(budget, attempts=True)["attempts"]
        state = run("turn", "recovery", turn, "--json")
        assert state.returncode == 0, state.stderr
        status = json.loads(state.stdout)
        council = status["private_council"]
        assert council["limit"] == 1 and council["deadline"] > 0
        assert council["started"] == (0 if approval_cut or mixed else 1)
        if mixed:
            assert status["native_decision_stream_bytes"] == 4096
        if guarded_parent:
            usage = json.loads(run("turn", "usage", turn, "--json").stdout)
            stream = usage["native_stream_timing"]
            assert stream["confirmed"] >= 1 and stream["first_tool_fragment"]["measured"] >= 1
        resume = ["--resume-turn", turn, "--output-format", "json"]
        if boundary in ("parent", "seat"):
            child = status["council_child"]
            assert status["recovery"]["kind"] == "recover_council"
            command = status["recovery"]["command"]
            assert command[-5:] == ["council", "resume", child, "--parent-turn", turn]
            [link] = council["pending"]
            assert link == {"council_id": child, "state": "unopened" if boundary == "parent" else "open",
                            "command": ["wairu", *command[-5:]]}
            calls = len(provider.requests)
            partial = json.loads(run("turn", "usage", turn, "--json").stdout)
            assert "council_unavailable" not in partial
            if boundary == "parent":
                assert "council" not in partial
            else:
                assert partial["council"]["council_ids"] == [child]
                assert partial["council"]["states"] == {"settled": 1}
            refused = run(*command[-5:-1], uuid.uuid4().hex)
            assert refused.returncode != 0 and len(provider.requests) == calls
            resumed = run(*command[-5:])
            assert resumed.returncode == 0 and not provider.failures, (resumed.stdout, resumed.stderr, provider.failures)
            sealed = json.loads(run("turn", "recovery", turn, "--json").stdout)
            assert sealed["council_child"] == child and sealed["recovery"]["kind"] == "resume"
            [link] = sealed["private_council"]["pending"]
            assert link == {"council_id": child, "state": "sealed", "command": ["wairu", "--resume-turn", turn]}
        else:
            assert status["recovery"]["kind"] == "resume"
            if boundary == "seal":
                [link] = council["pending"]
                assert link["state"] == "sealed"
            elif approval_cut or mixed:
                assert not council["pending"]
        if approval_cut:
            original = profile.read_bytes()
            profile.write_bytes(original.replace(b"revision=1", b"revision=2")
                                .replace(b'analyst=deepseek:council-analyst', b'analyst=deepseek:unapproved-model'))
        if retired_role:
            assert not journal.streams(str(workspace), "council") and not ledger.status(budget, attempts=True)["attempts"]
            retired = catalog.publish_persona(None, operation_id="retire", persona_id=persona.persona_id,
                                              expected_sha256=persona.sha256, retire=True)
            assert retired.retired
        if mixed:
            resume_trace = ["--trace-file", str(trace), "--trace-council"]
        else:
            resume_trace = []
        output = run(*resume, *resume_trace)
        assert output.returncode == 0 and not provider.failures, (output.stdout, output.stderr, provider.failures)
        result = json.loads(output.stdout)
        assert result["response"] == final
        [effect] = [effect for effect in result["native_effects"] if effect["tool"] == "agent_council"]
        assert effect["state"] == "succeeded" and effect["recovered"] is (boundary in {"parent", "seat", "seal"})
        [delivered] = [call for call in result["tool_calls"] if call["name"] == "agent_council" and call["ok"]]
        assert delivered["effect"] == effect["id"]
        assert set(ballots) == set(seats)
        charges = ledger.status(budget, attempts=True)["attempts"]
        assert len(charges) == 2 and all(charge["state"] == "settled" for charge in charges)
        if metered:
            assert ledger.status(reviewer_budget, attempts=True)["attempts"] == reviewer_charges
        if guarded_parent:
            parents = ledger.status(parent_budget, attempts=True)["attempts"]
            parent_requests = [row for row in provider.requests if prompt in json.dumps(row["body"]["messages"])]
            assert len(parents) == len(parent_requests) and len(parents) >= 4
            assert all(row["state"] == "settled" and row["owner"] == f"darwin-parent/{turn}" for row in parents)
        if mixed:
            assert list(worker_requests.values()) == [2, 2]
            assert [row["tool"] for row in result["native_effects"]] == ["agent_swarm", "agent_council"]
        if boundary == "seal":
            assert challenged_limit
            [blocked] = [call for call in result["tool_calls"] if call["name"] == "agent_council" and not call["ok"]]
            assert not blocked["approved"] and "effect" not in blocked
        if boundary == "seal" or mixed:
            assert list(trace.with_name("trace.jsonl.councils").rglob("*.jsonl"))
        calls = len(provider.requests)
        usage = json.loads(run("turn", "usage", turn, "--json").stdout)
        child = effect["council_id"]
        council_usage = json.loads(run("council", "usage", child).stdout)
        assert usage["council"]["council_ids"] == [child]
        assert usage["council"]["usage_entries"] == 2
        assert question not in json.dumps(usage["council"]) and rationale not in json.dumps(usage["council"])
        for field in ("input_tokens", "output_tokens", "usage_samples"):
            assert usage["council"][field] == council_usage[field]
        assert usage["council"]["spending"]["settled"] == council_usage["settled"]
        assert usage["usage"]["model_attempts"] == result["usage"]["model_attempts"]
        if mixed:
            assert usage["swarm"]["usage_entries"] == 4
        assert json.loads(run(*resume).stdout) == result and len(provider.requests) == calls
