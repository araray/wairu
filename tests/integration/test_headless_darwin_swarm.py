"""Exercise the headless Darwin Swarm through its normal CLI and journal."""

import json
import os
import re
import shlex
import sys
import uuid
from ast import literal_eval
from pathlib import Path
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT_MESSAGE
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.tool_outcomes import SWARM_BATCH_LIMIT_CODE


def test_headless_darwin_scope_blocks_unadvertised_native_proposal(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()
    attempted_write = False

    def respond(body):
        nonlocal attempted_write
        wire = json.dumps(body["messages"])
        if "strategic planning agent" in wire:
            return "1. Inspect the tool scope.\n2. Report the outcome."
        if not attempted_write and body.get("tools"):
            assert {tool["function"]["name"] for tool in body["tools"]} == {"read_file_lines"}
            attempted_write = True
            return "outside-scope", "write_file", {"path": "excluded.txt", "content": "outside scope"}
        if "You are a reflective AI agent" in wire:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
        return "Final Answer: The tool scope was inspected."

    provider.answer = respond
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        result = invoke(workspace, env, profile, "--engine", "darwin", "--tool-scope", "read_file_lines",
                        "--permission-mode", "approve-all", "-p", "Report whether the tool scope can be inspected.",
                        "--output-format", "json", timeout=75)
        assert not provider.failures and attempted_write, (result.stderr, provider.failures)
        assert result.returncode == 0 and json.loads(result.stdout)["response"] == "The tool scope was inspected."
        assert not (workspace / "excluded.txt").exists()


@pytest.mark.parametrize("engine", ["lite", "darwin"])
def test_recorded_parent_fences_a_second_swarm_after_recovery(tmp_path, engine):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "source.txt").write_text("PINNED-ALLOWANCE-LINE\n")
    prompt = "Use the reviewer evidence for this bounded launch exercise."
    answer = "The original reviews settled under the saved Swarm limit."
    proposed_again = False
    provider = Script()

    def respond(body):
        nonlocal proposed_again
        messages = body["messages"]
        wire = "\n".join(str(row["content"]) for row in messages)
        if prompt not in wire:
            assert "EXTRA-ASSIGNMENT" not in wire
            if any(row["role"] == "tool" for row in messages):
                assert "PINNED-ALLOWANCE-LINE" in wire
                return "ORIGINAL REVIEW EVIDENCE GOAL_COMPLETE"
            return "read", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
        if "strategic planning agent" in wire:
            return "1. Run two independent reviewers.\n2. Report their evidence."
        if "You are a reflective AI agent" in wire:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.8"
        if SWARM_BATCH_LIMIT_MESSAGE in wire:
            assert proposed_again
            return "Final Answer: " + answer if engine == "darwin" else answer
        if "ORIGINAL REVIEW EVIDENCE" in wire:
            proposed_again = True
            items = ["EXTRA-ASSIGNMENT", "second-extra"]
        else:
            assert not proposed_again
            items = ["first-original", "second-original"]
        return "same-wire-call-id", "agent_swarm", {
            "description": "Attempt another batch" if proposed_again else "Read the original source",
            "items": items, "prompt_template": "Review only {{item}}.",
            "member_required_reads": [[{"path": "source.txt", "start": 1, "end": 1}]] * 2,
        }

    provider.answer = respond
    host = """
import os
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

write = JournalWriter.record

async def checkpoint(self, command, kind, body, **kwargs):
    sequence = await write(self, command, kind, body, **kwargs)
    if kind == 'batch.closed' and body.get('coding_result'):
        os._exit(74)
    return sequence

JournalWriter.record = checkpoint
main()
"""
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        profile.write_text(profile.read_text() + '\n[wairu.subagents]\nmax_batches_per_turn=3\n'
                           'allow_tools=["read_file_lines"]\n')
        args = ["--engine", engine, "--swarm", "--swarm-require-reads", "--swarm-max-batches", "1",
                "--tool-scope", "agent_swarm", "--allowed-tools", "agent_swarm",
                "-p", prompt, "--output-format", "jsonl"]
        status, expired, out, err = replacement.invoke(
            sys.executable, ["-B", "-c", host, "--config", str(profile), *args], env, workspace, 120,
        )
        assert not expired and status == 74 and not provider.failures, (out, err, provider.failures)
        opened = next(row for line in out.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        result = invoke(workspace, env, profile, "--resume-turn", opened["turn_id"], "--output-format", "json", timeout=100)
        assert result.returncode == 0 and not provider.failures, (result.stdout, result.stderr, provider.failures)
        response = json.loads(result.stdout)
        assert proposed_again and response["response"] == answer
        if engine == "lite":
            events = journal.events(str(workspace), "coding", opened["turn_id"])
            denials = [row["body"]["result"] for row in events if row["kind"] == "tool.result"
                       and row["body"]["result"].get("error_code") == SWARM_BATCH_LIMIT_CODE]
        else:
            denials = [row for row in response["tool_calls"] if row.get("error_code") == SWARM_BATCH_LIMIT_CODE]
        assert len(denials) == 1
        assert journal.streams(str(workspace), "swarm") == [batch]
        shown = invoke(workspace, env, profile, "turn", "show", opened["turn_id"])
        assert shown.returncode == 0, shown.stderr
        assert json.loads(shown.stdout)["swarm_batches"] == {"started": 1, "limit": 1}


@pytest.mark.parametrize("engine", ["lite", "darwin"])
@pytest.mark.parametrize("require_reads", [False, True])
def test_headless_swarm_keeps_scoped_resend_after_a_second_process_cut(tmp_path, engine, require_reads):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source.txt").write_text("WORKER-READ-VERIFIED\n")
    prompt = "Ask the two workers for their saved findings and report both."
    parent_answer = "Both findings reached the original parent."
    required_reads = [[{"path": "source.txt", "start": 1, "end": 1}]] * 2
    worker_calls = []
    provider = Script()

    def respond(body):
        messages = body["messages"]
        wire = json.dumps(messages)
        if any(message["role"] == "user" and prompt in message["content"] for message in messages):
            if body.get("tools"):
                assert {tool["function"]["name"] for tool in body["tools"]} == {"agent_swarm"}
                assert ("member_required_reads" in body["tools"][0]["function"]["parameters"]["required"]) == require_reads
            if "strategic planning agent" in wire:
                return "1. Run the two reviewers.\n2. Report their findings."
            if "Saved worker evidence" in wire and "Recovered worker evidence" in wire:
                if "You are a reflective AI agent" in wire:
                    return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
                return "Final Answer: " + parent_answer if engine == "darwin" else parent_answer
            return "scoped-swarm", "agent_swarm", {
                "description": "Recover both workers", "items": ["originally-saved", "unknown-at-cut"],
                "prompt_template": "Review the assignment {{item}}.",
                **({"member_required_reads": required_reads} if require_reads else {}),
            }
        ordinal = 1 if "Review the assignment originally-saved." in wire else 2
        worker_calls.append(ordinal)
        assert {tool["function"]["name"] for tool in body["tools"]} == {"read_file_lines"}
        if not any(message["role"] == "tool" for message in messages):
            return f"read-{ordinal}", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
        assert "WORKER-READ-VERIFIED" in wire
        return ("Saved worker evidence." if ordinal == 1 else "Recovered worker evidence.") + " GOAL_COMPLETE"

    provider.answer = respond
    host = """
import asyncio
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_streams import RecordedWorkerTurn

write = RecordedWorkerTurn.add
admit = SwarmReceipts.record

async def checkpoint(self, kind, key, **body):
    await write(self, kind, key, **body)
    if os.environ.get('CUT_SWARM') == 'before-recovery':
        if kind == 'turn.closed' and self.worker.member == 1:
            Path('saved-worker').touch()
            await asyncio.Event().wait()
        if kind == 'attempt.started' and self.worker.member == 2:
            while not Path('saved-worker').is_file():
                await asyncio.sleep(.05)
            os._exit(74)

async def record(self, command, kind, body, **options):
    value = await admit(self, command, kind, body, **options)
    if kind == 'batch.resumed' and os.environ.get('CUT_SWARM') == 'after-admission':
        os._exit(76)
    return value

RecordedWorkerTurn.add = checkpoint
SwarmReceipts.record = record
main()
"""
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        profile.write_text(profile.read_text() + '\n[wairu.subagents]\nmax_parallel=2\nallow_tools=["grep", "read_file_lines"]\n'
                           f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')

        def crash(boundary, *args):
            status, expired, out, err = replacement.invoke(
                sys.executable, ["-B", "-c", host, "--config", str(profile), *args],
                {**env, "CUT_SWARM": boundary}, workspace, 90,
            )
            assert not expired, (out, err, provider.failures)
            return status, out, err

        if engine == "lite" and not require_reads:
            refused = invoke(workspace, env, profile, "--engine", "lite", "--swarm", "--tool-scope", "agent_swarm",
                             "-p", prompt, "--allowed-tools", "agent_swarm")
            assert refused.returncode != 0 and "headless Lite Swarm needs a workspace reader" in refused.stderr
            refused = invoke(workspace, env, profile, "--engine", "lite", "--swarm", "--tool-scope", "agent_swarm",
                             "--swarm-readers", "glob", "-p", prompt, "--allowed-tools", "agent_swarm")
            assert refused.returncode != 0 and "Swarm readers unavailable" in refused.stderr
            assert not provider.requests
        scope = ("--tool-scope", "agent_swarm",
                 *(("--swarm-require-reads",) if require_reads else ("--swarm-readers", "read_file_lines")))
        code, out, err = crash("before-recovery", "--engine", engine, "--record-turn", "--swarm", *scope, "-p", prompt,
                               "--allowed-tools", "agent_swarm", "--output-format", "jsonl")
        assert code == 74 and worker_calls == [1, 1], (out, err, provider.failures)
        opened = next(row for line in out.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        turn = opened["turn_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        batch = batch["id"]
        replay = ["--resume-turn", turn, "--output-format", "json"]
        cmd = f"{batch} --generation 1 --member 1 --member 2"
        sent = len(provider.requests)
        status = invoke(workspace, env, profile, "turn", "show", turn)
        assert status.returncode == 0
        assert json.loads(status.stdout)["swarm_readers"] == ["read_file_lines"]
        assert json.loads(status.stdout).get("swarm_require_reads", False) == require_reads
        refused = invoke(workspace, env, profile, *replay, "--swarm-readers", "grep,read_file_lines")
        assert refused.returncode != 0 and "originally recorded --swarm-readers" in (refused.stdout + refused.stderr)
        assert len(provider.requests) == sent
        [opening] = journal.events(str(workspace), "swarm", batch, limit=1)
        assert opening["body"]["policy"]["readers"] == {"read_file_lines": [str(workspace)]}
        if engine == "darwin":
            assert status.returncode == 0 and json.loads(status.stdout)["headless_tool_scope"] == ["agent_swarm"]
            refused = invoke(workspace, env, profile, *replay, "--tool-scope", "agent_swarm,read_file_lines")
            assert "originally recorded Darwin tool scope" in refused.stderr and len(provider.requests) == sent
        refused = invoke(workspace, env, profile, *replay, "--swarm-retry", cmd + " --retry-unknown-member 1")
        assert refused.returncode != 0 and len(provider.requests) == sent, (refused.stdout, refused.stderr)
        before = read_swarm(journal, str(workspace), batch)
        assert before["generation"] == 1
        code, out, err = crash("after-admission", *replay, "--swarm-retry", cmd + " --retry-unknown-member 2")
        assert code == 76 and len(provider.requests) == sent, (out, err, provider.failures)
        armed = read_swarm(journal, str(workspace), batch)
        assert armed["generation"] == 2 and armed["owner_recovery"]
        [admission] = [e["body"] for e in journal.replay(str(workspace), "swarm", batch) if e["kind"] == "batch.resumed"]
        assert admission["retry_unknown"] is False and admission["retry_unknown_members"] == [2]

        if engine == "darwin":
            replay.extend(("--swarm-retry", batch))
        finished = invoke(workspace, env, profile, *replay, timeout=90)
        assert finished.returncode == 0 and not provider.failures, (finished.stdout, finished.stderr, provider.failures)
        final = json.loads(finished.stdout)
        assert final["response"] == parent_answer
        roster = read_swarm(journal, str(workspace), batch)
        assert roster["state"] == "completed" and roster["generation"] == 2
        assert worker_calls == [1, 1, 2, 2]
        assert [row["agent_id"] for row in roster["members"]] == [row["agent_id"] for row in before["members"]]
        if require_reads:
            assert opening["body"]["foreground_required_reads"] is True
            for member in roster["members"]:
                [pinned] = member["required_reads"]
                assert pinned["revision"].startswith("sha256:")
                assert member["result"]["read_evidence"]["verified"] is True


@pytest.mark.parametrize("engine", ["lite", "darwin"])
def test_foreground_swarm_keeps_unread_claims_out_of_parent_feedback(tmp_path, engine):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source.txt").write_text("EXACT-LINE\n")
    prompt = "Delegate two source questions."
    bad_claim = "UNVERIFIED MEASUREMENT"
    provider = Script()

    def respond(body):
        messages = body["messages"]
        wire = json.dumps(messages)
        if any(message["role"] == "user" and prompt in message["content"] for message in messages):
            if "strategic planning agent" in wire:
                return "1. Consult the reviewers.\n2. Summarize their findings."
            if "Required source lines were not verified" in wire:
                assert bad_claim not in wire and "EXACT-LINE" in wire
                if "You are a reflective AI agent" in wire:
                    return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
                return "Final Answer: One finding is verified." if engine == "darwin" else "One finding is verified."
            return "swarm", "agent_swarm", {
                "description": "Read the exact source", "items": ["skip", "repair"],
                "prompt_template": "Handle assignment {{item}}.",
                "member_required_reads": [[{"path": "source.txt", "start": 1, "end": 1}]] * 2,
            }
        if "Handle assignment repair." in wire and "Required evidence is still missing" in wire:
            if any(message["role"] == "tool" for message in messages):
                assert "EXACT-LINE" in wire
                return "EXACT-LINE GOAL_COMPLETE"
            return "read", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
        return f"{bad_claim} GOAL_COMPLETE"

    provider.answer = respond
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        profile.write_text(profile.read_text() + '\n[wairu.subagents]\nmax_parallel=2\nmax_iterations_per_child=2\n'
                           'allow_tools=["read_file_lines"]\n'
                           f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(workspace))}]\n')
        result = invoke(workspace, env, profile, "--engine", engine, "--swarm", "--swarm-require-reads",
                        "--tool-scope", "agent_swarm", "-p", prompt, "--allowed-tools", "agent_swarm",
                        "--output-format", "json", timeout=90)
        assert result.returncode == 0 and not provider.failures, (result.stdout, result.stderr, provider.failures)
        assert json.loads(result.stdout)["response"] == "One finding is verified."
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        skipped, repaired = read_swarm(journal, str(workspace), batch["id"])["members"]
        assert skipped["state"] == "failed"
        assert skipped["result"]["iterations"] == 2
        assert skipped["result"]["error"] == "required_read_evidence_missing"
        assert skipped["result"]["read_evidence"]["verified"] is False
        assert bad_claim not in skipped["result"]["summary"]
        assert repaired["state"] == "completed"
        assert repaired["result"]["iterations"] == 2
        assert repaired["result"]["read_evidence"]["verified"] is True


@pytest.mark.parametrize(
    ("limit", "excerpt_only", "guarded"),
    [(768, False, False), (8192, False, False), (768, True, False), (768, True, True)],
    ids=["omitted-with-reader", "complete-reports", "excerpt", "guarded-excerpt"],
)
def test_darwin_projects_complete_swarm_reports_or_reads_exact_omissions(tmp_path, limit, excerpt_only, guarded):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source.txt").write_text("READ-SOURCE\n")
    prompt = "Use the two exact Swarm reports for this audit."
    reports = {position: f"Reviewer {position} reports. " * 34 + f"FINDING-END-{position}" for position in (1, 2)}
    provider = Script()
    visible_coverage = []
    offsets = []
    answer = "The exact second finding was recovered."

    def respond(body):
        messages = body["messages"]
        history = "\n".join(str(message["content"]) for message in messages)
        if prompt not in history:
            position = 1 if "Review item first." in history else 2
            if any(message["role"] == "tool" for message in messages):
                assert "READ-SOURCE" in history
                return f"{reports[position]} GOAL_COMPLETE"
            return f"lines-{position}", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
        if "strategic planning agent" in history:
            return "1. Get the two independent reports.\n2. Use both reports to answer."
        for match in re.finditer(r'\{\s*"recent_iterations"\s*:', history):
            recent, _ = json.JSONDecoder().raw_decode(history, match.start())
            visible_coverage.extend(row["swarm_report_coverage"] for row in recent["recent_iterations"]
                                    if "swarm_report_coverage" in row)
        if excerpt_only and offsets and any(
            group["excerpts"] for view in visible_coverage for group in view["batches"]
        ):
            assert "FINDING-END-2" not in history
            return f"Final Answer: {answer}"
        if "FINDING-END-2" in history:
            assert reports[2] in history or offsets
            if "You are a reflective AI agent" in history:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return f"Final Answer: {answer}"
        if "Use the sealed reports." in history or offsets:
            assert limit == 768
            unescaped = history.replace('\\"', '"')
            batch = re.search(r"""['"]batch_id['"]:\s*['"]([0-9a-f]{32})""", unescaped)[1]
            if not offsets:
                assert '"omitted_ordinals":[1,2]' in unescaped
                assert reports[1][:200] not in history and reports[2][:200] not in history
                offset = 0
            else:
                offset = int(re.findall(r"""['"]next_offset['"]:\s*(\d+)""", unescaped)[-1])
                assert offset > offsets[-1]
            offsets.append(offset)
            return f"read-{offset}", "read_swarm_report", {"batch_id": batch, "generation": 1, "member": 2, "offset": offset}
        return "checked", "agent_swarm", {
            "description": "Read the source", "items": ["first", "second"], "prompt_template": "Review item {{item}}.",
            "member_required_reads": [[{"path": "source.txt", "start": 1, "end": 1}]] * 2,
        }

    provider.answer = respond
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        profile.write_text(profile.read_text().replace(
            "headless_max_iterations = 6", f"headless_max_iterations = 6\nswarm_report_context_bytes = {limit}\n"
            f"swarm_report_page_bytes = {min(limit, 1800)}",
        ) + '\n[wairu.subagents]\nallow_tools=["read_file_lines"]\n'
            f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(workspace))}]\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(500_000_000, 256) if guarded else None
        result = invoke(workspace, env, profile, "--engine", "darwin", "--swarm", "--swarm-require-reads",
                        "--tool-scope", "agent_swarm,read_swarm_report", "-p", prompt,
                        "--allowed-tools", "agent_swarm", "--output-format", "json",
                        *(("--budget", budget) if budget else ()), timeout=110)
        assert result.returncode == 0 and not provider.failures, (result.stdout, result.stderr, provider.failures)
        payload = json.loads(result.stdout)
        assert payload["response"] == answer
        coverage = payload["swarm_report_coverage"]
        assert coverage["view"] in visible_coverage
        [observed] = coverage["view"]["batches"]
        assert observed["workers"] == observed["workers_completed"] == 2
        assert observed["no_saved_report"] == []
        if excerpt_only:
            assert offsets == [0]
            assert observed["complete"] == []
            [excerpt] = observed["excerpts"]
            assert excerpt["member"] == 2 and 0 < excerpt["next_offset"] < excerpt["report_chars"]
        elif limit == 768:
            assert len(offsets) >= 2
            assert observed["complete"] == [2] and observed["excerpts"] == []
        else:
            assert not offsets
            assert observed["complete"] == [1, 2] and observed["excerpts"] == []
        assert observed["not_visible"] == ([1] if limit == 768 else [])
        [batch] = journal.streams(str(workspace), "swarm")
        assert observed["batch_id"] == batch["id"]
        assert all(member["result"]["read_evidence"]["verified"]
                   for member in read_swarm(journal, str(workspace), batch["id"])["members"])
        shown = invoke(workspace, env, profile, "turn", "show", payload["turn_id"])
        assert shown.returncode == 0 and json.loads(shown.stdout)["swarm_report_coverage"] == coverage
        requests = len(provider.requests)
        charges = ledger.status(budget, attempts=True)["attempts"] if budget else None
        if budget:
            assert charges
            workloads = ledger.status(budget, by_workload=True)["workloads"]
            assert workloads["darwin-parent"]["attempts"] == len(charges)
            assert workloads["darwin-parent"]["held"] == 0
        resumed = invoke(workspace, env, profile, "--resume-turn", payload["turn_id"], "--output-format", "text")
        assert resumed.returncode == 0 and resumed.stdout.strip() == answer
        assert ("Swarm report coverage at decision" in resumed.stderr) == (limit == 768)
        assert len(provider.requests) == requests
        if budget:
            assert ledger.status(budget, attempts=True)["attempts"] == charges


def test_darwin_carries_read_swarm_pages_across_history_and_restart(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "source.txt").write_text("PINNED-LINE\n")
    prompt = "Review the long source report and report both bookends."
    start = "FIRST-REPORT-FACT"
    end = "LAST-REPORT-FACT"
    report = start + " " + "The reviewer documented the exact state. " * 53 + end
    provider = Script()
    offsets = []
    carried = {}
    decoder = json.JSONDecoder()

    def respond(body):
        nonlocal carried
        messages = body["messages"]
        history = "\n".join(str(message["content"]) for message in messages)
        if prompt not in history:
            if any(message["role"] == "tool" for message in messages):
                assert "PINNED-LINE" in history
                return report + " GOAL_COMPLETE"
            return "lines", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
        if "strategic planning agent" in history:
            return "1. Get the report. 2. Read the pages and report the beginning and end."
        latest_page = latest_batch = None
        for match in re.finditer(r'\{\s*"recent_iterations"\s*:', history):
            summary, _ = decoder.raw_decode(history, match.start())
            for row in summary["recent_iterations"]:
                name = (row.get("action") or {}).get("name")
                if existing := row.get("carried_swarm_report_pages"):
                    carried = existing
                if name not in {"agent_swarm", "read_swarm_report"}:
                    continue
                content = (row.get("tool_result") or {}).get("content", "")
                try:
                    data = json.loads(content)
                except ValueError:
                    data = literal_eval(content)
                if name == "agent_swarm":
                    latest_batch = data
                elif "next_offset" in data:
                    latest_page = data
        if latest_page:
            if latest_page["next_offset"] is None:
                assert end in latest_page["summary"]
                assert carried["omitted_page_count"] == 0
                assert any(page["offset"] == 0 and page["summary"].startswith(start) for page in carried["pages"])
                if "You are a reflective AI agent" in history:
                    return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
                return f"Final Answer: {start} and {end}"
            batch, offset = latest_page["batch_id"], latest_page["next_offset"]
        elif latest_batch:
            assert latest_batch["omitted_ordinals"] == [1]
            batch, offset = latest_batch["batch_id"], 0
        else:
            return "swarm", "agent_swarm", {
                "description": "Read the approved source", "items": ["source.txt"],
                "prompt_template": "Review {{item}}.",
                "member_required_reads": [[{"path": "source.txt", "start": 1, "end": 1}]],
            }
        offsets.append(offset)
        return f"page-{offset}", "read_swarm_report", {"batch_id": batch, "generation": 1, "member": 1, "offset": offset}

    provider.answer = respond
    host = """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording
from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_PAGE

original = DarwinRecording.checkpoint
saved = 0

async def stop_after_four_pages(self, **kwargs):
    global saved
    await original(self, **kwargs)
    if SWARM_REPORT_PAGE in kwargs["extra"]:
        saved += 1
        if saved == 4:
            os._exit(74)

DarwinRecording.checkpoint = stop_after_four_pages
main()
"""
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        profile.write_text(profile.read_text().replace(
            "headless_max_iterations = 6", "headless_max_iterations = 11\n"
            "swarm_report_context_bytes = 768\nswarm_report_page_bytes = 650\n"
            "headless_resume_snapshot = {max_iterations = 2}\n",
        ).replace("headless_max_model_attempts = 12", "headless_max_model_attempts = 20")
            + '\n[wairu.subagents]\nallow_tools=["read_file_lines"]\n')
        args = ["--engine", "darwin", "--swarm", "--swarm-require-reads", "--tool-scope", "agent_swarm,read_swarm_report",
                "-p", prompt, "--allowed-tools", "agent_swarm", "--output-format", "jsonl"]
        status, expired, out, err = replacement.invoke(
            sys.executable, ["-B", "-c", host, "--config", str(profile), *args], env, workspace, 110,
        )
        assert not expired and status == 74 and not provider.failures, (out, err, provider.failures)
        assert len(offsets) == 4
        opened = next(row for line in out.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        result = invoke(workspace, env, profile, "--resume-turn", opened["turn_id"], "--output-format", "json", timeout=100)
        assert result.returncode == 0 and not provider.failures, (result.stdout, result.stderr, provider.failures)
        assert json.loads(result.stdout)["response"] == f"{start} and {end}"
        assert offsets[0] == 0 and offsets == sorted(set(offsets)) and len(offsets) > 4
        status = invoke(workspace, env, profile, "turn", "show", opened["turn_id"])
        assert status.returncode == 0
        turn = json.loads(status.stdout)
        assert turn["swarm_report_carry_bytes"] == 8192
        assert turn["last_swarm_report_page"]["offset"] == offsets[-1]
        coverage = turn["swarm_report_coverage"]
        assert coverage == json.loads(result.stdout)["swarm_report_coverage"]
        [observed] = coverage["view"]["batches"]
        assert observed["complete"] == [1] and observed["excerpts"] == []


@pytest.mark.parametrize("boundary", [
    "parent", "parent-tools", "partial", "retained", "finished", "closed-unsealed", "seal", "stream-seal", "denied",
])
def test_headless_darwin_recovers_its_original_swarm(tmp_path, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    files = {"alpha.txt": "ALPHA-VERIFIED-631", "beta.txt": "BETA-VERIFIED-817"}
    for name, text in files.items():
        (workspace / name).write_text(text + "\n", encoding="utf-8")
    prompt = "Ask two independent reviewers to check the evidence and report both findings."
    assignment = "Review only "
    entered = {name: 0 for name in files}
    per_member_tools = boundary == "parent-tools"
    parent_calls = 0
    provider = Script()
    parallel = Event()

    def respond(body):
        nonlocal parent_calls
        messages = body["messages"]
        wire = json.dumps(messages)
        names = {tool["function"]["name"] for tool in body.get("tools", ())}
        if any(message["role"] == "user" and prompt in message["content"] for message in messages):
            parent_calls += 1
            if "strategic planning agent" in wire:
                return "1. Run both reviewers.\n2. Report the evidence."
            if parent_calls == 2:
                assert "agent_swarm" in names
                return "assign-reviews", "agent_swarm", {
                    "description": "Two independent file checks",
                    "items": list(files), "prompt_template": assignment + "{{item}}.",
                    **({"member_tool_schema_eager": [["read_file_lines"], []]} if per_member_tools else {}),
                }
            if boundary == "denied":
                assert "denied by approval policy" in wire or "denied at the saved approval" in wire
            else:
                assert all(value in wire for value in files.values())
                assert "assign-reviews" not in wire or "Executed agent_swarm" in wire
            if "You are a reflective AI agent" in wire:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return "Final Answer: Delivered the recorded review outcome."
        [name] = [name for name in files if assignment + name in wire]
        assert names <= {"read_file_lines", "find_tools"} and prompt not in wire
        entered[name] += 1
        discovery = per_member_tools and name == "beta.txt"
        if discovery and entered[name] == 1:
            assert names == {"find_tools"}
            return "find-reader", "find_tools", {"names": ["read_file_lines"]}
        if entered[name] == (2 if discovery else 1):
            assert "read_file_lines" in names
            call = "same-reader-id", "read_file_lines", {"path": name, "limit": 1}
            if boundary != "seal":
                return call
            if all(entered.values()):
                parallel.set()

            def respond_after_sibling():
                assert parallel.wait(15)
                return call

            return respond_after_sibling
        assert entered[name] == (3 if discovery else 2)
        assert files[name] in json.dumps(replacement.native_feedback(messages, "same-reader-id"))
        assert all(value not in wire for other, value in files.items() if other != name)
        return f"Verified {files[name]}\nGOAL_COMPLETE"

    provider.answer = respond
    barrier = tmp_path / "interrupted"
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_receipts import SwarmReceipts

write = JournalWriter.record
record_swarm = SwarmReceipts.record

async def publish(self, command, kind, body, **kwargs):
    if {boundary!r} == 'retained' and kind == 'member.result' and body['ordinal'] == 1:
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    if {boundary!r} == 'closed-unsealed' and kind == 'batch.closed' and body.get('coding_result'):
        await record_swarm(self, command, kind, {{key: value for key, value in body.items() if key != 'coding_result'}}, **kwargs)
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return await record_swarm(self, command, kind, body, **kwargs)

async def checkpoint(self, command, kind, body, **kwargs):
    sequence = await write(self, command, kind, body, **kwargs)
    effect = body.get('darwin_effect') or {{}}
    if ({boundary!r} in ('parent', 'parent-tools') and kind == 'darwin.checkpoint'
            and effect.get('swarm') and effect['state'] == 'started'
            or {boundary!r} == 'partial' and kind == 'member.result' and body['ordinal'] == 1
            or {boundary!r} == 'finished' and kind == 'member.result' and body['ordinal'] == 2
            or {boundary!r} in ('seal', 'stream-seal') and kind == 'batch.closed' and body.get('coding_result')):
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return sequence

JournalWriter.record = checkpoint
SwarmReceipts.record = publish
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        with profile.open("a") as settings:
            if boundary == "stream-seal":
                settings.write("headless_stream_decision_bytes = 4096\n")
            settings.write(f'\n[wairu.subagents]\nmax_parallel={2 if boundary == "seal" else 1}'
                           '\nallow_tools=["read_file_lines"]\n')
            if per_member_tools:
                settings.write('tool_schema_budget=1200\ntool_search_exact_names=true\n')
        args = ["--engine", "darwin", "--swarm", "-p", prompt]

        def run(*options):
            return invoke(workspace, env, profile, *options, timeout=90)

        if boundary == "denied":
            output = run(*args, "--output-format", "json")
            assert output.returncode == 0 and not provider.failures, (output.stderr, provider.failures)
            final = json.loads(output.stdout)
            assert final["response"] == "Delivered the recorded review outcome."
            assert not any(entered.values()) and not final["native_effects"]
            return

        args.extend(("--allowed-tools", "agent_swarm", "--output-format", "jsonl"))
        if boundary == "stream-seal":
            args.extend(("--trace-file", str(tmp_path / "trace.jsonl"), "--trace-workers"))
        turn = cut(workspace, env, profile, args, barrier.is_file, cli=launcher, timeout=120)
        assert list(entered.values()) == {"parent": [0, 0], "parent-tools": [0, 0], "partial": [2, 0], "retained": [2, 0],
                                          "finished": [2, 2], "closed-unsealed": [2, 2], "seal": [2, 2],
                                          "stream-seal": [2, 2]}[boundary]
        status = json.loads(run("turn", "recovery", turn, "--json").stdout)
        expected = {"parent": "recover_swarm", "parent-tools": "recover_swarm",
                    "partial": "review_swarm", "retained": "review_swarm"}
        assert status["recovery"]["kind"] == expected.get(boundary, "resume")
        resume = ["--resume-turn", turn, "--output-format", "json"]
        batch = status["swarm_batch"]
        calls = len(provider.requests)
        if boundary in {"finished", "closed-unsealed"}:
            assert "seals the finished Swarm" in status["recovery"]["detail"]
            report = json.loads(run("swarm", "recovery", batch).stdout)
            [choice] = report["choices"]
            assert choice["action"] == "settle_parent" and choice["members"] == []
            assert len(provider.requests) == calls
        if boundary in {"parent", "parent-tools"}:
            refused = run(*resume, "--swarm-retry", uuid.uuid4().hex)
            assert refused.returncode != 0 and len(provider.requests) == calls
            original_profile = profile.read_bytes()
            try:
                profile.write_bytes(original_profile.replace(b'max_parallel=1', b'max_parallel=2'))
                refused = run(*resume, "--swarm-retry", batch)
                assert "Darwin tool authority changed" in refused.stderr and len(provider.requests) == calls
            finally:
                profile.write_bytes(original_profile)
            if per_member_tools:
                profile.write_bytes(original_profile.replace(b'tool_schema_budget=1200', b'tool_schema_budget=0'))
            resume.extend(("--swarm-retry", batch))
        if boundary in {"partial", "retained"}:
            report = json.loads(run("swarm", "recovery", batch).stdout)
            assert report["parent_turn"] == turn and report["parent_surface"] == "headless"
            if boundary == "retained":
                [saved_worker] = report["choices"]
                assert saved_worker["action"] == "settle_parent" and saved_worker["members"] == [1]
                result = run(*shlex.split(saved_worker["command"])[1:])
                assert result.returncode == 0, result.stderr
                roster = json.loads(result.stdout)
                assert roster["state"] == "open" and roster["generation"] == 1
                assert roster["members"][0]["result"]["summary"] == f"Verified {files['alpha.txt']}"
                assert len(provider.requests) == calls
                report = json.loads(run("swarm", "recovery", batch).stdout)
            [choice] = [row for row in report["choices"] if row["action"] == "resume" and not row["retry_unknown"]]
            assert choice["members"] == [2]
            reviewed = shlex.split(choice["command"])
            assert reviewed[1:3] == ["--resume-turn", turn]
            resume.extend(reviewed[3:])
        output = run(*resume)
        assert output.returncode == 0 and not provider.failures, (output.stdout, output.stderr, provider.failures)
        final = json.loads(output.stdout)
        assert final["response"] == "Delivered the recorded review outcome."
        [effect] = final["native_effects"]
        assert effect["tool"] == "agent_swarm" and effect["state"] == "succeeded" and effect["recovered"]
        [swarm] = [call for call in final["tool_calls"] if call["name"] == "agent_swarm"]
        assert swarm["recovered"] and swarm["ok"] and swarm["effect"] == effect["id"]
        journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
        saved = read_swarm(journal, str(workspace), batch)
        assert all(member["state"] == "completed" for member in saved["members"])
        if per_member_tools:
            assert saved["worker_tool_schema"]["member_tool_schema_eager"] == [["read_file_lines"], []]
        if boundary == "stream-seal":
            assert list((tmp_path / "trace.jsonl.workers").rglob("*.jsonl"))
            assert provider.requests[1]["body"].get("stream") is True
        assert list(entered.values()) == ([2, 3] if per_member_tools else [2, 2])
        calls = len(provider.requests)
        assert json.loads(run(*resume[:4]).stdout) == final and len(provider.requests) == calls


@pytest.mark.parametrize("mode", ["direct", "budgeted", "parent-route", "insufficient-budget"])
def test_headless_darwin_pins_the_reviewer_route_and_budget(tmp_path, mode):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    findings = {"alpha.txt": "PINNED-ALPHA-559", "beta.txt": "PINNED-BETA-706"}
    for name, finding in findings.items():
        (workspace / name).write_text(f"{finding}\n")
    prompt = "Check both receipts through the admitted reviewers."
    denied = mode == "insufficient-budget"
    final = "The budget blocked both reviewer requests." if denied else "Both receipts were independently verified."
    budgeted = mode != "direct"
    inherits = mode == "parent-route"
    reviewed = dict.fromkeys(findings, 0)
    proposed = False
    parent = Script()
    reviewer = Script()
    reassigned = Script()
    reassigned.answer = lambda body: pytest.fail("A changed reviewer endpoint received a model request.")

    def review(body):
        messages = body["messages"]
        wire = json.dumps(messages)
        assert prompt not in wire and body["model"] == replacement.MODEL
        assert bool(body.get("stream")) is budgeted
        assert {tool["function"]["name"] for tool in body.get("tools", ())} <= {"read_file_lines"}
        [name] = [name for name in findings if f"Inspect only {name}" in wire]
        reviewed[name] += 1
        if reviewed[name] == 1:
            return "read-receipt", "read_file_lines", {"path": name, "limit": 1}
        assert reviewed[name] == 2 and findings[name] in json.dumps(replacement.native_feedback(messages, "read-receipt"))
        assert all(finding not in wire for other, finding in findings.items() if other != name)
        return f"Verified {findings[name]}\nGOAL_COMPLETE"

    def respond(body):
        nonlocal proposed
        wire = json.dumps(body["messages"])
        if prompt not in wire:
            assert inherits
            return review(body)
        if "strategic planning agent" in wire:
            return "1. Ask both reviewers.\n2. Return their findings."
        if not proposed:
            proposed = True
            return "review-receipts", "agent_swarm", {
                "description": "Confirm both receipts", "items": list(findings), "prompt_template": "Inspect only {{item}}.",
            }
        if denied:
            assert "workspace budget could not reserve the reviewer requests" in wire and "budget_denied" in wire
        else:
            assert all(finding in wire for finding in findings.values())
        if "You are a reflective AI agent" in wire:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
        return f"Final Answer: {final}"

    parent.answer = respond
    reviewer.answer = review
    marker = tmp_path / "interrupted"
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record

async def checkpoint(self, command, kind, body, **kwargs):
    sequence = await record(self, command, kind, body, **kwargs)
    effect = body.get('darwin_effect') or {{}}
    if ({budgeted!r} and kind == 'member.result' and body['ordinal'] == 1
            or not {budgeted!r} and kind == 'darwin.checkpoint' and effect.get('swarm') and effect['state'] == 'started'):
        Path({str(marker)!r}).touch()
        await asyncio.Event().wait()
    return sequence

JournalWriter.record = checkpoint
main()
"""]
    with replacement.serve(parent) as parent_url, replacement.serve(reviewer) as reviewer_url, \
            replacement.serve(reassigned) as changed_url:
        env, profile = profile_for(tmp_path, parent_url)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(1_000_000 if denied else 500_000_000, 256) if budgeted else None
        with profile.open("a") as config:
            config.write(f"""
[providers.reviewer]
type="deepseek"
base_url="{reviewer_url}/v1"
api_key="{replacement.KEY}"
default_model="{replacement.MODEL}"
thinking="disabled"
[wairu.subagents]
max_parallel=1
allow_tools=["read_file_lines"]
""")
        args = ["--engine", "darwin", "--swarm", "-p", prompt,
                "--allowed-tools", "agent_swarm", "--output-format", "jsonl"]
        if not inherits:
            args.extend(("--swarm-route", f"reviewer:{replacement.MODEL}?effort=none"))
        if budgeted:
            args.extend(("--swarm-budget", budget))
        def run(*options):
            return invoke(workspace, env, profile, *options, timeout=90)

        if denied:
            args[args.index("jsonl")] = "json"
            answer = run(*args)
            assert answer.returncode == 0 and not parent.failures, (answer.stdout, answer.stderr, parent.failures)
            assert json.loads(answer.stdout)["response"] == final
            assert not ledger.status(budget, attempts=True)["attempts"] and not reviewer.requests
            return

        turn = cut(workspace, env, profile, args, marker.is_file, cli=launcher, timeout=120)
        assert list(reviewed.values()) == ([2, 0] if budgeted else [0, 0])
        calls = len(parent.requests), len(reviewer.requests)
        report = json.loads(run("turn", "recovery", turn, "--json").stdout)
        instance = "deepseek" if inherits else "reviewer"
        suffix = "" if inherits else "?effort=none"
        assert report["swarm_reviewer"] == {
            "route": f"{instance}/{replacement.MODEL}{suffix}", "budget_id": budget, "guarded": budgeted,
        }
        batch = report["swarm_batch"]
        resume = ["--resume-turn", turn, "--output-format", "json"]
        if budgeted:
            assert report["recovery"]["kind"] == "review_swarm"
            details = json.loads(run("swarm", "recovery", batch).stdout)
            [choice] = [row for row in details["choices"] if row["action"] == "resume" and not row["retry_unknown"]]
            assert choice["members"] == [2]
            resume.extend(shlex.split(choice["command"])[3:])
            original_charges = ledger.status(budget, attempts=True)["attempts"]
            assert len(original_charges) == 2 and all(charge["state"] == "settled" for charge in original_charges)
        else:
            assert report["recovery"]["kind"] == "recover_swarm"
            resume.extend(("--swarm-retry", batch))

        if not inherits:
            original = profile.read_text()
            profile.write_text(original.replace(reviewer_url, changed_url))
            refused = run(*resume)
            assert refused.returncode != 0 and "recorded default worker route changed" in refused.stderr.lower()
            assert calls == (len(parent.requests), len(reviewer.requests)) and not reassigned.requests
            profile.write_text(original)
        answer = run(*resume)
        assert answer.returncode == 0 and not (parent.failures or reviewer.failures), (
            answer.stdout, answer.stderr, parent.failures, reviewer.failures,
        )
        result = json.loads(answer.stdout)
        assert result["response"] == final and list(reviewed.values()) == [2, 2]
        assert len(reviewer.requests) == (0 if inherits else 4)
        saved = read_swarm(journal, str(workspace), batch)
        assert all(member["state"] == "completed" for member in saved["members"])
        [manifest] = journal.events(str(workspace), "swarm", batch, limit=1)
        opening = manifest["body"]
        assert opening.get("budget_id") == budget
        assert all(route["instance"] == instance and route["destination_revision"] for route in opening["member_routes"])
        if budgeted:
            charges = ledger.status(budget, attempts=True)["attempts"]
            assert charges[:2] == original_charges
            assert len(charges) == 4 and all(charge["state"] == "settled" for charge in charges)
        calls = len(parent.requests), len(reviewer.requests)
        assert json.loads(run(*resume[:4]).stdout) == result
        assert calls == (len(parent.requests), len(reviewer.requests)) and not reassigned.requests
