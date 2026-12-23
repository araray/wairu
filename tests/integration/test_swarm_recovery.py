"""Kill a coordinator between real child turns and recover from its committed roster."""

import asyncio
import json
import multiprocessing
import os
import shlex
import signal
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.swarm import LocalSwarm
from wairu.repl.commands import REPLCommandHandler
from wairu.sessions.journal import CoordinatorBusy, JournalConflict, SessionJournal
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm, swarm_parent_report
from wairu.sessions.swarm_retry import read_retry, request_retry
from wairu.sessions.tool_dispatch import ToolDispatcher


@pytest.mark.parametrize(("engine", "cut", "guarded"), [
    ("lite", False, False), ("darwin", False, False), ("lite", True, False), ("darwin", False, True),
])
def test_swarm_reports_the_failed_provider_request_from_its_receipt(tmp_path, engine, cut, guarded):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script

    private_detail = "fixture-only private provider detail"

    class RejectedRequest(Script):
        def answer(self, body):
            if len(self.requests) == 1:
                return "read-notes", "read_file_lines", {"path": "notes.txt"}
            if len(self.requests) == 2:
                return fixture.HttpFailure(401, {"message": private_detail, "code": "invalid_api_key"})
            return "Final Answer: Saved evidence verified. GOAL_COMPLETE"

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("Saved evidence.\n")
    fixture.git(workspace, "init", "-qb", "main")
    fixture.git(workspace, "add", ".")
    fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "source")

    with fixture.serve(script := RejectedRequest()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        config = Path(flags[1])
        config.write_text(config.read_text().replace('thinking="disabled"', 'thinking="disabled"\nmax_retries=0')
                          + f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n"
                          + '\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n')

        def invoke(*args, expected=0, program=None):
            entry, prefix = ((sys.executable, ["-B", "-c", program]) if program
                             else (Path(sys.executable).with_name("wairu"), []))
            code, expired, out, err = fixture.invoke(entry, [*prefix, *flags[:2], *args], env, workspace, 65)
            assert not expired and code == expected and not script.failures, (out, err, script.failures)
            assert private_detail.encode() not in out + err
            return out

        args = ["swarm", "run", "--task", "Read the notes and report the evidence.", "--model", f"deepseek:{fixture.MODEL}"]
        if engine == "darwin":
            assignment = json.loads(invoke("worktree", "create", str(tmp_path / "worker"), "--target", "main",
                                           "--owns", "notes.txt"))["assignment"]
            args.extend(["--worktree", f"1={assignment}", "--member-engine", "1=darwin"])
        if guarded:
            budget = json.loads(invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256"))["budget_id"]
            args.extend(["--budget", budget])
        if cut:
            invoke(*args, expected=76, program="""
import os
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts

original = SwarmReceipts.member_event
async def cut(self, ordinal, result, **options):
    if result is not None:
        os._exit(76)
    await original(self, ordinal, result, **options)

SwarmReceipts.member_event = cut
main()
""")
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            [entry] = journal.streams(str(workspace), "swarm")
            batch = entry["id"]
        else:
            report = json.loads(invoke(*args))
            batch = report["batch_id"]
            result = report["members"][0]["result"]
            if not guarded:
                assert "Authentication rejected (HTTP 401)" in result["error"]
            assert result["tools_used"] == ["read_file_lines"]

        [member] = json.loads(invoke("swarm", "status", batch))["members"]
        assert member["state"] == ("started" if cut else "failed")
        failure = member["provider_failure"]
        assert failure["diagnosis"] == {"kind": "authentication", "status_code": 401}
        expected_outcome = "unconfirmed" if guarded else "failed"
        assert (failure["generation"], failure["step"], failure["instance"], failure["model"], failure["outcome"]) == (
            1, 1, "deepseek", fixture.MODEL, expected_outcome,
        )
        recovery_report = json.loads(invoke("swarm", "recovery", batch))
        [worker] = recovery_report["workers"]
        assert worker["provider_failure"] == failure
        recovery = invoke("swarm", "recovery", batch, "--text")
        assert b"Authentication rejected (HTTP 401)" in recovery and failure["turn_id"].encode() in recovery

        timeline = json.loads(invoke("swarm", "timeline", batch, "--member", "1"))
        [receipt] = [event for event in timeline["worker_events"]
                     if event.get("provider_diagnostics", {}).get("failure")]
        assert (receipt["turn_id"], receipt["sequence"], receipt["step"], receipt["provider_diagnostics"]["failure"]) == (
            failure["turn_id"], failure["attempt_sequence"], failure["step"], failure["diagnosis"],
        )
        assert len(script.requests) == 2
        if engine == "darwin":
            assert worker["retry_unknown"] is True
            [check, resend] = recovery_report["choices"]
            assert check["action"] == resend["action"] == "resume"
            assert check["retry_unknown"] is False and resend["retry_unknown"] is True
            if guarded:
                checked = json.loads(invoke(*shlex.split(check["command"])[1:], expected=1))
                assert checked["members"][0]["state"] == "failed" and len(script.requests) == 2
                report_after_check = json.loads(invoke("swarm", "recovery", batch))
                [resend] = [choice for choice in report_after_check["choices"] if choice["retry_unknown"]]

            resumed = json.loads(invoke(*shlex.split(resend["command"])[1:]))
            assert resumed["state"] == "completed" and len(script.requests) == 3
            assert resumed["generation"] == (3 if guarded else 2)
            assert "provider_failure" not in resumed["members"][0]
            recovered = json.loads(invoke("swarm", "timeline", batch, "--member", "1"))["worker_events"]
            [read] = [event for event in recovered if event["kind"] == "tool.result"]
            [grant] = [event for event in recovered if event["kind"] == "attempt.owner_retry"]
            assert read["turn_id"] == grant["turn_id"] == failure["turn_id"]


def test_operator_resumes_a_saved_worker_and_grants_resend_only_to_its_sibling(tmp_path):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script

    class Review(Script):
        def answer(self, body):
            return "Reviewed. GOAL_COMPLETE"

    host = """
import asyncio
import json
import os
from pathlib import Path
from wairu.cli.main import next_main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

save = RecordedWorkerTurn.add
async def cut(self, kind, key, **body):
    await save(self, kind, key, **body)
    worker = self.worker
    if kind == 'turn.closed' and worker.member == 2:
        Path('saved-worker').touch()
        await asyncio.Event().wait()
    if kind == 'attempt.started' and worker.member == 3:
        while True:
            with worker.journal.transaction() as db:
                completed = db.execute(
                    "SELECT body FROM events WHERE stream=? AND kind='member.result'", (worker.batch,),
                ).fetchall()
            if Path('saved-worker').exists() and any(json.loads(row[0])['ordinal'] == 1 for row in completed):
                os._exit(76)
            await asyncio.sleep(.05)

RecordedWorkerTurn.add = cut
next_main()
"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + "\n[wairu.subagents]\nmax_parallel=3\n")

        def invoke(*args, program=None):
            entry, prefix = (sys.executable, ["-B", "-c", program]) if program else (Path(sys.executable).with_name("wairu"), [])
            code, expired, out, err = fixture.invoke(entry, [*prefix, *flags[:2], *args], env, workspace, 65)
            assert not expired, (out, err, script.failures)
            return code, out, err

        code, out, err = invoke("swarm", "run", "--task", "Finished", "--task", "Saved reply",
                                "--task", "Interrupted reply", "--model", f"deepseek:{fixture.MODEL}", program=host)
        assert code == 76 and len(script.requests) == 2, (out, err, script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        selection = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "2", "--member", "3")
        code, out, err = invoke(*selection, "--retry-unknown-member", "2")
        assert code and len(script.requests) == 2, (out, err)
        assert read_swarm(journal, str(workspace), batch["id"])["generation"] == 1
        code, out, err = invoke("swarm", "recovery", batch["id"])
        assert code == 0, err
        [combined] = [choice for choice in json.loads(out)["choices"] if "retry_unknown_members" in choice]
        assert combined["members"] == [2, 3] and combined["retry_unknown_members"] == [3]
        code, out, err = invoke(*shlex.split(combined["command"])[1:])
        assert code == 0 and len(script.requests) == 3 and not script.failures, (out, err, script.failures)
        assert "Interrupted reply" in script.requests[-1]["body"]["messages"][-1]["content"]
        report = json.loads(out)
        assert report["state"] == "completed" and report["generation"] == 2
        assert [member.get("generation", 1) for member in report["members"]] == [1, 2, 2]
        [resume] = [row["body"] for row in journal.events(str(workspace), "swarm", batch["id"])
                    if row["kind"] == "batch.resumed"]
        assert resume["retry_unknown"] is False and resume["retry_unknown_members"] == [3]


@pytest.mark.parametrize(("measurement", "boundary", "input_limit"), [
    ("native", "live", 8000), ("native", "restart", 8000), ("native", "exhausted", 8000),
    ("preparation", "restart", 8000), ("preparation", "exhausted", 8000),
    ("native", "restart", "model-window"), ("native", "exhausted", "model-window"),
])
def test_guarded_lite_pool_retains_a_native_feedback_input_refusal(tmp_path, measurement, boundary, input_limit):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.spending import BudgetLedger

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "report.txt").write_text("Verified observation.\n")

    class Review(Script):
        def answer(self, body):
            if len(self.requests) == 1:
                assert self.requests[-1]["path"] == "/v1/chat/completions"
                return "read", "read_file_lines", {"path": "report.txt", "limit": 1}
            assert self.requests[-1]["path"] == "/peer/v1/chat/completions"
            [call, result] = fixture.native_feedback(body["messages"], "read")
            assert call == ("call", "read_file_lines") and "Verified observation." in result[1]
            return "Reviewed the saved observation. GOAL_COMPLETE"

    host = """
import os
from dataclasses import replace
from pathlib import Path
from llmcore.context.recovery import ContextRecoveryDispatch
from llmcore.memory.manager import MemoryManager
from wairu.cli.main import next_main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

native_check = ContextRecoveryDispatch.check
def check(self, body, **kwargs):
    if self.instance == 'deepseek' and any(row['role'] == 'tool' for row in body['messages']):
        assert not Path('preparation-limit').is_file(), 'mandatory context reached native dispatch'
        self = replace(self, context_window=900)
    return native_check(self, body, **kwargs)

prepare_context = MemoryManager.prepare_context
async def prepare(self, **kwargs):
    if (Path('preparation-limit').is_file() and kwargs['provider_name'] == 'deepseek'
            and kwargs.get('required_tool_result_ids')):
        kwargs['local_context_limit'] = 900
    return await prepare_context(self, **kwargs)

add = RecordedWorkerTurn.add
async def record(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'attempt.pool_input_refused' and Path('cut').is_file():
        os._exit(74)

ContextRecoveryDispatch.check = check
MemoryManager.prepare_context = prepare
RecordedWorkerTurn.add = record
next_main()
"""
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        setting = f"worker_pool_input_limit={json.dumps(input_limit)}"
        config = profile.read_text() + (
            f'{setting}\n'
            'compact_tool_annotations=false\n'
            '\n[routing]\nreroute_on_context_overflow=true\n'
            '\n[providers.peer]\ntype="deepseek"\napi_key="fixture"\n'
            f'default_model="{fixture.MODEL}"\nbase_url="{endpoint}/peer/v1"\n'
            '\n[routing.pools.review]\nstrategy="priority"\n'
            f'targets=["deepseek:{fixture.MODEL}", "deepseek:{fixture.MODEL}#peer"]\n'
        )
        if boundary == "exhausted":
            config += "max_attempts=1\n"
        if input_limit == "model-window" and boundary == "restart":
            config = config.replace('default_provider="deepseek"', 'default_provider="unavailable-default"', 1)
        profile.write_text(config)
        cutoff = workspace / "cut"
        if boundary != "live":
            cutoff.touch()
        if measurement == "preparation":
            (workspace / "preparation-limit").touch()

        def invoke(*args):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-c", host, *flags[:2], *args], env, workspace, 65,
            )
            assert not expired, (output, error)
            return code, output, error

        code, output, error = invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")
        assert code == 0, error
        budget = json.loads(output)["budget_id"]
        code, output, error = invoke(
            "swarm", "run", "--task", "Read report.txt and review the observation.",
            "--model", "pool:review", "--budget", budget,
        )
        assert code == (0 if boundary == "live" else 74), (output, error, script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        if boundary != "live":
            assert len(script.requests) == 1, (output, error, script.failures)
            code, output, error = invoke("swarm", "recovery", batch["id"])
            assert code == 0, error
            [offer] = json.loads(output)["workers"]
            assert offer["action"] == "resume" and offer["retry_unknown"] is False
            assert offer["pool_input_preflight"]["instance"] == "deepseek"
            if measurement == "preparation":
                assert offer["pool_input_preflight"]["preparation_source"] == "tool_feedback"
            cutoff.unlink()
            profile.write_text(config.replace(setting, "worker_pool_input_limit=0"))
            code, output, error = invoke("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        [stream] = journal.streams(str(workspace), "swarm-turn")
        events = list(journal.replay(str(workspace), "swarm-turn", stream["id"]))
        assert events[0]["body"]["pool_input_limit"] == input_limit
        [refusal] = [event for event in events if event["kind"] == "attempt.pool_input_refused"]
        proof = refusal["body"]["rejection"]
        assert refusal["body"]["step"] == 1 and proof["context_window"] == 900
        if input_limit == "model-window":
            assert proof["input_limit"] == max(0, proof["context_window"] - proof["reserved_tokens"])
        if measurement == "preparation":
            from wairu.sessions.trace_timeline import format_timeline_entry, project_coding_timeline

            assert proof["preparation_source"] == "tool_feedback" and "input_bytes" not in proof
            projected = project_coding_timeline(events)[0][refusal["seq"]]
            assert projected["context_preparation_source"] == "tool_feedback"
            assert "Required input overflow during preparation" in format_timeline_entry(projected)
        assert sum(event["kind"] == "tool.result" for event in events) == 1
        [member] = read_swarm(journal, str(workspace), batch["id"])["members"]
        if boundary == "exhausted":
            assert len(script.requests) == 1 and member["state"] == "failed", (code, output, error)
            state = "context_feedback_overflow" if measurement == "preparation" else "context_request_overflow"
            assert member["result"]["error"].startswith(f"{state}:")
            [stop] = [event for event in events if event["kind"] == "attempt.not_sent"]
            assert stop["body"]["pool_refusal_sequence"] == refusal["seq"]
        else:
            assert code == 0 and len(script.requests) == 2 and not script.failures, (output, error, script.failures)
            assert member["result"]["summary"] == "Reviewed the saved observation."
        balance = BudgetLedger(journal, str(workspace)).status(budget, attempts=True)
        assert balance["held"] == 0
        assert [row["state"] for row in balance["attempts"]] == ["settled"] * len(script.requests)
        code, output, error = invoke("swarm", "usage", batch["id"], "--attempts", "--member", "1")
        assert code == 0, error
        reason = "phase_preparation_limit" if measurement == "preparation" else "phase_input_limit"
        [unsent] = [row for row in json.loads(output)["attempts"] if row.get("reason") == reason]
        assert unsent["state"] == "not_sent" and unsent["configured_instance"] == "deepseek"


@pytest.mark.parametrize("boundary", [
    "unsent-pool", "earlier-hold", "preparation", "combined", "multiple", "multiple-history", "multiple-exhausted",
    "multiple-exhausted-finalize",
])
def test_guarded_lite_pool_reopens_a_smaller_worker_request(tmp_path, boundary):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.spending import BudgetLedger

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    preparation = boundary == "preparation"
    multiple = boundary.startswith("multiple")
    second_history = boundary == "multiple-history"
    exhausted = boundary.startswith("multiple-exhausted")
    interrupted_stop = boundary == "multiple-exhausted-finalize"
    combined = boundary == "combined" or multiple
    prior_charge = boundary == "earlier-hold"
    archive = workspace / "archive.txt"
    archive.write_text("ARCHIVE-FACT-7 Settled background evidence.\n" + "Settled background evidence.\n" * 119)
    current = "Current result 42."
    if preparation or combined:
        current += " " * 550 + "PAGE-CHECK-42" + " words" * (540 if combined else 300)
    (workspace / "current.txt").write_text(current + "\n")
    if multiple:
        (workspace / "final.txt").write_text("Final observation. " + "word " * 116 + "FINAL-CHECK-7 " + " noise" * 2000)
    assignment = "Read the archive, check the current result, and report both."

    class Review(Script):
        def answer(self, body):
            messages = body["messages"]
            request = self.requests[-1]
            step = len(self.requests)
            if step == 1:
                return "archive", "read_file_lines", {"path": "archive.txt", "limit": 120}
            if step == 2:
                [call, result] = fixture.native_feedback(messages, "archive")
                assert call == ("call", "read_file_lines") and "Settled background evidence" in result[1]
                return "current", "read_file_lines", {"path": "current.txt", "limit": 1}
            if (preparation or combined) and step == 4:
                [call, result] = fixture.native_feedback(messages, "next-page")
                assert call == ("call", "read_file_lines") and "PAGE-CHECK-42" in result[1]
                if multiple:
                    return "final", "read_file_lines", {"path": "final.txt", "limit": 1, "max_chars": 20000}
                return "Reviewed the current result. GOAL_COMPLETE"
            if multiple and step == 5:
                [call, result] = fixture.native_feedback(messages, "final")
                page = json.loads(result[1])
                assert call == ("call", "read_file_lines") and "ARCHIVE-FACT-7" in json.dumps(messages)
                if second_history:
                    assert "FINAL-CHECK-7" in result[1] and not page.get("compacted")
                    return "Reviewed both results. GOAL_COMPLETE"
                assert page["compacted"] and "FINAL-CHECK-7" not in result[1]
                assert page["next_read"]["expected_revision"] == page["revision"]
                return "last-page", "read_file_lines", page["next_read"]
            if multiple and step == 6:
                [call, result] = fixture.native_feedback(messages, "last-page")
                assert call == ("call", "read_file_lines") and "FINAL-CHECK-7" in result[1]
                return "Reviewed both results. GOAL_COMPLETE"
            assert step == 3
            if prior_charge:
                assert request["path"] == "/v1/chat/completions"
                return fixture.HttpFailure(429, {"message": "rate limit", "code": "rate_limit"})
            assert request["path"] == "/peer/v1/chat/completions"
            [call, result] = fixture.native_feedback(messages, "current")
            assert call == ("call", "read_file_lines") and "Current result 42." in result[1]
            assert assignment in json.dumps(messages)
            if preparation or combined:
                page = json.loads(result[1])
                assert page["compacted"] and page["next_read"]["expected_revision"] == page["revision"]
                assert "PAGE-CHECK-42" not in result[1]
                if combined:
                    assert not fixture.native_feedback(messages, "archive")
                    assert "ARCHIVE-FACT-7" in json.dumps(messages)
                return "next-page", "read_file_lines", page["next_read"]
            assert not fixture.native_feedback(messages, "archive")
            return "Reviewed the current result. GOAL_COMPLETE"

    host = """
import os
from dataclasses import replace
from pathlib import Path
from llmcore.context.native_input import measure_native_input
from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch
from llmcore.memory import context_builder
from wairu.cli.main import next_main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

native_check = ContextRecoveryDispatch.check
def check(self, body, **kwargs):
    pending = next((row.get('tool_call_id') for row in reversed(body['messages']) if row['role'] == 'tool'), None)
    if (pending in ('current', 'final')
            and not (self.instance == 'deepseek' and Path('earlier-hold').exists())):
        evidence = Path(f'{self.instance}-{pending}-window')
        if not evidence.exists():
            measured = native_check(replace(self, policy=ContextRecovery()), body, **kwargs)
            allowance = measured.input_tokens - 1
            if pending == 'final' and not Path('second-history').exists():
                allowance = measured.input_tokens - 1500
            elif pending == 'current' and Path('combined').exists():
                messages = body['messages']
                # Give each single-change control the smallest possible payload
                # for the part it can change. The real projections are larger.
                no_history = [row for row in messages if row['role'] == 'system' or row is messages[-1]
                              or row.get('tool_call_id') == 'current'
                              or any(call.get('id') == 'current' for call in row.get('tool_calls', []))]
                no_feedback = [{**row, 'content': ''} if row.get('tool_call_id') == 'current' else row for row in messages]
                allowance = min(measure_native_input({**body, 'messages': rows})[0]
                                for rows in (no_history, no_feedback)) - 1
            evidence.write_text(str(allowance + measured.reserved_tokens))
        self = replace(self, context_window=int(evidence.read_text()))
    return native_check(self, body, **kwargs)

build_context = context_builder.build_context_payload
async def prepare(**kwargs):
    required = kwargs['required_tool_result_ids']
    if not any(row.id in required and row.tool_call_id == 'current' for row in kwargs['session'].messages):
        return await build_context(**kwargs)
    evidence = Path('preparation-window')
    if not evidence.exists():
        full = await build_context(**kwargs)
        reserved = full.max_tokens_for_model - full.available_context_tokens
        evidence.write_text(str(full.mandatory_input_tokens + reserved - 1))
    return await build_context(**{**kwargs, 'max_model_tokens': int(evidence.read_text())})

record = RecordedWorkerTurn.add
async def stop(self, kind, key, **body):
    await record(self, kind, key, **body)
    if kind == 'context.retry.prepared' and (
        Path('interrupt').exists() or (body['step'] == 4 and Path('interrupt-second').exists())
    ):
        os._exit(74)
    if kind == 'turn.closed' and Path('interrupt-close').exists():
        os._exit(74)
    if kind == 'context.retry.stopped' and Path('interrupt-stop').exists():
        os._exit(74)

if Path('preparation').exists():
    context_builder.build_context_payload = prepare
else:
    ContextRecoveryDispatch.check = check
RecordedWorkerTurn.add = stop
next_main()
"""
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        config = profile.read_text() + (
            'worker_pool_input_limit="model-window"\n'
            '\n[routing]\nreroute_on_context_overflow=true\n'
            '\n[providers.peer]\ntype="deepseek"\napi_key="fixture"\n'
            f'default_model="{fixture.MODEL}"\nbase_url="{endpoint}/peer/v1"\n'
            '\n[routing.pools.review]\nstrategy="priority"\n'
            f'targets=["deepseek:{fixture.MODEL}", "deepseek:{fixture.MODEL}#peer"]\n'
            '\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\nreactive=true\n'
        )
        if multiple:
            config += f"max_context_retries={1 if exhausted else 2}\n"
        profile.write_text(config)
        (workspace / ("earlier-hold" if prior_charge else "interrupt")).touch()
        if preparation:
            (workspace / "preparation").touch()
        if combined:
            (workspace / "combined").touch()
        if second_history:
            (workspace / "second-history").touch()

        def invoke(*args):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", host, *flags[:2], *args], env, workspace, 75,
            )
            assert not expired, (output, error)
            return code, output, error

        code, output, error = invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")
        assert code == 0, error
        budget = json.loads(output)["budget_id"]
        code, output, error = invoke("swarm", "run", "--task", assignment, "--model", "pool:review", "--budget", budget)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        if prior_charge:
            assert code != 74 and len(script.requests) == 3, (code, error, script.failures)
        else:
            assert code == 74 and len(script.requests) == 2, (code, error, script.failures)
            if not preparation:
                archive.write_text("The archive changed after the crash.\n")
            profile.write_text(config.replace('worker_pool_input_limit="model-window"', "worker_pool_input_limit=0")
                               .replace("max_context_retries=2", "max_context_retries=1"))
            (workspace / "interrupt").unlink()
            if multiple and not exhausted:
                (workspace / "interrupt-second").touch()
            if interrupted_stop:
                (workspace / "interrupt-stop").touch()
            code, output, error = invoke("swarm", "resume", batch["id"], "--member", "1", "--generation", "1")
            if interrupted_stop:
                assert code == 74 and len(script.requests) == 4, (output, error, script.failures)
                code, output, error = invoke("swarm", "recovery", batch["id"], "--member", "1")
                assert code == 0, error
                [member] = json.loads(output)["workers"]
                assert member["action"] == "resume" and member["retry_unknown"] is False
                assert member["context_stop"]["code"] == "retry_exhausted"
                code, output, error = invoke("swarm", "recovery", batch["id"])
                assert code == 0, error
                recovery = json.loads(output)
                [choice] = recovery["choices"]
                assert choice["action"] == "settle" and choice["members"] == [1]
                code, output, error = invoke("swarm", "resume", batch["id"], "--settle", "--generation", "2",
                                             "--at", str(recovery["through_seq"]))
                assert code == 0, error
                [member] = json.loads(output)["members"]
                assert member["result"]["usage"]["metered_calls"] == 4
            if multiple and not exhausted:
                assert code == 74 and len(script.requests) == 4, (output, error, script.failures)
                (workspace / "interrupt-second").unlink()
                if second_history:
                    (workspace / "interrupt-close").touch()
                code, output, error = invoke("swarm", "resume", batch["id"], "--member", "1", "--generation", "2")
                if second_history:
                    assert code == 74 and len(script.requests) == 5, (output, error, script.failures)
                    [handoff_stream] = journal.streams(str(workspace), "coding-context")
                    assert handoff_stream["tail"] == 1
                    (workspace / "interrupt-close").unlink()
                    code, output, error = invoke("swarm", "resume", batch["id"], "--member", "1", "--generation", "3")
            if exhausted:
                assert (code == 0 if interrupted_stop else code != 0) and len(script.requests) == 4, (output, error, script.failures)
                code, output, error = invoke("swarm", "recovery", batch["id"])
                assert code == 0, error
                recovery = json.loads(output)
                [member] = recovery["workers"]
                assert member["action"] is None and member["context_stop"]["request_not_sent"]
                assert not any(choice["action"] in {"resume", "restart"} for choice in recovery["choices"])
                code, _, error = invoke("swarm", "resume", batch["id"], "--member", "1",
                                        "--generation", str(recovery["generation"]), "--retry-unknown")
                assert code != 0 and b"terminal context stop" in error and len(script.requests) == 4
            else:
                assert code == 0 and json.loads(output)["state"] == "completed", (output, error, script.failures)
                assert len(script.requests) == (5 if second_history else 6 if multiple else 4 if preparation or combined else 3)
        assert not script.failures

        [turn] = journal.streams(str(workspace), "swarm-turn")
        events = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))
        refused = [event for event in events if event["kind"] == "attempt.pool_input_refused"]
        assert [event["body"]["rejection"]["instance"] for event in refused[:2]] == (["peer"] if prior_charge else ["deepseek", "peer"])
        assert len(refused) == (4 if multiple else 1 if prior_charge else 2)
        retries = [event for event in events if event["kind"] == "context.retry.prepared"]
        if prior_charge:
            assert not retries
            [blocked] = [event["body"] for event in events if event["kind"] == "recovery.blocked"]
            assert blocked["state"] == "budget_unconfirmed"
        else:
            retry, *later = retries
            rejected, *later_refusals = [event for event in events if event["kind"] == "attempt.context_rejected"]
            assert rejected["body"]["pool_refusal_sequence"] == refused[1]["seq"]
            assert retry["body"]["rejection_sequence"] == rejected["seq"]
            if preparation:
                assert rejected["body"]["rejection"]["preparation_source"] == "tool_feedback"
            if preparation or combined:
                assert set(retry["body"]["feedback"]) == {"current"}
            if combined:
                assert retry["body"]["handoff"]["source_ids"]
            if multiple:
                [second_refusal] = later_refusals
                assert second_refusal["body"]["pool_refusal_sequence"] == refused[-1]["seq"]
                if exhausted:
                    assert not later
                    [stop] = [event for event in events if event["kind"] == "context.retry.stopped"]
                    assert stop["body"]["step"] == 4 and stop["body"]["code"] == "retry_exhausted"
                else:
                    [second_retry] = later
                    assert second_retry["body"]["rejection_sequence"] == second_refusal["seq"]
                    [resumed] = [event["body"] for event in events if event["kind"] == "attempt.started"
                                 and event["body"].get("context_retry_sequence") == second_retry["seq"]
                                 and event["body"]["step"] == 4]
                    if second_history:
                        previous_sources = retry["body"]["handoff"]["source_ids"]
                        current_sources = second_retry["body"]["handoff"]["source_ids"]
                        assert previous_sources == current_sources[:len(previous_sources)]
                        assert len(current_sources) > len(previous_sources) and "context_handoff_sequence" not in resumed
                    else:
                        assert set(second_retry["body"]["feedback"]) == {"final"} and "handoff" not in second_retry["body"]
                        assert resumed["context_handoff_sequence"] == retry["seq"]
                    expected = second_retry if second_history else retry
                    [handoff_stream] = journal.streams(str(workspace), "coding-context")
                    [published] = list(journal.replay(str(workspace), "coding-context", handoff_stream["id"]))
                    assert published["kind"] == "context.compacted"
                    assert published["body"]["source_ids"] == expected["body"]["handoff"]["source_ids"]
            else:
                assert not later and not later_refusals
            if not exhausted:
                assert events[-1]["kind"] == "turn.closed"
        ledger = BudgetLedger(journal, str(workspace)).status(budget, attempts=True)
        expected = ["settled"] * len(script.requests)
        if prior_charge:
            expected[-1] = "unknown"
        assert [row["state"] for row in ledger["attempts"]] == expected
        assert bool(ledger["held"]) == prior_charge
        code, output, error = invoke("swarm", "usage", batch["id"], "--attempts", "--member", "1")
        assert code == 0, error
        reason = "phase_preparation_limit" if preparation else "phase_input_limit"
        unsent = [row for row in json.loads(output)["attempts"] if row.get("reason") == reason]
        assert len(unsent) == len(refused) and all(row["state"] == "not_sent" for row in unsent)


@pytest.mark.parametrize("boundary", ["before-result", "after-result"])
def test_stopped_lite_writer_keeps_an_exportable_edit_and_settles_offline(tmp_path, boundary):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.spending import BudgetLedger

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    checkout = tmp_path / "writer"
    baseline = "original\n" + "Earlier evidence for the source.\n" * 128
    (workspace / "source.txt").write_text(baseline)
    fixture.git(workspace, "init", "-b", "main")
    fixture.git(workspace, "add", "source.txt")
    fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-m", "Seed the source")

    class Writer(Script):
        def answer(self, wire):
            if len(self.requests) == 1:
                return "read", "read_file_lines", {"path": "source.txt", "limit": 128}
            assert len(self.requests) == 2, "The stopped edit feedback reached a model"
            _, result = fixture.native_feedback(wire["messages"], "read")
            assert json.loads(result[1])["revision"] == byte_revision(baseline.encode())
            return "edit", "patch_file", {"path": "source.txt", "old_string": "original", "new_string": "edited",
                                          "expected_revision": byte_revision(baseline.encode())}

    host = """
import os
import sys
from dataclasses import replace
from llmcore.api import LLMCore
from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch
from wairu.cli.main import next_main
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = ContextRecoveryDispatch.check
def check(self, body, **kwargs):
    if any(row.get('tool_call_id') == 'edit' for row in body['messages']):
        measured = original(replace(self, policy=ContextRecovery()), body, **kwargs)
        self = replace(self, context_window=measured.reserved_tokens + 128)
    return original(self, body, **kwargs)

save = SwarmReceipts.record
async def stop(self, command, kind, body, **kwargs):
    await save(self, command, kind, body, **kwargs)
    if kind == 'member.result' and os.environ.get('WAIRU_TEST_INTERRUPT_RESULT') == 'after-result':
        os._exit(74)

record = RecordedWorkerTurn.add
async def stop_before_result(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'context.retry.stopped' and os.environ.get('WAIRU_TEST_INTERRUPT_RESULT') == 'before-result':
        os._exit(74)

if os.environ.get('WAIRU_TEST_NO_PROVIDER'):
    async def refuse_clients(*args, **kwargs):
        raise AssertionError('The stopped Swarm recovery tried to construct a model client')
    LLMCore.create = refuse_clients
if os.environ.get('WAIRU_TEST_FAIL_OFFLINE_CLOSE'):
    append = SessionJournal.append_in_transaction
    def fail_close(self, db, **event):
        if event['kind'] == 'batch.closed':
            os._exit(73)
        return append(self, db, **event)
    SessionJournal.append_in_transaction = fail_close
if os.environ.get('WAIRU_TEST_PAUSE_DURING_SETTLEMENT'):
    from wairu.sessions import swarm_receipts
    from wairu.sessions.swarm_control import set_dispatch_hold

    read_swarm = swarm_receipts.read_swarm
    def pause_after_read(journal, workspace, batch, **kwargs):
        roster = read_swarm(journal, workspace, batch, **kwargs)
        if roster['state'] == 'open' and 'dispatch_paused_at' not in roster:
            set_dispatch_hold(journal, workspace, batch, roster['generation'], pause=True)
        return roster
    swarm_receipts.read_swarm = pause_after_read
ContextRecoveryDispatch.check = check
SwarmReceipts.record = stop
RecordedWorkerTurn.add = stop_before_result
next_main()
"""
    script = Writer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile = Path(flags[1])
        with profile.open("a") as settings:
            settings.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
                           '\n[wairu.swarm_compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\n'
                           'direct_input_window_preflight=true\n')

        def invoke(*args, expected=0):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", host, *flags[:2], *args], env, workspace, 75,
            )
            assert not expired and (code == expected if expected is not None else code != 0), (output, error)
            return output, error

        assignment = json.loads(invoke("worktree", "create", str(checkout), "--target", "main",
                                       "--owns", "source.txt")[0])["assignment"]
        budget = json.loads(invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")[0])["budget_id"]
        env["WAIRU_TEST_INTERRUPT_RESULT"] = boundary
        invoke("swarm", "run", "--task", "Edit source.txt as directed.", "--worktree", f"1={assignment}",
               "--model", f"deepseek:{fixture.MODEL}", "--budget", budget, expected=74)
        del env["WAIRU_TEST_INTERRUPT_RESULT"]
        env["WAIRU_TEST_NO_PROVIDER"] = "1"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [stream] = journal.streams(str(workspace), "swarm")
        batch = stream["id"]
        report = json.loads(invoke("swarm", "recovery", batch)[0])
        [writer] = report["workers"]
        needs_result = boundary == "before-result"
        assert writer["action"] == ("settle" if needs_result else None) and writer["context_stop"]["request_not_sent"]
        assert writer["context_stop"]["step"] == 2
        assert [option["action"] for option in report["choices"]] == ["settle"]
        command = ("swarm", "resume", batch, "--generation", "1", "--settle", "--at", str(report["through_seq"]))
        if needs_result:
            assert report["choices"][0]["members"] == [1]
        env["WAIRU_TEST_PAUSE_DURING_SETTLEMENT"] = "1"
        _, pause_error = invoke(*command, expected=2)
        del env["WAIRU_TEST_PAUSE_DURING_SETTLEMENT"]
        assert b"dispatch hold changed" in pause_error
        paused = json.loads(invoke("swarm", "recovery", batch)[0])
        assert paused["through_seq"] == report["through_seq"] and "dispatch_paused" in paused["blockers"]
        assert json.loads(invoke("swarm", "continue", batch, "--generation", "1")[0])["paused_at"] is None
        env["WAIRU_TEST_FAIL_OFFLINE_CLOSE"] = "1"
        invoke(*command, expected=73)
        del env["WAIRU_TEST_FAIL_OFFLINE_CLOSE"]
        assert json.loads(invoke("swarm", "recovery", batch)[0]) == report
        finished = json.loads(invoke(*command)[0])
        assert finished["state"] == "partial" and finished["members"][0]["state"] == "failed"
        result = finished["members"][0]["result"]
        assert result["recovery_state"] == "context_recovery_stopped" and result["worktree_writes"] == 1
        assert result["tools_used"] == ["read_file_lines", "patch_file"]
        assert json.loads(invoke(*command)[0])["through_seq"] == finished["through_seq"]
        timeline = json.loads(invoke("swarm", "timeline", batch, "--member", "1")[0])
        [outcome] = [row for row in timeline["batch_events"] if row["kind"] == "member.result"]
        if needs_result:
            assert outcome["recovered_context_stop"] == {
                "turn_id": writer["context_stop"]["turn_id"], "sequence": writer["context_stop"]["sequence"],
            }
        else:
            assert "recovered_context_stop" not in outcome
        recovery_text = invoke("swarm", "recovery", batch, "--text")[0].decode()
        assert "Tools executed · read_file_lines, patch_file" in recovery_text
        assert "Worktree edits recorded before the stop · 1" in recovery_text
        assert "Model step 3" in recovery_text
        assert f"wairu swarm diff {batch} 1 --generation 1 --patch" in recovery_text
        patch = invoke("swarm", "diff", batch, "1", "--generation", "1", "--patch")[0]
        assert b"-original\n+edited\n" in patch
        patch_path = tmp_path / "writer.patch"
        patch_path.write_bytes(patch)
        fixture.git(workspace, "apply", "--check", str(patch_path))
        assert (checkout / "source.txt").read_text() == baseline.replace("original", "edited", 1)
        (checkout / "source.txt").write_text("Operator replacement\n")
        _, error = invoke("swarm", "diff", batch, "1", "--generation", "1", "--patch", expected=None)
        assert b"recorded post-image" in error
        ledger = BudgetLedger(journal, str(workspace)).status(budget, attempts=True)
        assert [row["state"] for row in ledger["attempts"]] == ["settled", "settled"]
        assert len(script.requests) == 2 and not script.failures


@pytest.mark.parametrize("all_stopped", [False, True], ids=["unfinished-sibling", "two-local-stops"])
def test_offline_settlement_requires_a_terminal_boundary_for_each_worker(tmp_path, all_stopped):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.spending import BudgetLedger

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for path in ("left.txt", "right.txt"):
        (workspace / path).write_text(f"{path}: " + "Long evidence. " * 500 + "\n")

    class Review(Script):
        def answer(self, wire):
            user = "\n".join(row["content"] for row in wire["messages"] if row["role"] == "user")
            [path] = [file for file in ("left.txt", "right.txt") if file in user]
            return f"read-{path}", "read_file_lines", {"path": path, "limit": 1}

    host = """
import asyncio
import os
from dataclasses import replace
from llmcore.api import LLMCore
from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch
from wairu.cli.main import next_main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

check = ContextRecoveryDispatch.check
def narrow(self, body, **kwargs):
    if any((row.get('tool_call_id') or '').startswith('read-') for row in body['messages']):
        measured = check(replace(self, policy=ContextRecovery()), body, **kwargs)
        self = replace(self, context_window=measured.reserved_tokens + 128)
    return check(self, body, **kwargs)

count = 0
record = RecordedWorkerTurn.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if os.environ.get('TEST_EXPECTED_STOPS') == '1' and self.worker.member == 2 and kind == 'attempt.started':
        await asyncio.Future()
    if kind == 'context.retry.stopped':
        global count
        count += 1
        if count == int(os.environ['TEST_EXPECTED_STOPS']):
            os._exit(74)
        await asyncio.Future()

if os.environ.get('TEST_NO_PROVIDER'):
    create = LLMCore.create
    async def open_store(*args, **kwargs):
        assert kwargs.get('require_default_provider') is False
        assert kwargs.get('startup_providers') == ()
        return await create(*args, **kwargs)
    LLMCore.create = open_store
RecordedWorkerTurn.add = stop
ContextRecoveryDispatch.check = narrow
next_main()
"""
    script = Review()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        expected_stops = 2 if all_stopped else 1
        env["TEST_EXPECTED_STOPS"] = str(expected_stops)
        with Path(flags[1]).open("a") as profile:
            profile.write('\n[wairu.swarm_compaction]\nauto="literal"\nreactive=true\n'
                          'direct_input_window_preflight=true\n')

        def invoke(*args, expected=0):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", host, *flags[:2], *args], env, workspace, 75,
            )
            assert not expired and (code == expected if expected is not None else code != 0), (output, error)
            return output, error

        budget = json.loads(invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")[0])["budget_id"]
        invoke("swarm", "run", "--task", "Read left.txt and report the evidence.",
               "--task", "Read right.txt and report the evidence.", "--model", f"deepseek:{fixture.MODEL}",
               "--budget", budget, expected=74)
        env["TEST_NO_PROVIDER"] = "1"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        key = batch["id"]
        recovery = json.loads(invoke("swarm", "recovery", key)[0])
        cursor = recovery["through_seq"]
        settle = ("swarm", "resume", key, "--generation", "1", "--settle", "--at", str(cursor))
        if all_stopped:
            [choice] = recovery["choices"]
            assert choice["action"] == "settle" and choice["members"] == [1, 2]
            output, _ = invoke(*settle)
            done = json.loads(output)
            assert done["state"] == "partial" and done["through_seq"] == cursor + 3
            assert [row["result"]["tools_used"] for row in done["members"]] == [["read_file_lines"]] * 2
            assert json.loads(invoke(*settle)[0]) == done
        else:
            assert not any(choice["action"] == "settle" for choice in recovery["choices"])
            assert recovery["workers"][0]["context_stop"]["request_not_sent"]
            _, error = invoke(*settle, expected=None)
            assert b"unfinished results" in error
            assert json.loads(invoke("swarm", "recovery", key)[0])["through_seq"] == cursor
        ledger = BudgetLedger(journal, str(workspace)).status(budget, attempts=True)
        assert [row["state"] for row in ledger["attempts"]] == ["settled"] * expected_stops
        assert len(script.requests) == expected_stops and not script.failures


@pytest.mark.parametrize("cut", ["before_completion", "before_publication", "with_pending_sibling"])
def test_recover_a_completed_swarm_worker_without_a_provider(tmp_path, cut):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.spending import BudgetLedger

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "report.txt").write_text("Verified source line.\n")
    (workspace / "cut").write_text(cut)
    expected_result = workspace / "finished.json"

    class Review(Script):
        def answer(self, wire):
            if cut == "with_pending_sibling" and len(self.requests) == 3:
                assert "Wait before the first provider request." in json.dumps(wire["messages"])
                return "read-sibling", "read_file_lines", {"path": "report.txt", "offset": 1, "limit": 1}
            if cut == "with_pending_sibling" and len(self.requests) == 4:
                call, result = fixture.native_feedback(wire["messages"], "read-sibling")
                assert call == ("call", "read_file_lines") and "Verified source line." in result[1]
                return "Finished the sibling review. GOAL_COMPLETE"
            if len(self.requests) == 1:
                assert "Read report.txt" in json.dumps(wire["messages"])
                return "read", "read_file_lines", {"path": "report.txt", "offset": 1, "limit": 1}
            assert len(self.requests) == 2
            call, result = fixture.native_feedback(wire["messages"], "read")
            assert call == ("call", "read_file_lines") and "Verified source line." in result[1]
            return "Read the verified source line. GOAL_COMPLETE"

    host = """
import asyncio
import json
import os
from pathlib import Path
from llmcore.api import LLMCore
from wairu.cli.main import next_main
from wairu.sessions.swarm_receipts import SwarmReceipts

cut = Path('cut').read_text()
sibling = asyncio.Event()
record = SwarmReceipts.record
member_event = SwarmReceipts.member_event

async def before_result(self, ordinal, result, **kwargs):
    if Path('finished.json').exists():
        return await member_event(self, ordinal, result, **kwargs)
    if cut == 'with_pending_sibling' and ordinal == 2 and result is None:
        await member_event(self, ordinal, result, **kwargs)
        sibling.set()
        await asyncio.Future()
    if cut == 'before_completion' and result is not None and result.ok:
        os._exit(74)
    return await member_event(self, ordinal, result, **kwargs)

async def before_publication(self, command, kind, body, **kwargs):
    if kind == 'member.result' and body['ordinal'] == 1 and body['result']['ok']:
        if cut == 'with_pending_sibling':
            await sibling.wait()
        Path('finished.json').write_text(json.dumps(body['result']))
        os._exit(74)
    return await record(self, command, kind, body, **kwargs)

if os.environ.get('TEST_NO_PROVIDER'):
    create = LLMCore.create
    async def open_store(*args, **kwargs):
        assert kwargs.get('require_default_provider') is False
        assert kwargs.get('startup_providers') == ()
        return await create(*args, **kwargs)
    LLMCore.create = open_store
else:
    SwarmReceipts.record = before_publication
    SwarmReceipts.member_event = before_result
next_main()
"""
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        config = Path(flags[1])
        config.write_text(config.read_text().replace(
            f'api_key="{fixture.KEY}"', 'api_key_env_var="WAIRU_SWARM_TEST_KEY"',
        ))
        env["WAIRU_SWARM_TEST_KEY"] = fixture.KEY

        def invoke(*args, expected=0):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", host, *flags[:2], *args], env, workspace, 40,
            )
            assert not expired and (code == expected if expected is not None else code != 0), (output, error)
            return output, error

        budget = json.loads(invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")[0])["budget_id"]
        extra = ("--task", "Wait before the first provider request.") if cut == "with_pending_sibling" else ()
        invoke("swarm", "run", "--task", "Read report.txt and report the evidence.", *extra,
               "--require-workspace-read", "report.txt:1-1",
               "--model", f"deepseek:{fixture.MODEL}", "--budget", budget, expected=74)
        del env["WAIRU_SWARM_TEST_KEY"]
        env["TEST_NO_PROVIDER"] = "1"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        key = batch["id"]
        ledger = BudgetLedger(journal, str(workspace))
        paid = ledger.status(budget, attempts=True)["attempts"]
        assert [row["state"] for row in paid] == ["settled", "settled"]
        recovery = json.loads(invoke("swarm", "recovery", key)[0])
        cursor = recovery["through_seq"]
        assert not any(row["kind"] == "member.result" for row in journal.replay(str(workspace), "swarm", key))
        settle = ("swarm", "resume", key, "--generation", "1", "--settle", "--at", str(cursor))
        if cut == "before_completion":
            assert not expected_result.exists()
            assert not any(choice["action"] == "settle" for choice in recovery["choices"])
            done = json.loads(invoke(*settle)[0])
            assert done["generation"] == 1 and done["state"] == "completed"
            assert done["through_seq"] == cursor + 2
            [worker] = done["members"]
            assert worker["result"]["summary"] == "Read the verified source line."
            assert worker["result"]["read_evidence"]["verified"]
            assert json.loads(invoke(*settle)[0]) == done
        else:
            assert recovery["choices"][0]["action"] == "settle" and recovery["choices"][0]["members"] == [1]
            if cut == "with_pending_sibling":
                assert b"settle" in invoke("swarm", "resume", key, "--generation", "1", "--member", "2",
                                           expected=None)[1]
                done = json.loads(invoke(*settle)[0])
                assert done["state"] == "open" and done["members"][1]["state"] == "started"
                assert done["through_seq"] == cursor + 1
            else:
                with journal.write_receipts() as db:
                    saved = db.execute("SELECT digest FROM swarm_completed_members WHERE batch=?", (key,)).fetchone()["digest"]
                    db.execute("UPDATE swarm_completed_members SET digest='changed' WHERE batch=?", (key,))
                assert b"failed verification" in invoke(*settle, expected=None)[1]
                assert read_swarm(journal, str(workspace), key)["through_seq"] == cursor
                with journal.write_receipts() as db:
                    db.execute("UPDATE swarm_completed_members SET digest=? WHERE batch=?", (saved, key))
                (workspace / "report.txt").write_text("A newer revision the finished worker never saw.\n")
                done = json.loads(invoke("swarm", "resume", key, "--generation", "1")[0])
                assert done["state"] == "completed" and done["through_seq"] == cursor + 2
            assert done["members"][0]["result"] == json.loads(expected_result.read_text())
            assert done["members"][0]["result"]["read_evidence"]["verified"]
            assert json.loads(invoke(*settle)[0]) == done
            timeline = json.loads(invoke("swarm", "timeline", key)[0])["batch_events"]
            [started] = [row for row in timeline if row["kind"] == "member.started" and row["member"] == 1]
            [published] = [row for row in timeline if row["kind"] == "member.result"]
            assert published["retained_completion"] == {"start_sequence": started["sequence"], "settled_from": cursor}
            with journal.transaction() as db:
                assert not db.execute("SELECT 1 FROM swarm_completed_members WHERE batch=?", (key,)).fetchone()
        assert ledger.status(budget, attempts=True)["attempts"] == paid
        assert len(script.requests) == 2 and not script.failures
        if cut == "with_pending_sibling":
            del env["TEST_NO_PROVIDER"]
            env["WAIRU_SWARM_TEST_KEY"] = fixture.KEY
            resumed = json.loads(invoke("swarm", "resume", key, "--generation", "1", "--member", "2")[0])
            assert resumed["generation"] == 2 and resumed["state"] == "completed"
            assert resumed["members"][0] == done["members"][0]
            assert resumed["members"][1]["result"]["summary"] == "Finished the sibling review."
            assert len(script.requests) == 4 and not script.failures


@pytest.mark.parametrize("transport", ["buffered", "stream", "guarded", "preparation", "vllm"])
def test_direct_lite_worker_recovers_from_a_local_input_refusal(tmp_path, transport):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.spending import BudgetLedger

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    # The measured preparation window must also fit the native adapter's tool framing on retry.
    trailing_words = 500 if transport == "preparation" else 300
    (workspace / "report.txt").write_text("Start " + "word " * 119 + "OMITTED-VERIFY-42 " + "word " * trailing_words + "\n")
    task = "Inspect report.txt and quote the marker from its saved page."

    class Reviewer(Script):
        def answer(self, body):
            messages = body["messages"]
            assert task in json.dumps(messages)
            if len(self.requests) == 1:
                return "first", "read_file_lines", {"path": "report.txt", "limit": 1}
            if len(self.requests) == 2:
                [call, result] = fixture.native_feedback(messages, "first")
                page = json.loads(result[1])
                assert call == ("call", "read_file_lines") and page["compacted"]
                assert "OMITTED-VERIFY-42" not in result[1]
                assert page["next_read"]["expected_revision"] == page["revision"]
                return "page", "read_file_lines", page["next_read"]
            assert len(self.requests) == 3
            [call, result] = fixture.native_feedback(messages, "page")
            assert call == ("call", "read_file_lines") and "OMITTED-VERIFY-42" in result[1]
            return "Verified OMITTED-VERIFY-42. GOAL_COMPLETE"

    host = """
import os
from dataclasses import replace
from pathlib import Path
from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch
from llmcore.memory import context_builder
from wairu.cli.main import next_main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = ContextRecoveryDispatch.check
def check(self, body, **kwargs):
    if len(body['messages']) > 1 and body['messages'][-2].get('tool_call_id') == 'first':
        path = Path('serving-window')
        if not path.exists():
            measured = original(replace(self, policy=ContextRecovery()), body, **kwargs)
            path.write_text(str(measured.input_tokens + measured.reserved_tokens - 1))
        self = replace(self, context_window=int(path.read_text()))
    return original(self, body, **kwargs)

prepare = context_builder.build_context_payload
async def use_preparation_window(**kwargs):
    required = kwargs['required_tool_result_ids']
    if not any(msg.id in required and msg.tool_call_id == 'first' for msg in kwargs['session'].messages):
        return await prepare(**kwargs)
    window = Path('serving-window')
    if not window.exists():
        full = await prepare(**kwargs)
        reserves = full.max_tokens_for_model - full.available_context_tokens
        window.write_text(str(full.mandatory_input_tokens + reserves - 1))
    return await prepare(**{**kwargs, 'max_model_tokens': int(window.read_text())})

add = RecordedWorkerTurn.add
async def record(self, kind, *args, **fields):
    await add(self, kind, *args, **fields)
    if kind == 'context.retry.prepared' and Path('interrupt').exists():
        os._exit(74)

if Path('preparation').exists():
    context_builder.build_context_payload = use_preparation_window
else:
    ContextRecoveryDispatch.check = check
RecordedWorkerTurn.add = record
next_main()
"""
    with fixture.serve(script := Reviewer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile = Path(flags[1])
        setting = "direct_input_window_preflight=true"
        config = profile.read_text() + f'\n[wairu.swarm_compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\n{setting}\n'
        instance = "vllm" if transport == "vllm" else "deepseek"
        if transport == "vllm":
            adapter = '[providers.vllm]\ntype="vllm"\ntransport="httpx"\nresponses_api="never"\nfallback_context_length=65536'
            config = config.replace('default_provider="deepseek"', 'default_provider="vllm"')
            config = config.replace("[providers.deepseek]", adapter)
            config = config.replace('thinking="disabled"\n', "")
        profile.write_text(config)
        (workspace / "interrupt").touch()
        if transport == "preparation":
            (workspace / "preparation").touch()

        def invoke(*args):
            code, expired, out, err = fixture.invoke(sys.executable, ["-B", "-c", host, *flags[:2], *args], env, workspace, 75)
            assert not expired, (out, err)
            return code, out, err

        budget = None
        if transport == "guarded":
            code, out, err = invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")
            assert code == 0, err
            budget = json.loads(out)["budget_id"]
        extra = ["--budget", budget] if budget else ["--stream"] if transport == "stream" else []
        code, out, err = invoke("swarm", "run", "--task", task, "--model", f"{instance}:{fixture.MODEL}", *extra)
        assert code == 74 and len(script.requests) == 1, (out, err, script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        (workspace / "interrupt").unlink()
        resume = ("swarm", "resume", batch["id"], "--member", "1", "--generation", "1")
        resumed_config = config.replace(setting, "direct_input_window_preflight=false")
        if transport == "stream":
            profile.write_text(resumed_config.replace(f"{endpoint}/v1", f"{endpoint}/changed/v1"))
            code, out, err = invoke(*resume)
            assert code != 0 and b"destination changed" in err and len(script.requests) == 1, (out, err)
        if not budget:
            resumed_config += "\n[context_management]\nreserved_response_tokens=700\n"
        profile.write_text(resumed_config)
        code, out, err = invoke(*resume)
        assert code == 0 and json.loads(out)["state"] == "completed", (out, err, script.failures)
        assert len(script.requests) == 3 and not script.failures

        [worker] = journal.streams(str(workspace), "swarm-turn")
        events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
        [refusal] = [event for event in events if event["kind"] == "attempt.context_rejected"]
        [retry] = [event for event in events if event["kind"] == "context.retry.prepared"]
        assert refusal["body"]["request_not_sent"] is True
        assert refusal["body"]["rejection"]["instance"] == instance
        assert retry["body"]["rejection_sequence"] == refusal["seq"]
        assert set(retry["body"]["feedback"]) == {"first"}
        assert [event["body"]["result"]["call_id"] for event in events if event["kind"] == "tool.result"] == ["first", "page"]
        if transport == "preparation":
            assert refusal["body"]["rejection"]["preparation_source"] == "tool_feedback"
        if budget:
            ledger = BudgetLedger(journal, str(workspace)).status(budget, attempts=True)
            assert [row["state"] for row in ledger["attempts"]] == ["settled"] * 3
        code, out, err = invoke("swarm", "usage", batch["id"], "--attempts", "--member", "1")
        assert code == 0, err
        reason = "phase_preparation_limit" if transport == "preparation" else "phase_input_limit"
        [unsent] = [row for row in json.loads(out)["attempts"] if row.get("reason") == reason]
        assert unsent["state"] == "not_sent" and unsent["configured_instance"] == instance


@pytest.mark.parametrize(("required_line", "launcher"), [
    pytest.param(1, "classic", id="visible-line-classic"),
    pytest.param(1, "next", id="visible-line-next"),
    pytest.param(6, "next", id="partial-line"),
    pytest.param(20, "next", id="omitted-line"),
])
def test_lite_review_confirms_only_the_numbered_lines_delivered_after_a_context_retry(tmp_path, required_line, launcher):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.swarm_reads import inspect_read_evidence, read_receipts

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    marker = "default = 100"
    rows = [marker, *["unrelated " * 10] * 18, marker]
    rows[5] = marker + " " + "unrelated " * 12
    (workspace / "report.txt").write_text("\n".join(rows) + "\n")
    contract = tmp_path / "findings.json"
    contract.write_text(json.dumps({"correction_excerpt_bytes": 0, "checks": [{
        "id": "default", "question": "What is the default?", "ranges": [1], "expected_value": 100,
    }]}))

    class Reviewer(Script):
        def answer(self, body):
            if len(self.requests) == 1:
                return "review", "read_file_lines", {"path": "report.txt", "offset": 1, "limit": len(rows)}
            assert len(self.requests) == 2
            call, result = fixture.native_feedback(body["messages"], "review")
            page = json.loads(result[1])
            assert call == ("call", "read_file_lines") and page["compacted"]
            assert f"1|{marker}" in page["lines"] and f"20|{marker}" not in page["lines"]
            assert page["lines"][-1].startswith(f"6|{marker}") and page["next_read"]["offset"] == 6
            return json.dumps({"findings": [{"id": "default", "claim": "Observed the default", "value": 100,
                                            "citation": {"range": 1, "line": required_line, "quote": marker}}]}) + "\nGOAL_COMPLETE"

    host = """
import os
import sys
from dataclasses import replace
from pathlib import Path
from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch
from wairu.cli.main import main, next_main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = ContextRecoveryDispatch.check
def check(self, body, **kwargs):
    if any(msg.get('tool_call_id') == 'review' for msg in body['messages']):
        path = Path('serving-window')
        if not path.exists():
            usage = original(replace(self, policy=ContextRecovery()), body, **kwargs)
            path.write_text(str(usage.input_tokens + usage.reserved_tokens - 1))
        self = replace(self, context_window=int(path.read_text()))
    return original(self, body, **kwargs)

add = RecordedWorkerTurn.add
async def record(self, kind, *args, **fields):
    await add(self, kind, *args, **fields)
    if kind == 'context.retry.prepared' and Path('interrupt').exists():
        os._exit(74)

ContextRecoveryDispatch.check = check
RecordedWorkerTurn.add = record
launch = {'classic': main, 'next': next_main}[sys.argv.pop(1)]
launch()
"""
    with fixture.serve(script := Reviewer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write('\n[wairu.swarm_compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\n'
                         'direct_input_window_preflight=true\n\n[wairu.subagents]\nmax_iterations_per_child=1\n')

        def invoke(*args):
            command = ["-B", "-c", host, launcher, *flags[:2], *args]
            code, expired, out, err = fixture.invoke(sys.executable, command, env, workspace, 60)
            assert not expired, (out, err)
            return code, out, err

        (workspace / "interrupt").touch()
        code, out, err = invoke("swarm", "run", "--task", "Check the default setting", "--model", f"deepseek:{fixture.MODEL}",
                                "--require-workspace-read", f"report.txt:{required_line}-{required_line}",
                                "--findings", str(contract), "--evidence-retry-turns", "0")
        assert code == 74 and len(script.requests) == 1, (out, err.decode(), script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        batch_id = batch["id"]
        [original] = read_receipts(journal, str(workspace), batch_id, member=1)
        assert original["first"] == 1 and original["last"] == 20 and not original["confirmation"]
        (workspace / "interrupt").unlink()
        code, out, err = invoke("swarm", "resume", batch_id, "--member", "1", "--generation", "1")
        assert code == (0 if required_line == 1 else 1) and len(script.requests) == 2 and not script.failures, (
            out.decode(), err.decode(), script.failures,
        )

    [member] = read_swarm(journal, str(workspace), batch_id)["members"]
    if required_line == 1:
        assert member["state"] == "completed", member["result"]
        [finding] = member["result"]["finding_evidence"]["findings"]
        assert finding["checked_value"] == 100
    else:
        assert member["state"] == "failed" and member["result"]["error"] == "required_read_evidence_missing"
    reads = read_receipts(journal, str(workspace), batch_id, member=1)
    assert reads[0] == original
    [projection] = [read for read in reads if read["confirmation"]]
    assert projection["projection_of"] == original["id"] and projection["last"] == projection["end_position"][0] == 6
    [worker] = journal.streams(str(workspace), "swarm-turn")
    [retry] = [row for row in journal.replay(str(workspace), "swarm-turn", worker["id"]) if row["kind"] == "context.retry.prepared"]
    assert projection["context_retry_sequence"] == retry["seq"]
    report = inspect_read_evidence(journal, str(workspace), batch_id, projection["id"])
    assert f"1|{marker}" in report["lines"] and f"20|{marker}" not in report["lines"]


@pytest.mark.parametrize("mode", ["direct", "pool", "opt-out", "guarded-window", "guarded-no-fit"])
def test_native_swarm_recovers_a_worker_when_tool_annotations_fill_context(tmp_path, mode):
    from benchmarks import replacement as fixture
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.trace_timeline import format_timeline_entry, project_coding_timeline

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "report.txt").write_text("First observation\n" + "word " * 12000 + "\nLast observation\n")
    assignment = "Read report.txt and review the observation."
    serving_window = mode.startswith("guarded-")
    if serving_window:
        (workspace / "serving-window").write_text("256" if mode == "guarded-no-fit" else "1660")

    class Review:
        def __init__(self):
            from threading import Lock

            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return "read", "read_file_lines", {"path": "report.txt", "limit": 3, "max_chars": 65000}
            assert len(self.requests) == 2
            [call, result] = fixture.native_feedback(body["messages"], "read")
            assert call == ("call", "read_file_lines")
            page = json.loads(result[1])
            assert page["next_read"]["expected_revision"] == page["revision"]
            assert page["lines"][0] == "1|First observation"
            assert "Last observation" not in result[1]
            if serving_window:
                assert assignment in body["messages"][-1]["content"]
                opening = [message for message in self.requests[0]["body"]["messages"] if message["role"] == "system"]
                assert opening and [message for message in body["messages"] if message["role"] == "system"] == opening
            return "Recovered the review evidence. GOAL_COMPLETE"

    host = """
import os
from pathlib import Path
from llmcore.context.budgeting import ContextWindowEvidence
from llmcore.memory.manager import MemoryManager
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

async def window(*args, observe=None, **kwargs):
    serving = Path('serving-window')
    tokens = 32000
    if Path('read-recorded').exists():
        tokens = int(serving.read_text()) if serving.exists() else 1660
    if observe:
        observe(ContextWindowEvidence(tokens, 'provider_catalog', 'advertised'))
    return tokens

prepare = MemoryManager.prepare_context
async def context(self, **kwargs):
    if Path('read-recorded').exists() and not Path('serving-window').exists():
        for key in ('local_context_limit', 'rendered_context_limit'):
            if kwargs.get(key) is not None:
                kwargs[key] = min(kwargs[key], 1660)
    return await prepare(self, **kwargs)

original = CodingReceipts.add
async def record(self, kind, *args, **body):
    await original(self, kind, *args, **body)
    if self.category == 'swarm-turn':
        if kind == 'tool.result':
            Path('read-recorded').touch()
        if kind == 'feedback.tool_schemas_compacted' and (
            not Path('serving-window').exists() or Path('serving-window').read_text() != '256'
        ):
            os._exit(74)

MemoryManager._get_precise_context_length = window
MemoryManager.prepare_context = context
CodingReceipts.add = record
next_main()
"""
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        config = profile.read_text() + "max_output_tokens=256\n"
        pooled = mode == "pool" or serving_window
        if mode == "pool":
            config += "require_guarded_feedback_input=false\n"
        if pooled:
            config += f'\n[routing.pools.review]\nstrategy="priority"\ntargets=["deepseek:{fixture.MODEL}"]\n'
        opted_out = config.replace("max_output_tokens=256", "max_output_tokens=256\ncompact_tool_annotations=false")
        if serving_window:
            opted_out = opted_out.replace("max_output_tokens=256", "max_output_tokens=256\nrequire_guarded_feedback_input=false")
        elif mode == "pool":
            opted_out = opted_out.replace("require_guarded_feedback_input=false\n", "")
        profile.write_text(opted_out if mode == "opt-out" else config)

        def invoke(*args):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-c", host, *flags[:2], *args], env, workspace, 40,
            )
            assert not expired, (output, error)
            return code, output, error

        budget_id = None
        if pooled:
            code, output, error = invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")
            assert code == 0, error
            budget_id = json.loads(output)["budget_id"]
        route = "pool:review" if pooled else f"deepseek:{fixture.MODEL}"
        budget = ["--budget", budget_id] if budget_id else []
        code, output, error = invoke("swarm", "run", "--task", assignment, "--model", route, *budget)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [worker] = journal.streams(str(workspace), "swarm-turn")
        events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
        failures = [event["body"] for event in events if event["kind"] == "attempt.not_sent"]
        assert len(failures) == (3 if mode == "guarded-no-fit" else 2) and len(script.requests) == 1, (
            output, error, failures, script.failures,
        )
        if mode == "guarded-no-fit":
            [member] = read_swarm(journal, str(workspace), batch["id"])["members"]
            assert member["result"]["error"].startswith("context_feedback_overflow:")
            assert len([event for event in events if event["kind"] == "feedback.tool_schemas_compacted"]) == 1
            assert len([event for event in events if event["kind"] == "tool.result"]) == 1
            balance = BudgetLedger(journal, str(workspace)).status(budget_id, attempts=True)
            assert balance["held"] == 0 and [charge["state"] for charge in balance["attempts"]] == ["settled"]
            return
        if mode == "opt-out":
            [member] = read_swarm(journal, str(workspace), batch["id"])["members"]
            assert member["state"] == "failed" and member["result"]["error"].startswith("context_feedback_overflow:")
            assert events[0]["body"]["compact_tool_annotations"] is False
            assert any(event["kind"] == "feedback.compacted" for event in events)
            assert not any(event["kind"] == "feedback.tool_schemas_compacted" for event in events)
            return
        assert code == 74, (output, error, failures)
        [schema_receipt] = [event for event in events if event["kind"] == "feedback.tool_schemas_compacted"]
        assert events[0]["body"]["compact_tool_annotations"] is True
        if budget_id:
            balance = BudgetLedger(journal, str(workspace)).status(budget_id, attempts=True)
            assert balance["held"] == 0 and [charge["state"] for charge in balance["attempts"]] == ["settled"]
        code, output, error = invoke("swarm", "recovery", batch["id"])
        assert code == 0, error
        [offer] = json.loads(output)["workers"]
        assert offer["action"] == "resume" and offer["retry_unknown"] is False
        assert "refused before send" in offer["reason"]
        assert offer["context_preflight"]["at"] == schema_receipt["body"]["preflight_sequence"]
        profile.write_text(opted_out)
        code, output, error = invoke("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        assert code == 0 and len(script.requests) == 2 and not script.failures, (output, error, script.failures)
        before, after = [[tool["function"]["name"] for tool in req["body"]["tools"]] for req in script.requests]
        assert before == after
        state = read_swarm(journal, str(workspace), batch["id"])
        [member] = state["members"]
        assert member["result"]["summary"] == "Recovered the review evidence."
        events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
        [attempt] = [event for event in events if event["kind"] == "attempt.started" and event["seq"] > schema_receipt["seq"]]
        assert attempt["body"]["tool_schema_sequence"] == schema_receipt["seq"]
        entries, _, _ = project_coding_timeline(events)
        assert "Tool descriptions shortened" in format_timeline_entry(entries[schema_receipt["seq"]])
        assert entries[schema_receipt["seq"]]["preflight_sequence"] == schema_receipt["body"]["preflight_sequence"]
        assert entries[attempt["seq"]]["tool_schema_sequence"] == schema_receipt["seq"]
        assert len([event for event in events if event["kind"] == "tool.result"]) == 1
        if budget_id:
            balance = BudgetLedger(journal, str(workspace)).status(budget_id, attempts=True)
            assert balance["held"] == 0 and [charge["state"] for charge in balance["attempts"]] == ["settled", "settled"]


@pytest.mark.parametrize("mode", [
    "automatic", "resume", "opt-out", "too-small", "reserve-only",
    "guarded-automatic", "guarded-resume", "guarded-too-small",
    "guarded-fallback",
])
def test_swarm_opening_compacts_tool_annotations_before_its_first_send(tmp_path, mode):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.coding_receipts import (
        GUARDED_WORKER_FEEDBACK_TURN_VERSION,
        GUARDED_WORKER_STEERING_TURN_VERSION,
    )
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.trace_timeline import format_timeline_entry, project_coding_timeline

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "report.txt").write_text("Verified observation.\n")
    question = "Read report.txt and review the verified observation."
    guarded = mode.startswith("guarded-")
    mode = mode.removeprefix("guarded-")

    class Review(Script):
        def answer(self, body):
            if mode == "fallback":
                assert len(self.requests) == 1
                (workspace / "window").write_text("256")
                return fixture.HttpFailure(429, {"message": "fixture throttle", "code": "rate_limit"})
            if len(self.requests) == 1:
                assert question in body["messages"][-1]["content"]
                assert (workspace / "window").read_text() == "1300"
                (workspace / "window").write_text("32000")
                return "read", "read_file_lines", {"path": "report.txt", "limit": 1}
            [call, result] = fixture.native_feedback(body["messages"], "read")
            assert call == ("call", "read_file_lines") and "Verified observation." in result[1]
            return "Reviewed the observation. GOAL_COMPLETE"

    host = """
import json
import os
from pathlib import Path
from llmcore.context.budgeting import ContextWindowEvidence
from llmcore.memory.manager import MemoryManager
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.tool_dispatch import ToolDispatcher

async def window(*args, observe=None, **kwargs):
    tokens = int(Path('window').read_text())
    if observe:
        observe(ContextWindowEvidence(tokens, 'provider_catalog', 'advertised'))
    return tokens

async def capture(self, *args, **kwargs):
    catalog = Path('original-tools.json')
    if not catalog.exists() and kwargs.get('tools'):
        catalog.write_text(json.dumps([tool.model_dump() for tool in kwargs['tools']]))
    return await chat(self, *args, **kwargs)

async def record(self, kind, *args, **body):
    await save(self, kind, *args, **body)
    if kind == 'request.tool_schemas_compacted' and Path('cut').exists():
        os._exit(74)

chat = ToolDispatcher._chat
save = CodingReceipts.add
MemoryManager._get_precise_context_length = window
ToolDispatcher._chat = capture
CodingReceipts.add = record
next_main()
"""
    too_small_window = 256 if guarded else 384
    window = {"too-small": too_small_window, "reserve-only": 256, "fallback": 32000}.get(mode, 1300)
    (workspace / "window").write_text(str(window))
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        base = profile.read_text() + "max_output_tokens=256\n"
        opt_out = "compact_tool_annotations=false\nrequire_guarded_opening_input=false\n"
        suffix = ""
        if guarded:
            targets = [f"deepseek:{fixture.MODEL}"]
            if mode == "fallback":
                targets.append(f"deepseek:{fixture.MODEL}#peer")
                suffix = ('\n[providers.peer]\ntype="deepseek"\napi_key="fixture"\n'
                          f'default_model="{fixture.MODEL}"\nbase_url="{endpoint}/v1"\n')
            suffix += f'\n[routing.pools.review]\nstrategy="priority"\ntargets={json.dumps(targets)}\n'
        if not guarded and mode in {"too-small", "reserve-only"}:
            suffix += '\n[context_management]\nreserved_response_tokens=256\n'
        profile.write_text(base + (opt_out if mode == "opt-out" else "") + suffix)
        cut = workspace / "cut"
        if mode == "resume":
            cut.touch()

        def invoke(*args):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-c", host, *flags[:2], *args], env, workspace, 40,
            )
            assert not expired, (output, error)
            return code, output, error

        route = f"deepseek:{fixture.MODEL}"
        budget = []
        if guarded:
            code, output, error = invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")
            assert code == 0, error
            budget_id = json.loads(output)["budget_id"]
            budget = ["--budget", budget_id]
            route = "pool:review"
        code, output, error = invoke("swarm", "run", "--task", question, "--model", route, *budget)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [worker] = journal.streams(str(workspace), "swarm-turn")
        events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
        refusals = [event for event in events if event["kind"] == "attempt.not_sent"]
        compacted = [event for event in events if event["kind"] == "request.tool_schemas_compacted"]
        opening = events[0]["body"]
        guarded_profiles = (GUARDED_WORKER_FEEDBACK_TURN_VERSION, GUARDED_WORKER_STEERING_TURN_VERSION)
        assert (opening["version"] in guarded_profiles) is guarded
        if guarded:
            assert opening["guarded_feedback_assignment"] == question
        elif mode in {"too-small", "reserve-only"}:
            assert opening["response_token_reserve"] == 256
        if mode == "fallback":
            assert len(script.requests) == 1 and not script.failures and not refusals and not compacted
            balance = BudgetLedger(journal, str(workspace)).status(budget_id, attempts=True)
            assert balance["held"] > 0 and [row["state"] for row in balance["attempts"]] == ["unknown"]
            [member] = read_swarm(journal, str(workspace), batch["id"])["members"]
            assert member["result"]["error"].startswith("provider_outcome_unknown:")
            return
        assert len(refusals) == (2 if mode == "too-small" else 1), (output, error, refusals)
        assert all(row["body"]["context_source"] == "chat_request" for row in refusals)
        if mode != "automatic":
            assert not script.requests
            if guarded:
                balance = BudgetLedger(journal, str(workspace)).status(budget_id, attempts=True)
                assert balance["held"] == 0 and balance["attempts"] == []
        if mode in {"opt-out", "too-small", "reserve-only"}:
            [member] = read_swarm(journal, str(workspace), batch["id"])["members"]
            assert member["state"] == "failed" and member["result"]["error"].startswith("context_request_overflow:")
            assert len(compacted) == (1 if mode == "too-small" else 0)
            if mode == "reserve-only":
                assert "response reserve leaves no input space" in member["result"]["error"]
            return

        [saved] = compacted
        assert saved["body"] == {"step": 0, "preflight_sequence": refusals[0]["seq"]}
        if mode == "resume":
            assert code == 74, (output, error, refusals)
            cut.unlink()
            profile.write_text(base + opt_out + suffix)
            code, output, error = invoke("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        assert code == 0 and not script.failures and len(script.requests) == 2, (output, error, script.failures)
        [member] = read_swarm(journal, str(workspace), batch["id"])["members"]
        assert member["state"] == "completed" and member["result"]["summary"] == "Reviewed the observation."
        before = json.loads((workspace / "original-tools.json").read_text())
        after = [tool["function"] for tool in script.requests[0]["body"]["tools"]]
        assert [tool["name"] for tool in before] == [tool["name"] for tool in after]
        assert [tool["description"] for tool in before] != [tool["description"] for tool in after]
        for original, wire in zip(before, after, strict=True):
            assert wire["parameters"] == {
                **original["parameters"],
                "properties": {key: {k: value for k, value in field.items() if k != "description"}
                               for key, field in original["parameters"]["properties"].items()},
            }
        events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
        attempts = [e for e in events if e["kind"] == "attempt.started" and e["seq"] > saved["seq"]]
        assert len(attempts) == 2
        entries, _, _ = project_coding_timeline(events)
        assert "Tool descriptions shortened" in format_timeline_entry(entries[saved["seq"]])
        assert entries[saved["seq"]]["preflight_sequence"] == refusals[0]["seq"]
        available = refusals[0]["body"]["available_input_tokens"]
        assert f"{available:,} available" in format_timeline_entry(entries[refusals[0]["seq"]])
        assert all(entries[attempt["seq"]]["tool_schema_sequence"] == saved["seq"] for attempt in attempts)
        assert len([event for event in events if event["kind"] == "tool.result"]) == 1
        if guarded:
            balance = BudgetLedger(journal, str(workspace)).status(budget_id, attempts=True)
            assert balance["held"] == 0 and [row["state"] for row in balance["attempts"]] == ["settled", "settled"]


@pytest.mark.parametrize("mode", ["resume", "guarded-pool", "too-small"])
def test_swarm_pins_bounded_tool_discovery_to_the_batch(tmp_path, mode):
    from benchmarks import replacement as fixture
    from llmcore.context.budgeting import estimate_tool_schema_tokens
    from llmcore.tokens import EstimateCounter
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.deferred_tools import SWARM_TOOL_SCHEMA_TURN_VERSION
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_routes import SWARM_TOOL_SCHEMA_VERSION

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "observation.txt").write_text("Independently verified observation.\n")
    question = "Read observation.txt and report its verified observation."
    selected = ["read_file_lines", "glob"]
    budget = 10 if mode == "too-small" else 1200

    class Review(Script):
        def answer(self, body):
            tools = body["tools"]
            catalog = {item["function"]["name"]: item["function"] for item in tools}
            assert estimate_tool_schema_tokens(tools, counter=EstimateCounter()) <= budget
            messages = body["messages"]
            assert question in json.dumps(messages)
            assert "names" in catalog["find_tools"]["parameters"]["properties"]
            if feedback := fixture.native_feedback(messages, "file"):
                assert list(catalog) == ["find_tools", *selected]
                assert "Independently verified observation." in feedback[-1][1]
                return "Reviewed the exact observation. GOAL_COMPLETE"
            if feedback := fixture.native_feedback(messages, "select"):
                assert list(catalog) == ["find_tools", *selected]
                found = json.loads(feedback[-1][1])
                assert found["active"] == selected and found["unavailable"] == ["run_command"]
                return "file", "read_file_lines", {"path": "observation.txt", "limit": 1}
            assert list(catalog) == ["find_tools"]
            return "select", "find_tools", {"names": [*selected, "run_command"]}

    host = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

save = CodingReceipts.add_call
async def stop_after_search(self, kind, step, wire_id, **body):
    await save(self, kind, step, wire_id, **body)
    if kind == 'tool.result' and wire_id == 'select':
        os._exit(75)
CodingReceipts.add_call = stop_after_search
next_main()
"""
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        base = profile.read_text() + "\n[wairu.subagents]\nmax_parallel=1\n"
        settings = f'tool_schema_budget={budget}\ntool_schema_eager=[]\ntool_search_exact_names=true\n'
        route = f"deepseek:{fixture.MODEL}"
        if mode in {"guarded-pool", "too-small"}:
            settings += f'\n[routing.pools.review]\nstrategy="priority"\ntargets={json.dumps([route])}\n'
            route = "pool:review"
        profile.write_text(base + settings)

        def invoke(*args, cut=False):
            entrypoint = (sys.executable, ["-c", host]) if cut else (Path(sys.executable).with_name("wairu"), [])
            entry, prefix = entrypoint
            code, expired, output, error = fixture.invoke(entry, [*prefix, *flags[:2], *args], env, workspace, 50)
            assert not expired, (output, error)
            return code, output, error

        spending = []
        if mode != "resume":
            code, output, error = invoke("budget", "create", "--usd", "1", "--max-output-tokens", "256")
            assert code == 0, error
            budget_id = json.loads(output)["budget_id"]
            spending = ["--budget", budget_id]
        task_flags = ["--task", question]
        if mode == "resume":
            task_flags += ["--task", question + " Confirm the file evidence independently."]
        code, output, error = invoke("swarm", "run", *task_flags, "--model", route, *spending, cut=mode == "resume")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        expected = {"tool_schema_budget": budget, "tool_schema_eager": [], "tool_search_exact_names": True}
        if mode == "resume":
            assert code == 75 and len(script.requests) == 1 and not script.failures, (output, error, script.failures)
            assert len(journal.streams(str(workspace), "swarm-turn")) == 1
            profile.write_text(base + 'tool_schema_budget=0\n')
            code, output, error = invoke("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--member", "2")
            assert code == 0, error.decode()
        opening = next(iter(journal.replay(str(workspace), "swarm", batch["id"])))
        assert opening["body"]["version"] == SWARM_TOOL_SCHEMA_VERSION
        roster = read_swarm(journal, str(workspace), batch["id"])
        assert roster["worker_tool_schema"] == expected
        workers = journal.streams(str(workspace), "swarm-turn")
        assert len(workers) == (2 if mode == "resume" else 1)
        assert not script.failures, (output, error, script.failures)
        for worker in workers:
            events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
            opening = events[0]["body"]
            assert opening["version"] == SWARM_TOOL_SCHEMA_TURN_VERSION
            assert {key: opening[key] for key in expected} == expected
            counts = [row["body"]["tool_inventory"]["counts"]["requested"]
                      for row in events if row["kind"] == "attempt.started"]
            assert counts == ([] if mode == "too-small" else [1, 3, 3])
        if mode == "too-small":
            assert not script.requests
            [member] = roster["members"]
            assert member["result"]["error"].startswith("tool_schema_budget_exceeded:")
            ledger = BudgetLedger(journal, str(workspace)).status(budget_id, attempts=True)
            assert ledger["held"] == 0 and ledger["attempts"] == []
        else:
            assert code == 0, (output, error)
            assert all(member["state"] == "completed" for member in roster["members"])
            assert len(script.requests) == 3 * len(workers)


@pytest.mark.parametrize("surface", ["manifest", "inline", "agent"])
def test_swarm_member_initial_tools_keep_their_scope_and_batch_binding(tmp_path, surface):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "observations.txt").write_text("Verified observation.\n")
    tasks = [f"Assignment {n}. Review observations.txt." for n in range(1, 5)]
    preferences = [["run_command", "read_file_lines"], ["read_file"], None, []]
    expected_tools = ["read_file_lines", "read_file", "read_file_lines", "read_file_lines"]

    class Review(Script):
        def answer(self, body):
            messages = body["messages"]
            names = {item["function"]["name"] for item in body["tools"]}
            if "agent_swarm" in names:
                if batch := fixture.native_feedback(messages, "reviews"):
                    assert batch[0] == ("call", "agent_swarm")
                    assert "Reviewed the recorded observation" in batch[-1][1]
                    return "All four reviews delivered."
                schema = next(item["function"]["parameters"] for item in body["tools"]
                              if item["function"]["name"] == "agent_swarm")
                assert "member_tool_schema_eager" in schema["properties"]
                proposal = {"description": "Read observations", "prompt_template": "{{item}}", "items": tasks}
                invalid = fixture.native_feedback(messages, "wrong_count")
                if not invalid:
                    return "wrong_count", "agent_swarm", {**proposal, "member_tool_schema_eager": [["read_file"]]}
                assert "per assignment in member_tool_schema_eager" in invalid[-1][1]
                return "reviews", "agent_swarm", {**proposal, "member_tool_schema_eager": preferences}
            history = json.dumps(messages)
            [index] = [n for n, task in enumerate(tasks) if task in history]
            reader = expected_tools[index]
            if feedback := fixture.native_feedback(body["messages"], "file"):
                assert names == {"find_tools", reader}
                assert feedback[0] == ("call", reader) and "Verified observation." in feedback[-1][1]
                return "Reviewed the recorded observation. GOAL_COMPLETE"
            discovery = fixture.native_feedback(body["messages"], "select")
            if index == 3 and not discovery:
                assert names == {"find_tools"}
                return "select", "find_tools", {"names": [reader]}
            assert names == {"find_tools", reader}
            return "file", reader, {"path": "observations.txt"}

    host = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

save = CodingReceipts.add_call
async def stop_after_read(self, kind, step, wire_id, **body):
    await save(self, kind, step, wire_id, **body)
    if kind == 'tool.result' and wire_id == 'file':
        os._exit(75)
CodingReceipts.add_call = stop_after_read
next_main()
"""
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        base = profile.read_text() + "\n[wairu.subagents]\nmax_parallel=1\n"
        profile.write_text(base + 'tool_schema_budget=1200\ntool_schema_eager=["read_file_lines"]\n'
                           'tool_search_exact_names=true\n')
        model = f"deepseek:{fixture.MODEL}"
        entry = Path(sys.executable).with_name("wairu")

        def invoke(command, args):
            code, expired, output, error = fixture.invoke(command, args, env, workspace, 70)
            assert not expired, error.decode()
            return code, output, error.decode()

        if surface == "agent":
            from tests.integration.test_recorded_swarm_parent import FAULT_HOST

            parent_args = [*flags[:2], "--output-format", "jsonl", "--allowed-tools", "agent_swarm", "--engine", "lite"]
            env["WAIRU_SWARM_TEST_CUT"] = "slot"
            code, _, error = invoke(sys.executable, [
                "-c", FAULT_HOST, *parent_args, "--model", model, "--swarm", "-p", "Collect four independent reviews.",
            ])
            assert code == -signal.SIGKILL and len(script.requests) == 2 and not script.failures, (code, error, script.failures)
            saved = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            assert not saved.streams(str(workspace), "swarm")
            [parent] = saved.streams(str(workspace), "coding")
            events = list(saved.replay(str(workspace), "coding", parent["id"]))
            assert events[0]["body"]["swarm_scope"]["worker_tool_schema"]["tool_schema_budget"] == 1200
            assert [row["body"]["call_id"] for row in events if row["kind"] == "effect.started"] == ["reviews"]
            profile.write_text(base + 'tool_schema_budget=0\n')
            code, output, error = invoke(entry, [*parent_args, "--resume-turn", parent["id"]])
            assert code == 0 and b"All four reviews delivered." in output, (error, output, script.failures)
        elif surface == "manifest":
            manifest = tmp_path / "assignments.json"
            manifest.write_text(json.dumps({"description": "Read observations", "prompt_template": "{{item}}",
                                            "items": tasks, "model": model, "member_tool_schema_eager": preferences}))
            code, _, error = invoke(sys.executable, ["-c", host, *flags[:2], "swarm", "run", "--manifest", str(manifest)])
            assert code == 75 and len(script.requests) == 1 and not script.failures, error
        else:
            args = [*flags[:2], "swarm", "run", "--model", model, "--require-complete"]
            for task in tasks:
                args.extend(["--task", task])
            args.extend(["--member-eager-tools", "1=run_command,read_file_lines",
                         "--member-eager-tools", "2=read_file", "--member-eager-tools", "4="])
            code, _, error = invoke(entry, args)
            assert code == 0, (error, script.failures)

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        if surface == "manifest":
            assert len(journal.streams(str(workspace), "swarm-turn")) == 1
            profile.write_text(base + 'tool_schema_budget=0\n')
            code, _, error = invoke(entry, [*flags[:2], "swarm", "resume", batch["id"], "--generation", "1"])
            assert code == 0, (error, script.failures)
        assert [len([row for row in script.requests if task in json.dumps(row["body"]["messages"])
                     and not any(tool["function"]["name"] == "agent_swarm" for tool in row["body"].get("tools", ()))])
                for task in tasks] == [2, 2, 2, 3]
        assert not script.failures
        roster = read_swarm(journal, str(workspace), batch["id"])
        sorted_preferences = [sorted(row) if row is not None else None for row in preferences]
        assert roster["worker_tool_schema"]["member_tool_schema_eager"] == sorted_preferences
        assert all(row["state"] == "completed" for row in roster["members"])
        workers = journal.streams(str(workspace), "swarm-turn")
        assert len(workers) == 4
        for worker in workers:
            opening = next(iter(journal.replay(str(workspace), "swarm-turn", worker["id"])))["body"]
            preferred = sorted_preferences[opening["worker"]["member"] - 1]
            assert opening["tool_schema_eager"] == (["read_file_lines"] if preferred is None else preferred)


@pytest.mark.parametrize("cut_after_restart", [False, True], ids=["resume", "new-attempt-unconfirmed"])
def test_swarm_opening_preflight_proves_the_worker_request_was_unsent(tmp_path, cut_after_restart):
    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    marker = workspace / "force-preflight"
    marker.touch()
    host = """
import os
from pathlib import Path
from llmcore.memory.manager import MemoryManager
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

async def window(*args, **kwargs):
    return 256 if Path('force-preflight').exists() else 32000

original = CodingReceipts.add
async def record(self, kind, *args, **body):
    await original(self, kind, *args, **body)
    if self.category != 'swarm-turn':
        return
    if kind == 'attempt.not_sent':
        os._exit(74)
    if kind == 'attempt.started' and Path('cut-next-attempt').exists():
        os._exit(75)

MemoryManager._get_precise_context_length = window
CodingReceipts.add = record
next_main()
"""
    class Review(Script):
        def answer(self, body):
            return "Wairu route verified. GOAL_COMPLETE"

    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + "max_output_tokens=256\n")

        def invoke(*args):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-c", host, *flags[:2], *args], env, workspace, 40,
            )
            assert not expired, (output, error)
            return code, output, error

        code, output, error = invoke("swarm", "run", "--task", "Review the saved assignment.",
                                     "--model", f"deepseek:{fixture.MODEL}")
        assert code == 74 and not script.requests, (output, error, script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        code, output, error = invoke("swarm", "recovery", batch["id"])
        assert code == 0, error
        [offer] = json.loads(output)["workers"]
        assert offer["retry_unknown"] is False and offer["context_preflight"]["step"] == 0
        command = ("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        marker.unlink()
        if cut_after_restart:
            (workspace / "cut-next-attempt").touch()
        code, output, error = invoke(*command)
        if not cut_after_restart:
            assert code == 0 and len(script.requests) == 1 and not script.failures, (output, error, script.failures)
            [member] = read_swarm(journal, str(workspace), batch["id"])["members"]
            assert member["state"] == "completed" and member["result"]["summary"] == "Wairu route verified."
            return

        assert code == 75 and not script.requests, (output, error)
        code, output, error = invoke("swarm", "recovery", batch["id"])
        assert code == 0, error
        [offer] = json.loads(output)["workers"]
        assert offer["retry_unknown"] is True and "context_preflight" not in offer
        code, output, error = invoke("swarm", "resume", batch["id"], "--generation", "2", "--member", "1")
        assert code != 0 and not script.requests, (output, error)
        assert read_swarm(journal, str(workspace), batch["id"])["generation"] == 2


@pytest.mark.parametrize("pool", [False, True], ids=["buffered", "guarded-pool"])
@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed"])
def test_saved_directory_and_whole_file_feedback_obeys_current_readers(tmp_path, pool, changed):
    from llmcore import LLMCore

    from benchmarks import replacement as fixture
    from tests.integration.test_repl_route_picker import Script

    if pool and not getattr(LLMCore, "supports_guarded_chat_pools", False):
        pytest.skip("Requires llmcore guarded worker pools")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed NEXT entry point")

    workspace = tmp_path / "workspace"
    evidence = workspace / "evidence"
    evidence.mkdir(parents=True)
    source = workspace / "readme.txt"
    source.write_text("Original reader evidence.\n")
    (evidence / "doc.txt").write_text("Listed result.\n")
    proposals = [
        ("list", "list_dir", {"path": "evidence"}),
        ("text", "read_file", {"path": "readme.txt"}),
    ]

    class Reads(Script):
        def answer(self, body):
            if len(self.requests) == 1:
                advertised = {entry["function"]["name"] for entry in body["tools"]}
                assert {tool for _, tool, _ in proposals} <= advertised
                assert body["stream"] is pool
                return proposals
            replies = [row for row in body["messages"] if row["role"] == "tool"]
            assert [row["tool_call_id"] for row in replies] == ["list", "text"]
            listed = json.loads(replies[0]["content"])
            assert [entry["name"] for entry in listed["entries"]] == ["doc.txt"]
            assert replies[1]["content"] == f"File size: {source.stat().st_size} bytes\n--- content ---\nOriginal reader evidence."
            return "Original reader evidence confirmed. GOAL_COMPLETE"

    cut = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add

async def cut(self, kind, key, **body):
    await add(self, kind, key, **body)
    if self.category == "swarm-turn" and kind == "tool.result" and len(self.results) == 2:
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = cut
next_main()
"""
    with fixture.serve(script := Reads()) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        profile = tmp_path / "wairu.toml"
        original = profile.read_text()
        if pool:
            original += ('\n[routing.pools.review]\nstrategy="priority"\n'
                         f'targets=["deepseek:{fixture.MODEL}"]\n')
            profile.write_text(original)
        config = ["--config", str(profile)]

        def invoke(*args, fault=False):
            command, prefix = (sys.executable, ["-c", cut]) if fault else (entry, [])
            status, expired, stdout, stderr = fixture.invoke(command, [*prefix, *config, *args], env, workspace, 25)
            assert not expired, stderr
            return status, stdout, stderr

        budget_args = []
        if pool:
            status, stdout, stderr = invoke("budget", "create", "--usd", "1", "--max-output-tokens", "100")
            assert status == 0, stderr
            budget_args = ["--budget", json.loads(stdout)["budget_id"]]
        route = "pool:review" if pool else f"deepseek:{fixture.MODEL}"
        killed, _, stderr = invoke("swarm", "run", "--task", "Check the evidence and file.", "--model", route,
                                   *budget_args, fault=True)
        assert killed == -signal.SIGKILL and len(script.requests) == 1, stderr
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        command = ["swarm", "resume", batch["id"], "--generation", "1", "--member", "1"]

        profile.write_text(original + '\n[wairu.subagents]\nallow_tools=["list_dir"]\n')
        refused, out, err = invoke(*command, "--retry-unknown")
        assert refused != 0 and b"reader" in out + err
        assert len(script.requests) == 1
        state = read_swarm(journal, str(workspace), batch["id"])
        assert state["generation"] == 1
        profile.write_text(original)

        if changed:
            if pool:
                source.write_text("Changed reader evidence.\n")
            else:
                (evidence / "added.txt").write_text("Changes the saved listing.\n")
        status, out, err = invoke(*command, "--retry-unknown")
        state = read_swarm(journal, str(workspace), batch["id"])
        assert state["generation"] == 2 and not script.failures
        [member] = state["members"]
        if changed:
            assert status != 0 and len(script.requests) == 1, (out, err)
            assert member["result"]["error"].startswith("worker_source_changed:")
        else:
            assert status == 0 and len(script.requests) == 2, (out, err)
            assert member["result"]["summary"] == "Original reader evidence confirmed."
        [worker] = journal.streams(str(workspace), "swarm-turn")
        events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
        assert [row["body"]["proof"] for row in events if row["kind"] == "effect.started"] == [
            {"local_read": True},
            {"local_read": True},
        ]
        assert len([row for row in events if row["kind"] == "tool.result"]) == 2
        expected_refusals = ["worker_source_changed"] if changed else []
        assert [row["body"]["state"] for row in events if row["kind"] == "recovery.blocked"] == expected_refusals


async def make_swarm(root, parent="parent", *, started=None, roots=None):
    class Provider:
        async def chat(self, message, **kwargs):
            item = message.split()[-1]
            with (root / "invocations").open("a") as calls:
                calls.write(item + "\n")
            if started is not None and item == "beta":
                started.set()
                await asyncio.Event().wait()
            return f"reviewed {item} GOAL_COMPLETE"

    provider = Provider()
    files = FilesPlugin({"allowed_dirs": [str(root)] if roots is None else roots})
    await files.initialize()
    dispatcher = ToolDispatcher(provider, parent, tools=files.get_tools())
    plugin = SubagentsPlugin({"max_parallel": 1})
    await plugin.initialize()
    plugin.set_llmcore(provider)
    plugin.configure_parent(dispatcher=dispatcher)
    swarm = LocalSwarm(dispatcher, plugin, journal=SessionJournal(root / "journal"))
    swarm.set_enabled(True)
    return swarm


async def test_deadline_while_dispatch_is_paused_keeps_the_parent_result_open(tmp_path, monkeypatch):
    from wairu.sessions.swarm_control import set_dispatch_hold

    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    workspace = str(tmp_path)
    receipt = SwarmReceipts(swarm.journal, workspace, "parent")
    with receipt.claim():
        await receipt.record("open", "batch.opened", {
            "version": 1, "session_id": "parent", "generation": 1, "description": "Review",
            "items": ["parser"], "route_schedule": 1,
        })

        async def pause_before_deadline(*_args, **_kwargs):
            await asyncio.to_thread(set_dispatch_hold, swarm.journal, workspace, receipt.id, 1, pause=True)
            raise TimeoutError

        monkeypatch.setattr(swarm.plugin, "review_items", pause_before_deadline)
        result = await swarm._launch(
            receipt, "Review", ["parser"], ["Review parser"], [], [1],
            deadline=time.time() + 30, controls=False, schedule=True, parent_effect={"turn": "parent-turn"},
        )

    assert "deadline while dispatch was paused" in result["error"]
    closing = swarm.journal.events(workspace, "swarm", receipt.id)[-1]
    assert closing["kind"] == "batch.closed" and closing["body"] == {"state": "timed_out", "generation": 1}
    assert "Dispatch is paused" in (await swarm.resume(receipt.id, generation=1))["error"]
    continued = set_dispatch_hold(swarm.journal, workspace, receipt.id, 1, pause=False)
    assert continued["paused_at"] is None


def start_coordinator(root, started):
    async def run():
        os.chdir(root)
        swarm = await make_swarm(root, started=started)
        await swarm.run("review", "Review {{item}}", ["alpha", "beta", "gamma"])

    asyncio.run(run())


def retry_coordinator(root, phase, request_id, interrupted):
    async def run():
        os.chdir(root)
        swarm = await make_swarm(root, started=interrupted if phase == "after" else None)
        if phase == "before":
            # Keep the process alive with the lease until the caller kills it.
            def hold_scope():
                pause_marker = multiprocessing.Event()
                interrupted.set()
                pause_marker.wait()

            swarm.plugin.review_scope = hold_scope
        await swarm.accept_retry(request_id)

    asyncio.run(run())


async def test_retry_handoff_survives_death_on_both_sides_of_admission(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    context = multiprocessing.get_context("spawn")
    journal, workspace = SessionJournal(tmp_path / "journal"), str(tmp_path)
    interrupted = context.Event()
    process = context.Process(target=start_coordinator, args=(tmp_path, interrupted))
    process.start()
    try:
        assert await asyncio.to_thread(interrupted.wait, 30)
        batch = journal.streams(workspace, "swarm")[0]["id"]
        roster = read_swarm(journal, workspace, batch)
        with pytest.raises(CoordinatorBusy):
            request_retry(journal, workspace, "parent", batch, 1, roster["through_seq"],
                          [3], False, uuid.uuid4().hex)
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)

    def request(position, *, unknown=False, parent="parent", cursor=None, identifier=None):
        return request_retry(
            journal, workspace, parent, batch, roster["generation"],
            roster["through_seq"] if cursor is None else cursor,
            [position], unknown, uuid.uuid4().hex if identifier is None else identifier,
        )

    with pytest.raises(JournalConflict, match="Stale"):
        request(3, cursor=1)
    with pytest.raises(ValueError, match="different parent"):
        request(3, parent="other")
    with pytest.raises(ValueError, match="Ineligible"):
        request(2)
    def request_concurrently():
        try:
            return request(3)
        except (CoordinatorBusy, JournalConflict):
            return None

    outcomes = await asyncio.gather(*(asyncio.to_thread(request_concurrently) for _ in range(2)))
    [queued] = [receipt for receipt in outcomes if receipt]
    assert request(3, identifier=queued["id"]) == queued
    with pytest.raises(JournalConflict, match="already has a queued"):
        request(2, unknown=True)
    with pytest.raises(JournalConflict, match="different meaning"):
        request(2, unknown=True, identifier=queued["id"])

    async def kill_owner(phase, identifier):
        cut = context.Event()
        owner = context.Process(target=retry_coordinator, args=(tmp_path, phase, identifier, cut))
        owner.start()
        try:
            assert await asyncio.to_thread(cut.wait, 30)
        finally:
            if owner.is_alive():
                owner.kill()
            owner.join(10)

    await kill_owner("before", queued["id"])
    assert read_retry(journal, workspace, "parent", queued["id"])["state"] == "queued"
    parent = await make_swarm(tmp_path)
    accepted = await parent.accept_retry(queued["id"])
    assert accepted["request"]["admitted_generation"] == 2
    assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta", "gamma"]

    roster = read_swarm(journal, workspace, batch)
    unknown = request(2, unknown=True)
    await kill_owner("after", unknown["id"])
    prior = read_retry(journal, workspace, "parent", unknown["id"])
    assert prior["state"] == "admitted" and prior["admitted_generation"] == 3
    assert (await parent.accept_retry(unknown["id"]))["request"] == prior
    roster = read_swarm(journal, workspace, batch)
    assert [m["state"] for m in roster["members"]] == ["completed", "started", "completed"]
    assert [m.get("generation", 1) for m in roster["members"]] == [1, 3, 2]
    assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta", "gamma", "beta"]


async def test_recover_queued_then_explicitly_retry_unknown_after_process_death(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    process = ctx.Process(target=start_coordinator, args=(tmp_path, started))
    process.start()
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(Path.cwd().resolve())
    try:
        assert await asyncio.to_thread(started.wait, 30)
        batch = journal.streams(workspace, "swarm")[0]["id"]
        roster = read_swarm(journal, workspace, batch)
        assert [m["state"] for m in roster["members"]] == ["completed", "started", "queued"]
        recovering = await make_swarm(tmp_path)
        assert "coordinator" in (await recovering.resume(batch))["error"]
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)
    assert not process.is_alive()
    assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta"]

    other_session = await make_swarm(tmp_path, parent="other")
    assert "original parent" in (await other_session.resume(batch))["error"]
    wider_roots = await make_swarm(tmp_path, roots=[])
    assert "policy differs" in (await wider_roots.resume(batch))["error"]

    commands = REPLCommandHandler(SimpleNamespace(_swarm=recovering, active_engine="lite"))
    await commands.handle(f"/swarm resume {batch}")
    roster = read_swarm(journal, workspace, batch)
    assert roster["state"] == "partial" and roster["generation"] == 2
    assert [m["state"] for m in roster["members"]] == ["completed", "started", "completed"]
    assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta", "gamma"]

    await commands.handle(f"/swarm resume {batch} --retry-unknown")
    roster = read_swarm(journal, workspace, batch)
    assert roster["state"] == "completed" and roster["generation"] == 3
    assert all(m["state"] == "completed" for m in roster["members"])
    assert roster["members"][1]["history"] == [{"generation": 1, "state": "started"}]
    assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta", "gamma", "beta"]
    assert not (await recovering.resume(batch))["ok"]


def run_controlled_batch(root, started):
    from wairu.sessions.journal import default_journal

    async def run():
        os.chdir(root)
        swarm = await make_swarm(root, started=started)
        swarm.journal = default_journal()
        result = await swarm.run("review", "Review {{item}}", ["alpha", "beta", "gamma", "delta"])
        assert [m["ordinal"] for m in result["members"]] == [1, 2, 3, 4]
        assert not result["ok"]

    asyncio.run(run())


async def test_second_process_stops_active_and_queued_members_while_siblings_finish(
    tmp_path, monkeypatch
):
    import json

    from typer.testing import CliRunner

    from wairu.cli.main import app
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_control import member_stops

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    host = ctx.Process(target=run_controlled_batch, args=(tmp_path, started))
    host.start()
    journal = default_journal()
    try:
        assert await asyncio.to_thread(started.wait, 30)
        stream = journal.streams(str(tmp_path), "swarm")[0]
        batch = stream["id"]
        cli = CliRunner()

        def stop(member, generation=1):
            return cli.invoke(
                app,
                ["swarm", "stop", batch, "--member", str(member), "--generation", str(generation)],
            )

        def stop_selected(*selection, generation=1):
            return cli.invoke(app, ["swarm", "stop", batch, "--generation", str(generation), *selection])

        assert stop(2, generation=2).exit_code != 0
        assert stop(1).exit_code != 0
        assert stop(5).exit_code != 0
        assert stop_selected("--member", "2", "--member", "5").exit_code != 0
        assert stop_selected("--all", generation=2).exit_code != 0
        assert not member_stops(journal, str(tmp_path), batch)
        first = stop(3)
        assert first.exit_code == 0, first.output
        assert json.loads(first.stdout) == json.loads(stop(3).stdout)
        selected = stop_selected("--member", "1", "--member", "2", "--member", "3")
        assert selected.exit_code == 0, selected.output
        selection = json.loads(selected.stdout)
        assert selection["finished"] == [1]
        assert [row["member"] for row in selection["requested"]] == [2, 3]
        assert selection["requested"][1] == json.loads(first.stdout)
        active = f"{batch}/2"
        stopped = cli.invoke(app, [
            "swarm", "stop-worker", active, "--parent", stream["parent"],
            "--target", active, "--generation", "1",
        ])
        assert stopped.exit_code == 0, stopped.output
        assert json.loads(stopped.stdout)["worker_id"] == active
        await asyncio.to_thread(host.join, 10)
        assert host.exitcode == 0
        status = cli.invoke(app, ["swarm", "status", batch])
        roster = json.loads(status.stdout)
        assert [m["state"] for m in roster["members"]] == [
            "completed",
            "cancelled",
            "cancelled",
            "completed",
        ]
        assert all(m["result"]["usage"]["partial"] for m in roster["members"][1:3])
        assert roster["members"][1]["result"]["session_id"]
        assert roster["state"] == "partial"
        assert (tmp_path / "invocations").read_text().splitlines() == ["alpha", "beta", "delta"]
        assert stop(4).exit_code != 0
        assert json.loads(stop(3).stdout) == json.loads(first.stdout)
        stopped_all = stop_selected("--all")
        assert stopped_all.exit_code == 0, stopped_all.output
        assert json.loads(stopped_all.stdout) == {**selection, "finished": [1, 4]}
        timeline = cli.invoke(app, ["swarm", "timeline", batch])
        assert timeline.exit_code == 0, timeline.output
        report = json.loads(timeline.stdout)
        active, queued = report["stop_requests"]
        assert active["member"] == 2 and queued["member"] == 3
        assert "start_sequence" in active and "start_sequence" not in queued
        for request, original in zip((active, queued), selection["requested"], strict=True):
            assert request["requested_at"] == original["requested_at"]
            assert request["state"] == "acknowledged" and request["result_outcome"] == "cancelled"
            assert any(row["sequence"] == request["result_sequence"] and row.get("member") == request["member"]
                       and row["kind"] == "member.result" for row in report["batch_events"])
        recovered = await make_swarm(tmp_path)
        recovered.journal = journal
        assert "No eligible members" in (await recovered.resume(batch, retry_unknown=True))["error"]
        sibling = tmp_path / "other"
        sibling.mkdir()
        monkeypatch.chdir(sibling)
        assert stop(2).exit_code != 0
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)


async def test_durable_stop_before_coordinator_death_fences_retry_unknown(tmp_path, monkeypatch):
    import signal

    import pytest

    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_control import request_member_stop
    from wairu.sessions.swarm_timeline import inspect_swarm_timeline
    from wairu.sessions.swarm_watch import format_swarm_watch, swarm_watch_snapshot

    if not hasattr(signal, "SIGSTOP"):
        pytest.skip("requires suspending the coordinator before it can observe the stop")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    host = ctx.Process(target=run_controlled_batch, args=(tmp_path, started))
    host.start()
    journal = default_journal()
    try:
        assert await asyncio.to_thread(started.wait, 30)
        os.kill(host.pid, signal.SIGSTOP)
        await asyncio.to_thread(os.waitpid, host.pid, os.WUNTRACED)
        batch = journal.streams(str(tmp_path), "swarm")[0]["id"]
        stop = request_member_stop(journal, str(tmp_path), batch, 2, 1)
        assert read_swarm(journal, str(tmp_path), batch)["members"][1]["state"] == "stop_requested"
        active = swarm_watch_snapshot(journal, str(tmp_path), batch, [2])
        assert active["members"] == [{"member": 2, "generation": 1, "state": "stop_requested",
                                      "stop_requested_at": stop["requested_at"]}]
        assert "stop requested at " in format_swarm_watch(active)
        [pending] = inspect_swarm_timeline(journal, str(tmp_path), batch, 2)["stop_requests"]
        assert pending["state"] == "requested" and "start_sequence" in pending
    finally:
        if host.is_alive():
            host.kill()
        host.join(10)
    recovered = await make_swarm(tmp_path)
    recovered.journal = journal
    result = await recovered.resume(batch, retry_unknown=True)
    assert result["prior_member_stops"] and not result["ok"]
    assert [m["ordinal"] for m in result["members"]] == [3, 4]
    roster = read_swarm(journal, str(tmp_path), batch)
    assert roster["generation"] == 2 and roster["state"] == "partial"
    assert roster["members"][1]["state"] == "stop_unconfirmed"
    report = inspect_swarm_timeline(journal, str(tmp_path), batch, 2)
    [unconfirmed] = report["stop_requests"]
    [resumed] = [entry for entry in report["batch_events"] if entry["kind"] == "batch.resumed"]
    assert unconfirmed == {**pending, "state": "unconfirmed", "successor_sequence": resumed["sequence"]}
    assert 2 not in resumed["selected_members"]
    assert (tmp_path / "invocations").read_text().splitlines() == [
        "alpha",
        "beta",
        "gamma",
        "delta",
    ]


@pytest.mark.parametrize("recovery_state", [None, "provider_outcome_unknown"])
async def test_stop_committed_before_a_worker_failure_remains_in_force(tmp_path, monkeypatch, recovery_state):
    from wairu.sessions.swarm_control import request_member_stop
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.sessions.swarm_retry import select_retry_members
    from wairu.sessions.swarm_timeline import inspect_swarm_timeline
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    receipt = SwarmReceipts(swarm.journal, str(tmp_path), "parent")
    _, policy = swarm.plugin.review_scope()
    await receipt.record("open", "batch.opened", {
        "version": 1, "member_control": 1, "items": ["alpha", "beta"], "policy": policy,
        "description": "Test an admitted stop racing a result", "session_id": "parent",
    })
    await receipt.member_event(1, None)
    request_member_stop(swarm.journal, receipt.workspace, receipt.id, 1, generation=1)
    await receipt.member_event(1, SubagentResult(error="saved failure", recovery_state=recovery_state))
    await receipt.member_event(2, None)
    await receipt.member_event(2, SubagentResult(ok=True, summary="saved sibling"))
    roster = read_swarm(swarm.journal, receipt.workspace, receipt.id)
    assert roster["members"][0]["result"]["error"] == "saved failure"
    with pytest.raises(ValueError, match="Ineligible swarm members"):
        select_retry_members(roster, [1], retry_unknown=True)
    report = swarm_parent_report(roster, {"generation": 1})
    assert report["members"][1]["summary"] == "saved sibling" and not report["ok"]
    timeline = inspect_swarm_timeline(swarm.journal, receipt.workspace, receipt.id)
    [stop] = timeline["stop_requests"]
    assert stop["result_outcome"] == "failed" and stop["result_sequence"] == 3
    if recovery_state:
        assert report["members"][0]["state"] == "stop_unconfirmed"
        assert stop["state"] == "unconfirmed"
    else:
        assert report["members"][0]["error"] == "saved failure"
        assert stop["state"] == "result_recorded"


async def test_old_generation_stop_committed_during_resume_fences_first_send(tmp_path, monkeypatch):
    from wairu.sessions.swarm_control import request_member_stop
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.sessions.swarm_timeline import inspect_swarm_timeline

    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    workspace = str(tmp_path)
    receipt = SwarmReceipts(swarm.journal, workspace, "parent")
    _, policy = swarm.plugin.review_scope()
    await receipt.record(
        "open",
        "batch.opened",
        {
            "version": 1,
            "member_control": 1,
            "items": ["alpha", "beta"],
            "prompt_template": "Review {{item}}",
            "description": "review",
            "session_id": "parent",
            "policy": policy,
        },
    )
    with monkeypatch.context() as old_client:
        old_client.setattr(swarm.plugin, "review_items", lambda *args: None)
        assert "requires selected-member stop support" in (await swarm.resume(receipt.id))["error"]

    record = SwarmReceipts.record

    async def stop_after_roster_read(self, command, kind, body):
        if kind == "batch.resumed":
            request_member_stop(self.journal, workspace, self.id, 1, generation=1)
        await record(self, command, kind, body)

    monkeypatch.setattr(SwarmReceipts, "record", stop_after_roster_read)
    result = await swarm.resume(receipt.id)
    assert not result["ok"] and result["members"][0]["cancelled"]
    assert (tmp_path / "invocations").read_text().splitlines() == ["beta"]
    roster = read_swarm(swarm.journal, workspace, receipt.id)
    assert roster["members"][0]["history"][0]["stop_requested_at"] > 0
    assert roster["members"][1]["state"] == "completed"
    [stop] = inspect_swarm_timeline(swarm.journal, workspace, receipt.id, 1)["stop_requests"]
    assert stop["generation"] == 1 and stop["admission_sequence"] == 1
    assert stop["state"] == "no_start_recorded" and stop["successor_sequence"] == 2
    assert "start_sequence" not in stop and "result_sequence" not in stop


async def test_selected_retry_is_atomic_generation_fenced_and_preserves_skipped_work(
    tmp_path, monkeypatch
):
    import json

    from typer.testing import CliRunner

    from wairu.cli.commands import swarm as swarm_cli
    from wairu.cli.main import app
    from wairu.sessions.swarm_receipts import SwarmReceipts
    from wairu.subagents import SubagentResult

    monkeypatch.chdir(tmp_path)
    swarm = await make_swarm(tmp_path)
    receipt = SwarmReceipts(swarm.journal, str(tmp_path), "parent")
    _, policy = swarm.plugin.review_scope()
    await receipt.record(
        "open",
        "batch.opened",
        {
            "version": 1,
            "items": ["alpha", "beta", "gamma", "delta", "epsilon"],
            "prompt_template": "Review {{item}}",
            "description": "recover",
            "session_id": "parent",
            "policy": policy,
            "member_control": 1,
        },
    )
    await receipt.member_event(1, SubagentResult(ok=True))
    await receipt.member_event(2, SubagentResult(error="failed"))
    await receipt.member_event(3, None)
    await receipt.member_event(5, SubagentResult(cancelled=True))
    await receipt.record("close", "batch.closed", {"state": "partial"})
    commands = REPLCommandHandler(SimpleNamespace(_swarm=swarm, active_engine="lite"))
    for args in (
        "--member 4 --member 1",
        "--member 4 --member 6",
        "--member 3",
        "--member 5 --retry-unknown",
        "--member 4 --member 4",
        "--member 4 --generation 2",
        "--member",
        "--generation -1",
    ):
        await commands.handle(f"/swarm resume {receipt.id} {args}")
        assert read_swarm(swarm.journal, str(tmp_path), receipt.id)["generation"] == 1
        assert not (tmp_path / "invocations").exists()
    reviewed = read_swarm(swarm.journal, str(tmp_path), receipt.id)
    monkeypatch.setattr(swarm_cli, "default_journal", lambda: swarm.journal)
    cli = CliRunner().invoke(app, [
        "swarm", "request-retry", receipt.id, "--parent", "parent", "--generation", "1",
        "--at", str(reviewed["through_seq"]), "--member", "2",
    ])
    assert cli.exit_code == 0, cli.output
    queued = json.loads(cli.stdout)
    assert queued["state"] == "queued" and queued["members"] == [2]
    await commands.handle(f"/swarm resume {receipt.id} --member 4 --generation 1 --member 2")
    roster = read_swarm(swarm.journal, str(tmp_path), receipt.id)
    assert read_retry(swarm.journal, str(tmp_path), "parent", queued["id"])["state"] == "superseded"
    status = CliRunner().invoke(app, ["swarm", "retry-status", queued["id"], "--parent", "parent"])
    assert status.exit_code == 0 and json.loads(status.stdout)["state"] == "superseded"
    assert roster["state"] == "partial" and roster["generation"] == 2
    assert [m["state"] for m in roster["members"]] == [
        "completed",
        "completed",
        "started",
        "completed",
        "cancelled",
    ]
    assert (tmp_path / "invocations").read_text().splitlines() == ["beta", "delta"]
    assert (
        "Stale"
        in (await swarm.resume(receipt.id, members=[3], generation=1, retry_unknown=True))["error"]
    )
    recovered = await swarm.resume(receipt.id, members=[3], generation=2, retry_unknown=True)
    assert recovered["prior_member_stops"] and [m["ordinal"] for m in recovered["members"]] == [3]
    assert (tmp_path / "invocations").read_text().splitlines() == ["beta", "delta", "gamma"]
