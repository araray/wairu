"""Qualify workflow review batches through the installed CLI and native SDK."""

import importlib.util
import inspect
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import wairu
from wairu.plugins.line_reader import WORKFLOW_REVIEW_REVISION_CHANGED, WORKFLOW_REVIEW_REVISION_NOTICE
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.schedule_rules import format_due
from wairu.sessions.trace_export import read_trace_report
from wairu.sessions.workflow_plan import (
    SWARM_BUDGET_WAIT_PLAN_VERSION,
    SWARM_ENGINE_PLAN_VERSION,
    SWARM_ROLE_PLAN_VERSION,
    SWARM_ROUTE_PLAN_VERSION,
    SWARM_SOURCE_PLAN_VERSION,
    SWARM_STREAM_IDLE_PLAN_VERSION,
)

RITUAL = """\
id: team/review
steps:
  - id: review
    wairu:
      tool: swarm.review
      arguments:
        description: Independent review
        prompt_template: Read your assigned file {{item}} and summarize.
        items: [left.txt, right.txt]
      exports: [batch, count, text]
  - id: save
    wairu:
      tool: files.patch_file
      arguments:
        path: report.txt
        old_string: Pending
        new_string: {step: review, output: text}
"""

CLI = """\
import asyncio
import os
import signal
from wairu.cli.main import main
from wairu.plugins.line_reader import WORKFLOW_REVIEW_REVISION_CHANGED
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_receipts import SwarmReceipts, read_swarm
from wairu.sessions.swarm_streams import RecordedWorkerTurn
from wairu.sessions.tool_outcomes import tool_error_summary

if startup := os.getenv("WORKFLOW_REVIEW_STARTUP_LOG"):
    from llmcore.providers.manager import ProviderManager

    initialize = ProviderManager._initialize_configured_provider
    def record_provider(self, name, *args, **kwargs):
        with open(startup, "a", encoding="utf-8") as log:
            log.write(name + "\\n")
        return initialize(self, name, *args, **kwargs)
    ProviderManager._initialize_configured_provider = record_provider

if os.getenv("SWARM_CUT") == "review_resend_arrival":
    from pathlib import Path
    Path(os.environ["SWARM_RESEND_PID"]).write_text(str(os.getpid()))

if os.getenv("SWARM_CUT") == "slow_stream_settlement":
    from pathlib import Path
    from llmcore.routing.reservations import GuardedAttempt

    settling = Path(os.environ["SWARM_SETTLING"])
    release_settlement = Path(os.environ["SWARM_RELEASE_SETTLEMENT"])
    finish_reply = GuardedAttempt._finish_reply
    async def delay_after_charge(self, *args, **kwargs):
        await finish_reply(self, *args, **kwargs)
        settling.touch()
        async with asyncio.timeout(30):
            while not release_settlement.exists():
                await asyncio.sleep(0.025)
        await asyncio.sleep(4)
    GuardedAttempt._finish_reply = delay_after_charge

async def cut_after_left(self, workspace, batch):
    async with asyncio.timeout(10):
        while read_swarm(self.journal, workspace, batch)["members"][0]["state"] != "completed":
            await asyncio.sleep(0.01)
    os.killpg(os.getpid(), signal.SIGKILL)

record = JournalWriter.record
async def interrupt(self, command, kind, body, **kwargs):
    cut = os.getenv("SWARM_CUT")
    if cut == "in_flight" and kind == "member.result" and body["ordinal"] == 2:
        await cut_after_left(self, self.workspace, self.id)
    if cut == "review_after_members" and kind == "batch.closed" and body.get("coding_result", {}).get("ok"):
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "after_seal" and kind == "step.finished" and body.get("step") == "review":
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "after_discovery" and kind == "step.approval_requested" and body.get("step") == "review":
        os.killpg(os.getpid(), signal.SIGKILL)
    sequence = await record(self, command, kind, body, **kwargs)
    if cut == "review_before_workers" and kind == "batch.opened":
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "after_review_retry" and kind == "batch.resumed" and body.get("retry_unknown"):
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "review_budget_refusal" and kind == "recovery.blocked" and body.get("state") == "worker_budget_wait":
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "budget_waiter" and kind == "member.result" and body["result"]["ok"]:
        os.killpg(os.getpid(), signal.SIGKILL)
    if (cut == "stale_result" and kind == "tool.result"
        and tool_error_summary(body["result"]).get("error_code") == WORKFLOW_REVIEW_REVISION_CHANGED):
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "revision_invalidated" and kind == "review.source_invalidated":
        os.killpg(os.getpid(), signal.SIGKILL)
    return sequence

JournalWriter.record = interrupt
swarm_record = SwarmReceipts.record
async def before_publication(self, command, kind, body, **kwargs):
    cut = os.getenv("SWARM_CUT")
    if kind == "member.result" and (
        cut == "review_retained_all" and body["ordinal"] == 3
        or cut == "review_retained_first" and body["ordinal"] == 1
    ):
        os.killpg(os.getpid(), signal.SIGKILL)
    return await swarm_record(self, command, kind, body, **kwargs)

SwarmReceipts.record = before_publication
add = RecordedWorkerTurn.add
async def saved_reply(self, kind, key, **body):
    cut = os.getenv("SWARM_CUT")
    if (self.worker.member == 2 and kind == "attempt.settled"
        and ((cut == "saved_reply" and body.get("step") == 1)
             or (cut == "hosted_reply" and self.worker.engine is not None and body.get("calls"))
             or (cut == "lite_first_reply" and body.get("step") == 0 and body.get("calls"))
             or (cut == "hosted_feedback" and self.worker.engine is not None
                 and self.provider_attempt.get("observe_results")))):
        await cut_after_left(self, self.worker.workspace, self.worker.batch)
    await add(self, kind, key, **body)
    if cut == "hosted_context_rejected" and self.worker.member == 2 and kind == "attempt.context_rejected":
        await cut_after_left(self, self.worker.workspace, self.worker.batch)
    if cut == "after_review_native_start" and self.worker.member == 2 and kind == "attempt.started":
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "saved_page" and self.worker.member == 2 and kind == "tool.result":
        assert body["result"]["result"]["lines"]
        await cut_after_left(self, self.worker.workspace, self.worker.batch)

RecordedWorkerTurn.add = saved_reply

if marker := os.getenv("BUDGET_WAITER"):
    from pathlib import Path
    from weakref import WeakSet
    from wairu.sessions.spending import BudgetGuard

    changes = WeakSet()
    admit = BudgetGuard._admit_with_peers
    async def watch(self, peers, attempt, ceiling, reserve):
        changes.add(peers.changed)
        return await admit(self, peers, attempt, ceiling, reserve)
    BudgetGuard._admit_with_peers = watch

    wait = asyncio.Event.wait
    async def observe_wait(self):
        if self not in changes:
            return await wait(self)
        Path(marker).touch()
        await wait(self)
        if os.getenv("SWARM_CUT") == "budget_waiter":
            # Keep the waiter on the unsent side of its reservation transaction.
            await asyncio.Future()
    asyncio.Event.wait = observe_wait
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery across a process kill")
@pytest.mark.parametrize(("engine", "route_drift"), [
    ("lite", False), ("darwin", False), ("lite", True), ("darwin", True), ("lite", "competing"),
], ids=("lite", "darwin", "lite-route", "darwin-route", "lite-route-competing"))
def test_scheduled_review_waits_for_funds_at_saved_file_feedback(tmp_path, engine, route_drift):
    from benchmarks import replacement as fixture
    from llmcore.routing.reservations import SpendQuote
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_watch import format_swarm_watch, swarm_watch_snapshot
    from wairu.sessions.workflow_schedules import WorkflowSchedules
    from wairu.sessions.workflows import Workflows

    root, overlay = tmp_path / "workspace", tmp_path / "grimoire"
    root.mkdir()
    (root / "left.txt").write_text("LEFT_MARKER\n")
    (root / "right.txt").write_text("RIGHT_MARKER\n")
    report = root / "report.txt"
    report.write_text("Pending\n")
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = RITUAL.replace("      exports: [batch", "        member_engines: [null, darwin]\n      exports: [batch")
    (overlay / "rituals" / "review.ritual.yaml").write_text(ritual if engine == "darwin" else RITUAL)
    provider_entered, release_provider = threading.Event(), threading.Event()

    class Provider:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures, self.right = [], [], []

        def answer(self, body):
            assert body["stream"]
            messages = body["messages"]
            content = "\n".join(row.get("content") or "" for row in messages)
            name = "left" if "left.txt" in content else "right"
            assert f"{name}.txt" in content
            marker = name.upper() + "_MARKER"
            if name == "right":
                self.right.append(body)
                if engine == "darwin" and len(self.right) == 1:
                    assert not body.get("tools")
                    return "Plan:\n1. Read the assigned file.\n2. Report its marker.\nReasoning:\nUse the scoped reader."
            if marker in content:
                (feedback,) = [row for row in messages if marker in (row.get("content") or "")]
                assert feedback["role"] == "tool"
                assert fixture.native_feedback(messages, feedback["tool_call_id"]) == [
                    ("call", "read_file_lines"), ("reply", feedback["content"], False),
                ]
                answer = f"Final Answer: Reviewed {name}. GOAL_COMPLETE"
                if route_drift == "competing" and name == "right":
                    def finish_after_competing_resume():
                        provider_entered.set()
                        assert release_provider.wait(40), "The competing workflow runner did not return"
                        return answer

                    return finish_after_competing_resume
                return answer
            return f"{name}-read", "read_file_lines", {"path": f"{name}.txt"}

    script = Provider()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        with config.open("a") as profile:
            profile.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n'
                          '[wairu.swarm_darwin]\nplanning_mode="first"\nreflection_mode="on_failure"\n'
                          'max_tool_attempts=3\nmax_model_attempts=7\n')

        def cli(*args, cut=None, raw=False, status=0):
            env_for_call = {**env, **({"SWARM_CUT": cut} if cut else {})}
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", CLI, *flags[:2], *args], env_for_call, root, 120,
            )
            assert not expired and code == (-signal.SIGKILL if cut else status) and not script.failures, (out, err, script.failures)
            return out.decode() if raw else json.loads(out) if out else None

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(root))
        budget = ledger.create(10**9, 200)
        schedules = WorkflowSchedules(Workflows(journal, root))
        cli("workflow", "schedule", "create", "team/review", "--budget", budget, "--model-tokens", "180",
            "--at", format_due(int(time.time()) - 1), "--model-route", f"deepseek:{fixture.MODEL}?effort=none")
        worker = ("workflow", "schedule", "worker", "--once")
        offered = cli(*worker)
        run = offered["id"]
        offer = offered["steps"]["review"]
        batch = offer["call_id"]
        cli("workflow", "decide", run, offer["approval"], "approve")
        cli(*worker, cut="saved_page")
        original = read_swarm(journal, str(root), batch)
        left, right = original["members"]
        assert left["state"] == "completed" and right["state"] == "started"
        before = len(script.requests)
        assert before == 3 + int(engine == "darwin")
        held = ledger.status(budget)["available"] - 1_000
        ledger.reserve(budget, "other-work", "hold", SpendQuote("fixture", "background", "fixture", held, 1, 1, 0))
        spending_before = ledger.status(budget, attempts=True)["attempts"]

        cli(*worker, cut="review_budget_refusal")
        parked = cli(*worker)
        step = parked["steps"]["review"]
        (waiting,) = step["service"]["budget_waiting"]
        denial = waiting["denial"]
        assert waiting["ordinal"] == 2 and denial["available_nusd"] == 1_000 and denial["held_nusd"] == held
        assert parked["state"] == "recovery_pending" and step["reason"] == "review_budget_wait"
        assert step["service"]["pending_reviewers"] == [] and len(script.requests) == before
        assert parked["yielded"]["waiting_budget_extensions"] == {budget: 10**9}
        assert parked["yielded"]["waiting_budget_funds"] == {budget: denial["required_nusd"]}
        assert step["approval"] == offer["approval"] and parked["steps"]["save"]["state"] == "pending"
        assert ledger.status(budget, attempts=True)["attempts"] == spending_before
        native = swarm_watch_snapshot(journal, str(root), batch)
        assert native["members"][1]["budget_wait"]["denial"] == denial
        assert "waiting for budget" in format_swarm_watch(native)
        assert schedules.due(int(time.time())) == []
        watch = ("workflow", "watch", run, "--step", "review", "--once")
        assert cli(*watch, "--json")["steps"][0]["budget_waiting"] == [waiting]
        detail = cli(*watch, raw=True)
        assert "Reviewer 2" in detail and "waiting for shared budget funds" in detail
        if engine == "lite" and importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            run_terminal_case(
                [sys.executable, "-B", "-m", "wairu.cli.main", *flags[:2], "workflow", "attach", run],
                {**env, "TERM": "xterm-256color"},
                [((b"Reviewer 2", b"Available $0.000001"), b"\x11")],
                cwd=root, dimensions=(31, 116), line_input=False, visible=True,
            )
        ledger.extend(ledger.create(1_000, 200), 10**9)
        assert schedules.due(int(time.time())) == []
        ledger.extend(budget, 10**9 + 1_000)
        reparked = cli(*worker)
        (again,) = reparked["steps"]["review"]["service"]["budget_waiting"]
        assert again["turn_id"] == waiting["turn_id"] and again["attempt_sequence"] > waiting["attempt_sequence"]
        assert again["denial"]["available_nusd"] == 2_000 and len(script.requests) == before
        assert schedules.due(int(time.time())) == []
        ledger.transition_reserved(budget, "other-work", "hold", release=True)
        assert len(schedules.due(int(time.time()))) == 1
        if route_drift:
            pinned = config.read_text()
            history = list(journal.events(str(root), "swarm", batch))
            spending = ledger.status(budget, attempts=True)["attempts"]
            config.write_text(pinned.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
            blocked = cli(*worker)
            step = blocked["steps"]["review"]
            assert step["reason"] == "swarm_destination_changed" and step["recovery_pending"]
            assert step["service"]["budget_waiting"] == [again] and step["approval"] == offer["approval"]
            assert "waiting_budget_funds" not in blocked["yielded"] and schedules.due(int(time.time())) == []
            assert cli(*worker) is None and len(script.requests) == before
            assert ledger.status(budget, attempts=True)["attempts"] == spending
            assert list(journal.events(str(root), "swarm", batch)) == history
            detail = cli(*watch, raw=True)
            assert "Approved Swarm route changed" in detail and "last reservation refused" in detail
            if engine == "lite" and route_drift != "competing" and importlib.util.find_spec("avui") is not None:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [sys.executable, "-B", "-m", "wairu.cli.main", *flags[:2], "workflow", "attach", run],
                    {**env, "TERM": "xterm-256color"},
                    [((b"Approved Swarm route changed", b"reservation refused"), b"\x11")],
                    cwd=root, dimensions=(32, 120), line_input=False, visible=True,
                )
            config.write_text(pinned)
            if route_drift == "competing":
                with ThreadPoolExecutor(max_workers=1) as executor:
                    winner = executor.submit(cli, "workflow", "run", run)
                    try:
                        assert provider_entered.wait(40), "The recovered reviewer never reached the provider"
                        code, expired, _, error = fixture.invoke(
                            sys.executable, ["-B", "-m", "wairu.cli.main", *flags[:2], "workflow", "run", run],
                            env, root, 30,
                        )
                        assert not expired and code == 2 and b"Another coordinator owns this stream" in error
                        assert len(script.requests) == before + 1
                    finally:
                        release_provider.set()
                    recovered = winner.result(timeout=45)
            else:
                recovered = cli("workflow", "run", run)
        else:
            recovered = cli(*worker)
        review = recovered["steps"]["review"]
        assert recovered["id"] == run and review["state"] == "succeeded" and review["approval"] == offer["approval"]
        assert ledger.status(budget)["limit"] == 10**9 + 1_000
        assert len(script.requests) == before + 1
        assert recovered["steps"]["save"]["state"] == "awaiting_approval" and report.read_text() == "Pending\n"
        final = read_swarm(journal, str(root), batch)
        assert final["members"][0]["result"] == left["result"]
        assert len(review["service"]["members"][1]["read_receipts"]) == 1
        with journal.transaction() as db:
            read_count = db.execute("SELECT COUNT(*) FROM events WHERE stream=? AND kind='tool.result'",
                                    (waiting["turn_id"],)).fetchone()[0]
        assert read_count == 1
        attempts = ledger.status(budget, attempts=True)["attempts"]
        assert len(attempts) == len(script.requests) + 1 and sum(row["state"] == "settled" for row in attempts) == len(script.requests)


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize("right_review", (
    "darwin", "stale-darwin", "stale-lite", "late-darwin", "late-lite", "delivered-darwin",
))
def test_workflow_recovers_a_pending_review_with_the_original_engine_and_file(tmp_path, right_review):
    from benchmarks import replacement as fixture
    from wairu.sessions.swarm_reads import read_receipts

    pytest.importorskip("openai")
    stale = right_review.startswith(("stale", "late"))
    saved_page = right_review.startswith("late")
    darwin = right_review.endswith("darwin")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for path, marker in (("left.txt", "LEFT_MARKER"), ("right.txt", "RIGHT_MARKER"), ("report.txt", "Pending")):
        (workspace / path).write_text(marker + "\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "review.ritual.yaml").write_text(
        RITUAL.replace("      exports: [batch", "        member_engines: [null, darwin]\n      exports: [batch")
        if darwin else RITUAL
    )
    launcher = tmp_path / "wairu"
    launcher.write_text(f"#!{sys.executable}\n{CLI}")
    launcher.chmod(0o700)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.lite_calls = self.right_calls = 0

        def answer(self, body):
            assert body.get("stream") and body.get("max_tokens") == 180
            messages = body["messages"]
            text = "\n".join(message.get("content") or "" for message in messages)
            readers = [tool["function"]["name"] for tool in body.get("tools", [])]
            if "left.txt" in text:
                self.lite_calls += 1
                assert readers == ["read_file_lines"]
                if self.lite_calls == 1:
                    return "lite-read", "read_file_lines", {"path": "left.txt"}
                assert self.lite_calls == 2 and "LEFT_MARKER" in text
                return "Lite confirmed the left file. GOAL_COMPLETE"
            assert "right.txt" in text and "LEFT_MARKER" not in text
            self.right_calls += 1
            if not darwin:
                assert self.right_calls == 1 and readers == ["read_file_lines"]
                return "right-read", "read_file_lines", {"path": "right.txt"}
            if self.right_calls == 1:
                assert not readers
                return "Plan:\n1. Read the assigned file.\n2. Report its marker.\nReasoning:\nUse the numbered reader."
            if self.right_calls == 2:
                assert readers == ["read_file_lines"]
                return "darwin-read", "read_file_lines", {"path": "right.txt"}
            assert self.right_calls == 3 and not stale
            evidence = [message for message in messages if "RIGHT_MARKER" in (message.get("content") or "")]
            assert len(evidence) == 1 and evidence[0]["role"] == "tool" and evidence[0]["tool_call_id"]
            return "Final Answer: Darwin confirmed the right file. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        config.write_text(config.read_text() + (
            f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n"
            '[wairu.swarm_darwin]\nplanning_mode="first"\nreflection_mode="on_failure"\n'
            'max_tool_attempts=3\nmax_model_attempts=7\n'
        ))

        def cli(*args, fault=None, status=0):
            child = {**env, **({"SWARM_CUT": fault} if fault else {})}
            code, expired, stdout, stderr = fixture.invoke(launcher, [*flags[:2], *args], child, workspace, 60)
            assert not expired and code == status and not script.failures, (stdout, stderr, script.failures)
            return json.loads(stdout) if stdout and not fault else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "180")["budget_id"]
        run = cli("workflow", "open", "team/review", "--budget", budget, "--model-tokens", "180",
                  "--model-route", f"deepseek:{fixture.MODEL}?effort=none")
        if darwin:
            assert run["plan"]["version"] == SWARM_ENGINE_PLAN_VERSION
            binding = run["plan"]["review_engines"]["darwin"]
            assert binding["max_tool_attempts"] == 3 and binding["workflow_reader"]
        config.write_text(config.read_text().replace('planning_mode="first"', 'planning_mode="always"')
                          .replace("max_tool_attempts=3", "max_tool_attempts=1"))
        review = cli("workflow", "run", run["id"])["steps"]["review"]
        if darwin:
            assert review["request"]["review"]["member_engines"] == [None, binding]
        if darwin and importlib.util.find_spec("avui") is not None:
            from wairu.tui.workflow_inspector import _approval_body

            preview = _approval_body("review", "swarm.review", review)
            assert "Lite · 1 reviewer" in preview and "Darwin · 1 reviewer" in preview
        assert not script.requests
        cli("workflow", "decide", run["id"], review["approval"], "approve")
        cut = "hosted_reply" if darwin else "lite_first_reply"
        cli("workflow", "run", run["id"], fault="saved_page" if saved_page else cut, status=-signal.SIGKILL)
        batch = review["call_id"]
        stopped = cli("swarm", "status", batch)
        assert [member["state"] for member in stopped["members"]] == ["completed", "started"]
        assert [member.get("engine", "lite") for member in stopped["members"]] == ["lite", "darwin" if darwin else "lite"]
        assert script.lite_calls == 2 and script.right_calls == (2 if darwin else 1)
        if stale:
            (workspace / "right.txt").write_text("UNAPPROVED_SOURCE_MARKER\n")
            request_count = len(script.requests)
            cli("workflow", "run", run["id"], fault="revision_invalidated" if saved_page else "stale_result",
                status=-signal.SIGKILL)
            assert len(script.requests) == request_count
            if saved_page:
                (workspace / "right.txt").write_text("RIGHT_MARKER\n")
        else:
            cli("workflow", "run", run["id"], fault="hosted_feedback", status=-signal.SIGKILL)
            assert script.lite_calls == 2 and script.right_calls == 3
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            [prepared] = read_receipts(journal, str(workspace), batch, member=2)
            assert not prepared["confirmation"]
            if right_review == "delivered-darwin":
                (workspace / "right.txt").write_text("UNAPPROVED_SOURCE_MARKER\n")
            cli("workflow", "run", run["id"], fault="after_seal", status=-signal.SIGKILL)
            assert script.lite_calls == 2 and script.right_calls == 3
            [delivered] = read_receipts(journal, str(workspace), batch, member=2)
            assert delivered["id"] == prepared["id"] and delivered["confirmation"]["recovered"]
    if stale:
        resumed = cli("workflow", "run", run["id"], status=1)
        review = resumed["steps"]["review"]
        assert review["reason"] == WORKFLOW_REVIEW_REVISION_CHANGED and review["state"] == "failed"
        assert review["service"]["changed_source_members"] == [2]
        assert review["service"]["diagnostic"] == WORKFLOW_REVIEW_REVISION_NOTICE
        left, right = review["service"]["members"]
        assert left["ok"] and len(left["read_receipts"]) == 1
        assert not right["ok"] and not right["read_receipts"]
        assert right["summary"] == WORKFLOW_REVIEW_REVISION_NOTICE
        assert resumed["steps"]["save"]["state"] == "skipped"
        assert (workspace / "report.txt").read_text() == "Pending\n"
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(attempts) == request_count and all(row["state"] == "settled" for row in attempts)
        assert cli("workflow", "run", run["id"], status=1)["steps"] == resumed["steps"]
        provider_requests = json.dumps(script.requests)
        assert "UNAPPROVED_SOURCE_MARKER" not in provider_requests and "RIGHT_MARKER" not in provider_requests
        assert set(member["state"] for member in cli("swarm", "status", batch)["members"]) == {"completed", "failed"}
        timeline = cli("swarm", "timeline", batch, "--member", "2")
        assert "UNAPPROVED_SOURCE_MARKER" not in json.dumps(timeline)
        assert any(row["kind"] == "turn.closed" for row in timeline["worker_events"])
        if saved_page:
            from wairu.sessions.swarm_timeline import format_swarm_timeline

            [invalidated] = [row for row in timeline["worker_events"] if row["kind"] == "review.source_invalidated"]
            [read] = [row for row in timeline["worker_events"] if row["kind"] == "tool.result"]
            assert invalidated["invalidated_read_sequence"] == read["sequence"]
            assert read["outcome"] == "succeeded"
            assert "Approved source changed before model dispatch" in format_swarm_timeline(timeline)
        if importlib.util.find_spec("avui") is not None:
            from wairu.tui.workflow_inspector import _step_detail

            detail = _step_detail({"tool": "swarm.review", "needs": []}, review, None)
            assert WORKFLOW_REVIEW_REVISION_NOTICE in detail and "right.txt · approved source changed" in detail
            if darwin and saved_page:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [str(launcher), *flags[:2], "workflow", "attach", run["id"]],
                    {**env, "TERM": "xterm-256color"},
                    [(b"Enter Detail", b"\r"), (b"The approved source changed.", b"\x11")],
                    cwd=workspace, dimensions=(28, 100), line_input=False, visible=True,
                )
        return
    resumed = cli("workflow", "run", run["id"])
    review = resumed["steps"]["review"]
    assert review["state"] == "succeeded" and review["recovery"] == "sealed_swarm"
    rows = json.loads(review["outputs"]["text"])
    assert [row["engine"] for row in rows] == ["lite", "darwin"]
    assert all(row["ok"] and len(row["read_receipts"]) == 1 for row in rows)
    assert "UNAPPROVED_SOURCE_MARKER" not in json.dumps(script.requests)
    assert resumed["steps"]["save"]["state"] == "awaiting_approval"
    assert (workspace / "report.txt").read_text() == "Pending\n"
    attempts = cli("budget", "show", budget, "--attempts")["attempts"]
    assert len(attempts) == 5 and all(row["state"] == "settled" for row in attempts)
    timeline = cli("swarm", "timeline", batch, "--member", "2")
    phases = [entry for entry in timeline["worker_events"] if entry["kind"] == "attempt.started"]
    assert len(phases) == 3 and [entry["generation"] for entry in phases] == [1, 1, 2]


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize("mode", ["shorter-native-history", "pinned-full-history", "retained-read", "stale"])
def test_workflow_darwin_context_retry_keeps_required_native_read(tmp_path, mode):
    from benchmarks import replacement as fixture
    from llmcore.context.native_input import measure_native_input
    from wairu.sessions.swarm_reads import read_receipts

    keep_confirmed, retained_middle = mode == "pinned-full-history", mode == "retained-read"
    verdict_line = 18 if retained_middle else 17
    refused_request = 5 if retained_middle else 4
    workspace, overlay = tmp_path / "workspace", tmp_path / "grimoire"
    workspace.mkdir()
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "review.ritual.yaml").write_text(
        RITUAL.replace("      exports: [batch", "        member_engines: [null, darwin]\n      exports: [batch"),
    )
    (workspace / "left.txt").write_text("LEFT_MARKER\n")
    earlier = "".join(f"EARLIER_ROW_{index} " + "x" * 70 + "\n" for index in range(16))
    source = workspace / "right.txt"
    source.write_text(earlier + ("RIGHT_INTERMEDIATE\n" if retained_middle else "") + "RIGHT_VERDICT\n")
    (workspace / "report.txt").write_text("Pending\n")
    launcher = tmp_path / "wairu"
    launcher.write_text(f"#!{sys.executable}\n{CLI}")
    launcher.chmod(0o700)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures, self.right = [], [], []

        def answer(self, body):
            messages = body["messages"]
            text = "\n".join(row["content"] or "" for row in messages)
            if "left.txt" in text:
                if "LEFT_MARKER" in text:
                    return "Final Answer: Verified the left file. GOAL_COMPLETE"
                return "left", "read_file_lines", {"path": "left.txt"}
            self.right.append(body)
            request = len(self.right)
            if request == 1:
                return "Plan:\n1. Review the earlier lines.\n2. Read and report the final verdict."
            if request == 2:
                return "earlier", "read_file_lines", {"path": "right.txt", "offset": 1, "limit": 16}
            if request == 3:
                assert "EARLIER_ROW_0" in text and "RIGHT_VERDICT" not in text
                if retained_middle:
                    return "middle", "read_file_lines", {"path": "right.txt", "offset": 17, "limit": 1}
                return "verdict", "read_file_lines", {"path": "right.txt", "offset": verdict_line, "limit": 1}
            if retained_middle and request == 4:
                assert "RIGHT_INTERMEDIATE" in text
                return "verdict", "read_file_lines", {"path": "right.txt", "offset": verdict_line, "limit": 1}
            if request == refused_request:
                assert "EARLIER_ROW_0" in text and "RIGHT_VERDICT" in text
                return fixture.HttpFailure(400, {"code": "context_length_exceeded", "message": "Oversized review input."})
            assert request == refused_request + 1 and "older_iterations_omitted" in text and "RIGHT_VERDICT" in text
            assert ("EARLIER_ROW_0" in text) is keep_confirmed
            assert ("RIGHT_INTERMEDIATE" in text) is retained_middle
            feedback, = [row for row in messages if row["role"] == "tool" and "RIGHT_VERDICT" in row["content"]]
            assert fixture.native_feedback(messages, feedback["tool_call_id"]) == [
                ("call", "read_file_lines"), ("reply", feedback["content"], False),
            ]
            assert all(new < old for new, old in zip(
                measure_native_input(body), measure_native_input(self.right[-2]), strict=True,
            ))
            return "Final Answer: Verified the right verdict. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        profile = config.read_text() + (
            f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n"
            "[wairu.swarm_darwin]\nplanning_mode=\"first\"\nreflection_mode=\"on_failure\"\n"
            f"max_tool_attempts=4\nmax_model_attempts=6\nretry_history_iterations={2 if retained_middle else 1}\n"
        )
        if keep_confirmed:
            profile += "retry_omit_confirmed_reads=false\n"
        if retained_middle:
            # The short content cap cuts the marker. Native call identities still preserve the retained pair.
            profile += "[wairu.swarm_darwin.history_limits]\nretry_excerpt_chars=28\n"
        config.write_text(profile)

        def cli(*args, fault=None, status=0):
            child = {**env, **({"SWARM_CUT": fault} if fault else {})}
            code, expired, stdout, stderr = fixture.invoke(launcher, [*flags[:2], *args], child, workspace, 65)
            assert not script.failures, script.failures
            assert not expired and code == (-signal.SIGKILL if fault else status), (stdout, stderr)
            return json.loads(stdout) if not fault else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "180")["budget_id"]
        run = cli("workflow", "open", "team/review", "--budget", budget, "--model-tokens", "180",
                  "--model-route", f"deepseek:{fixture.MODEL}?effort=none")["id"]
        review = cli("workflow", "run", run)["steps"]["review"]
        cli("workflow", "decide", run, review["approval"], "approve")
        cli("workflow", "run", run, fault="hosted_context_rejected")
        assert len(script.right) == refused_request and len(script.requests) == refused_request + 2
        batch = review["call_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        before = read_receipts(journal, str(workspace), batch, member=2)
        assert [bool(row["confirmation"]) for row in before] == [True] * (2 if retained_middle else 1) + [False]
        config.write_text(profile.replace("retry_omit_confirmed_reads=false\n", "").replace(
            "[wairu.swarm_darwin]\n", f"[wairu.swarm_darwin]\nretry_omit_confirmed_reads={json.dumps(keep_confirmed)}\n",
        ))
        if mode == "stale":
            source.write_text("UNAPPROVED_RIGHT_VERDICT\n")
            stopped = cli("workflow", "run", run, status=1)
            assert stopped["steps"]["review"]["reason"] == WORKFLOW_REVIEW_REVISION_CHANGED
            assert len(script.requests) == refused_request + 2
            return
        resumed = cli("workflow", "run", run)
        assert resumed["steps"]["review"]["state"] == "succeeded"
        assert resumed["steps"]["save"]["state"] == "awaiting_approval"
        after = read_receipts(journal, str(workspace), batch, member=2)
        assert [row["id"] for row in after] == [row["id"] for row in before]
        assert [row["confirmation"] for row in after[:-1]] == [row["confirmation"] for row in before[:-1]]
        assert after[-1]["confirmation"]
        timeline = cli("swarm", "timeline", batch, "--member", "2")
        retry, = [row for row in timeline["worker_events"] if row.get("darwin_context_retry")]
        assert retry.get("darwin_omitted_read_pairs", 0) == int(not keep_confirmed)
        assert len(script.right) == refused_request + 1 and len(script.requests) == refused_request + 3


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
def test_workflow_reviews_committed_git_head_after_checkout_changes(tmp_path):
    from benchmarks import replacement as fixture
    from tests.unit.test_workflow_git import git
    from wairu.sessions.swarm_reads import inspect_read_evidence, read_receipts, worker_read_quote

    pytest.importorskip("openai")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    git(workspace, "init", "--quiet")
    git(workspace, "config", "user.name", "Workflow Fixture")
    git(workspace, "config", "user.email", "fixture@example.invalid")
    sources = {"left.txt": "LEFT_MARKER", "right.txt": "RIGHT_MARKER"}
    for path in sources:
        (workspace / path).write_text("Base\n")
    git(workspace, "add", ".")
    git(workspace, "commit", "-qm", "Base")
    base = git(workspace, "rev-parse", "HEAD")
    for path, marker in sources.items():
        (workspace / path).write_text(marker + "\n")
    git(workspace, "commit", "-qam", "Review these bytes")
    head = git(workspace, "rev-parse", "HEAD")
    (workspace / "report.txt").write_text("Pending\n")

    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "review.ritual.yaml").write_text(
        RITUAL.replace("steps:\n", f"""steps:
  - id: changes
    wairu:
      tool: git.changed_files
      arguments: {{base: "{base}", head: "{head}"}}
      exports: [files]
""").replace("        items: [left.txt, right.txt]", """        items: {step: changes, output: files}
        source: {input: source}
        member_engines: [lite, darwin]""")
    )
    launcher = tmp_path / "wairu"
    launcher.write_text(f"#!{sys.executable}\n{CLI}")
    launcher.chmod(0o700)
    inputs = tmp_path / "inputs.json"

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.calls = dict.fromkeys(sources, 0)

        def answer(self, body):
            messages = body["messages"]
            text = "\n".join(row.get("content") or "" for row in messages)
            assert "LOCAL_ONLY" not in text
            [path] = [path for path in sources if path in text]
            self.calls[path] += 1
            choices = [tool["function"]["name"] for tool in body.get("tools", [])]
            if path == "right.txt" and self.calls[path] == 1:
                assert not choices
                return "Plan:\n1. Read the assigned file.\n2. Report the marker."
            if self.calls[path] == (1 if path == "left.txt" else 2):
                assert choices == ["read_file_lines"]
                return f"read-{path}", "read_file_lines", {"path": path, "tail_lines": 1}
            [page] = [row["content"] for row in messages
                      if row["role"] == "tool" and sources[path] in row["content"]]
            assert json.loads(page)["workflow_git"]["head"] == head
            return ("Final Answer: " if path == "right.txt" else "") + "Verified the Git blob. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        config.write_text(config.read_text() + (
            f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n"
            '[wairu.swarm_darwin]\nplanning_mode="first"\n'
        ))

        def cli(*args, fault=None, status=0):
            child = {**env, **({"SWARM_CUT": fault} if fault else {})}
            code, expired, stdout, stderr = fixture.invoke(launcher, [*flags[:2], *args], child, workspace, 120)
            assert not expired and code == status and not script.failures, (stdout, stderr, script.failures)
            return json.loads(stdout) if stdout and not fault else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "180")["budget_id"]

        def open_run(mode):
            inputs.write_text(json.dumps({"source": mode}))
            return cli("workflow", "open", "team/review", "--inputs", str(inputs), "--budget", budget,
                       "--model-tokens", "180", "--model-route", f"deepseek:{fixture.MODEL}?effort=none")

        (workspace / "left.txt").write_text("LOCAL_ONLY\n")
        live = cli("workflow", "run", open_run("worktree")["id"], status=1)
        assert "differs from its committed Git revision" in live["steps"]["review"]["reason"]
        assert not script.requests

        run = open_run("git-head")
        assert run["plan"]["version"] == SWARM_SOURCE_PLAN_VERSION
        offer = cli("workflow", "run", run["id"])["steps"]["review"]
        assert offer["state"] == "awaiting_approval"
        assert [row["git"]["head"] for row in offer["request"]["review"]["files"]] == [head, head]
        if importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            run_terminal_case(
                [str(launcher), *flags[:2], "workflow", "attach", run["id"]],
                {**env, "TERM": "xterm-256color"},
                [
                    ((b"Awaiting approval", b"State: [+] succeeded"), b"\x1b[B"),
                    (b"State: [?] waiting-approval", b"a"),
                    ((b"Committed Git head", head.encode()), b"\x11"),
                ],
                cwd=workspace, dimensions=(28, 100), line_input=False, visible=True,
            )
        (workspace / "right.txt").unlink()
        git(workspace, "commit", "-qam", "Advance the checkout")
        cli("workflow", "decide", run["id"], offer["approval"], "approve")
        cli("workflow", "run", run["id"], fault="hosted_reply", status=-signal.SIGKILL)
        assert script.calls == {"left.txt": 2, "right.txt": 2}
        cli("workflow", "run", run["id"], fault="after_seal", status=-signal.SIGKILL)
        assert script.calls == {"left.txt": 2, "right.txt": 3}

    result = cli("workflow", "run", run["id"])["steps"]
    assert result["review"]["recovery"] == "sealed_swarm"
    members = json.loads(result["review"]["outputs"]["text"])
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    for ordinal, (row, path) in enumerate(zip(members, sources, strict=True), 1):
        source = {"head": head, "blob": git(workspace, "rev-parse", f"{head}:{path}")}
        assert row["ok"] and row["git"] == source
        [receipt] = read_receipts(journal, str(workspace), offer["call_id"], member=ordinal)
        assert receipt["confirmation"] and receipt["workflow_git"] == source
        assert row["read_receipts"] == [receipt["id"]]
        quote = worker_read_quote(inspect_read_evidence(journal, str(workspace), offer["call_id"], receipt["id"]))
        assert f"Git head commit {head}" in quote and sources[path] in quote and "LOCAL_ONLY" not in quote
    assert result["save"]["state"] == "awaiting_approval"
    assert not (workspace / "right.txt").exists() and (workspace / "left.txt").read_text() == "LOCAL_ONLY\n"
    attempts = cli("budget", "show", budget, "--attempts")["attempts"]
    assert len(attempts) == 5 and all(row["state"] == "settled" for row in attempts)


@pytest.mark.parametrize(("engine", "source_changed", "scheduled", "retry_budget"), [
    ("lite", False, False, None), ("darwin", False, False, None),
    ("darwin", True, False, None), ("lite", False, True, None),
    ("lite", False, True, "finish"), ("darwin", False, True, "finish"),
    ("lite", False, True, "interrupt-on-send"), ("lite", False, True, "route-drift"),
], ids=("lite", "darwin", "darwin-changed-source", "scheduled-lite", "lite-budget", "darwin-budget",
        "lite-resend-paid", "lite-resend-route"))
def test_workflow_parks_an_idle_review_and_resends_only_the_authorized_member(
    tmp_path, engine, source_changed, scheduled, retry_budget,
):
    from benchmarks import replacement as fixture
    from llmcore.routing.observations import StreamActivity
    from llmcore.routing.reservations import SpendQuote
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_reads import read_receipts

    if retry_budget and os.name != "posix":
        pytest.skip("exercises a process kill after admitting the retry")
    pytest.importorskip("openai")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name, text in (("left.txt", "LEFT_MARKER"), ("right.txt", "RIGHT_MARKER"), ("report.txt", "Pending")):
        (workspace / name).write_text(text)
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "review.ritual.yaml").write_text(RITUAL.replace(
        "      exports: [batch", f"        member_engines: [lite, {engine}]\n      exports: [batch",
    ))
    release, stalled = threading.Event(), threading.Event()
    darwin = engine == "darwin"
    resend_pid = tmp_path / "swarm-resend.pid"
    settling = tmp_path / "settling"
    release_settlement = tmp_path / "release-settlement"
    idle_seconds = 8 if retry_budget == "route-drift" else 3

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.left_calls = self.right_calls = 0
            self.feedback = []

        def answer(self, body):
            messages = body["messages"]
            text = "\n".join(row.get("content") or "" for row in messages)
            if "left.txt" in text:
                self.left_calls += 1
                if self.left_calls == 1:
                    return "left-read", "read_file_lines", {"path": "left.txt"}
                assert self.left_calls == 2 and "LEFT_MARKER" in text
                return "Left verified. GOAL_COMPLETE"
            assert "right.txt" in text
            self.right_calls += 1
            if darwin and self.right_calls == 1:
                return "Plan:\n1. Read the assigned file.\n2. Report its marker."
            if self.right_calls == (2 if darwin else 1):
                return "right-read", "read_file_lines", {"path": "right.txt"}
            [page] = [row for row in messages if row["role"] == "tool" and "RIGHT_MARKER" in row["content"]]
            self.feedback.append(page)
            if len(self.feedback) == 1:
                def idle():
                    stalled.set()
                    assert release.wait(45)
                    return None

                return idle
            assert len(self.feedback) == 2 and self.feedback[0] == self.feedback[1]
            if retry_budget == "interrupt-on-send":
                os.killpg(int(resend_pid.read_text()), signal.SIGKILL)
                return None
            return ("Final Answer: " if darwin else "") + "Right verified. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        env["SWARM_RESEND_PID"] = str(resend_pid)
        env["SWARM_SETTLING"] = str(settling)
        env["SWARM_RELEASE_SETTLEMENT"] = str(release_settlement)
        config = Path(flags[1])
        config.write_text(config.read_text().replace(
            "[wairu.protocol]\n", f"[wairu.protocol]\nstream_idle_seconds={idle_seconds}\n",
        ) + (
            f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n"
            '[wairu.swarm_darwin]\nplanning_mode="first"\n'
        ))

        def cli(*args, status=0, cut=None, raw=False, slow_stream_settlement=False):
            fault = cut or ("slow_stream_settlement" if slow_stream_settlement else None)
            prefix = ["-B", "-c", CLI] if fault else ["-B", "-m", "wairu.cli.main"]
            child = {**env, **({"SWARM_CUT": fault} if fault else {})}
            code, expired, stdout, stderr = fixture.invoke(
                sys.executable, [*prefix, *flags[:2], *args], child, workspace, 100,
            )
            assert not expired and code == (-signal.SIGKILL if cut else status) and not script.failures, (
                stdout, stderr, script.failures,
            )
            return stdout.decode() if raw else json.loads(stdout) if stdout and not cut else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "180")["budget_id"]
        authority = ("team/review", "--budget", budget, "--model-tokens", "180",
                     "--model-route", f"deepseek:{fixture.MODEL}?effort=none")
        if scheduled:
            schedule = cli("workflow", "schedule", "create", *authority, "--every", "3600",
                           "--at", format_due(int(time.time()) - 1))
        else:
            opened = cli("workflow", "open", *authority)
        config.write_text(config.read_text().replace(f"stream_idle_seconds={idle_seconds}", "stream_idle_seconds=0"))
        run = cli("workflow", "schedule", "worker", "--once") if scheduled else cli("workflow", "run", opened["id"])
        assert run["plan"]["version"] == SWARM_STREAM_IDLE_PLAN_VERSION
        offer = run["steps"]["review"]
        assert offer["request"]["review"]["stream_idle_seconds"] == idle_seconds
        cli("workflow", "decide", run["id"], offer["approval"], "approve")
        try:
            parked = cli("workflow", "schedule", "worker", "--once") if scheduled else cli(
                "workflow", "run", run["id"], status=1,
            )
        finally:
            release.set()
        assert stalled.is_set()
        assert parked["state"] == "recovery_pending" and parked["steps"]["save"]["state"] == "pending"
        review = parked["steps"]["review"]
        assert review["state"] == "running"
        assert review["service"]["pending_reviewers"] == [{"ordinal": 2, "state": "provider_outcome_unknown"}]
        [watched] = cli("workflow", "watch", run["id"], "--step", "review", "--once", "--json")["steps"]
        assert watched["recovery_pending"] and watched["pending_reviewers"] == review["service"]["pending_reviewers"]
        [left_proof] = review["service"]["members"][0]["read_receipts"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        if scheduled:
            from wairu.sessions.workflow_schedules import WorkflowSchedules
            from wairu.sessions.workflows import Workflows

            assert parked["yielded"]["state"] == "recovery_pending"
            started = len(script.requests)
            assert cli("workflow", "schedule", "worker", "--once") is None
            assert len(script.requests) == started
            schedules = WorkflowSchedules(Workflows(journal, workspace))
            next_due = schedules.show(schedule["id"])["next_due_utc"]
            schedules.deliver(next_due)
            assert schedules.due(next_due) == []
            assert schedules.show(schedule["id"])["overlap_skipped"] == 1
            assert schedules.show(schedule["id"])["last_run"] == run["id"]
        batch = offer["call_id"]
        if darwin and importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            run_terminal_case(
                [sys.executable, "-B", "-m", "wairu.cli.main", *flags[:2], "workflow", "attach", run["id"]],
                {**env, "TERM": "xterm-256color"},
                [((b"Recovery pending", b"--retry-review review:2"), b"\x11")],
                cwd=workspace, dimensions=(28, 100), line_input=False, visible=True,
            )
        [prepared] = read_receipts(journal, str(workspace), batch, member=2)
        assert not prepared["confirmation"]
        timeline = cli("swarm", "timeline", batch, "--member", "2")
        assert any(
            row.get("provider_diagnostics", {}).get("failure", {}).get("timeout_scope") == "stream_idle"
            for row in timeline["worker_events"]
        )
        started = len(script.requests)
        assert started == (5 if darwin else 4)
        refreshed = cli("workflow", "run", run["id"], status=1)
        assert refreshed["state"] == "recovery_pending" and len(script.requests) == started
        cli("workflow", "run", run["id"], "--retry-review", "review:1", status=2)
        assert len(script.requests) == started
        retry = ("workflow", "run", run["id"], "--retry-review", "review:2")
        if retry_budget:
            ledger = BudgetLedger(journal, str(workspace))
            held = ledger.status(budget)["available"] - 1_000
            ledger.reserve(budget, "other-work", "hold", SpendQuote("fixture", "background", "fixture", held, 1, 1, 0))
            spending = ledger.status(budget, attempts=True)["attempts"]
            cli(*retry, cut="after_review_native_start" if darwin else "after_review_retry")
            [authorized] = [row for row in journal.events(str(workspace), "swarm", batch)
                            if row["kind"] == "batch.resumed" and row["body"].get("retry_unknown")]
            worker = ("workflow", "schedule", "worker", "--once")
            cli(*worker, cut="review_budget_refusal")
            waiting = cli(*worker)
            service = waiting["steps"]["review"]["service"]
            assert service["generation"] == authorized["body"]["generation"]
            assert service["pending_reviewers"] == []
            assert service["review_resend"] == {
                "ordinal": 2, "generation": authorized["body"]["generation"], "sequence": authorized["seq"],
            }
            (waiter,) = service["budget_waiting"]
            assert waiter["ordinal"] == 2 and waiter["denial"]["available_nusd"] == 1_000
            assert waiting["yielded"]["waiting_budget_funds"] == {budget: waiter["denial"]["required_nusd"]}
            assert len(script.requests) == started and schedules.due(int(time.time())) == []
            watch = ("workflow", "watch", run["id"], "--step", "review", "--once")
            assert cli(*watch, "--json")["steps"][0]["review_resend"] == service["review_resend"]
            assert "Resend authorized for reviewer 2" in cli(*watch, raw=True)
            if retry_budget == "interrupt-on-send":
                ledger.transition_reserved(budget, "other-work", "hold", release=True)
                cli(*worker, cut="review_resend_arrival")
                assert len(script.requests) == started + 1 and len(schedules.due(int(time.time()))) == 1
                recovered = cli(*worker)
                resumed = recovered["steps"]["review"]["service"]
                assert resumed["pending_reviewers"] == [{"ordinal": 2, "state": "provider_outcome_unknown"}]
                assert "review_resend" not in resumed and len(script.requests) == started + 1
                charges = [row for row in ledger.status(budget, attempts=True)["attempts"] if row["id"] != "hold"]
                assert charges[-1]["state"] == "started"
                assert charges[-1]["owner"] == f"swarm/{batch}/generation/{authorized['body']['generation']}/member/2"
                assert charges[:-1] == [row for row in spending if row["id"] != "hold"]
                assert recovered["steps"]["save"]["state"] == "pending" and schedules.due(int(time.time())) == []
                return
            if not darwin and retry_budget == "finish" and importlib.util.find_spec("avui") is not None:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [sys.executable, "-B", "-m", "wairu.cli.main", *flags[:2], "workflow", "attach", run["id"]],
                    {**env, "TERM": "xterm-256color"},
                    [((b"Resend authorized for reviewer 2", b"Available $0.000001"), b"\x11")],
                    cwd=workspace, dimensions=(32, 120), line_input=False, visible=True,
                )
            if retry_budget == "route-drift":
                ledger.transition_reserved(budget, "other-work", "hold", release=True)
                pinned = config.read_text()
                config.write_text(pinned.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
                blocked = cli(*worker)
                step = blocked["steps"]["review"]
                assert step["reason"] == "swarm_destination_changed" and step["recovery_pending"]
                assert step["service"]["review_resend"] == service["review_resend"]
                assert step["service"]["budget_waiting"] == [waiter] and not schedules.due(int(time.time()))
                assert len(script.requests) == started and cli(*worker) is None
                config.write_text(pinned)
                finished = cli("workflow", "run", run["id"])
            else:
                ledger.extend(budget, 10**9 + 1_000)
                (new_wait,) = cli(*worker)["steps"]["review"]["service"]["budget_waiting"]
                assert new_wait["turn_id"] == waiter["turn_id"] and new_wait["denial"]["available_nusd"] == 2_000
                assert ledger.status(budget, attempts=True)["attempts"] == spending and len(script.requests) == started
                assert schedules.due(int(time.time())) == []
                ledger.transition_reserved(budget, "other-work", "hold", release=True)
                assert len(schedules.due(int(time.time()))) == 1
                if hasattr(StreamActivity, "drained"):
                    with ThreadPoolExecutor(max_workers=1) as caller:
                        dispatched = caller.submit(cli, *worker, slow_stream_settlement=True)
                        try:
                            deadline = time.monotonic() + 30
                            while not settling.exists() and not dispatched.done() and time.monotonic() < deadline:
                                time.sleep(0.025)
                            assert settling.is_file() and not dispatched.done()
                            watch = ("swarm", "watch", batch, "--member", "2", "--once")
                            [live] = cli(*watch, "--json")["members"]
                            activity = live["activity"]
                            assert activity["phase"] == "model_request" and live["state"] == "started"
                            drain = activity["stream_drain"]
                            assert drain.keys() == {"at_ns"} and drain["at_ns"] >= activity["dispatch_timing"]["adapter_entered_ns"]
                            assert "provider stream drained" in cli(*watch, raw=True)
                        finally:
                            release_settlement.touch()
                        finished = dispatched.result(timeout=50)
                    timeline = cli("swarm", "timeline", batch, "--member", "2")
                    [attempt] = [entry for entry in timeline["worker_events"]
                                 if entry["kind"] == "attempt.started" and entry["sequence"] == activity["at"]]
                    [route] = attempt["provider_diagnostics"]["routes"]
                    assert route["stream_drain"]["at_ns"] == drain["at_ns"]
                    assert route["stream_drain"]["finish_ns"] - drain["at_ns"] >= 4_000_000_000
                    usage = cli("swarm", "usage", batch, "--member", "2", "--generation", str(live["generation"]))
                    timing = usage["provider_latency"]["stages"]["stream_drain_to_finish"]
                    assert timing["measured"] == 1 and timing["p95_ns"] >= 4_000_000_000
                else:
                    finished = cli(*worker)
            native = journal.events(str(workspace), "swarm-turn", waiter["turn_id"])
            assert sum(row["kind"] == "attempt.owner_retry" for row in native) == 1
        else:
            if source_changed:
                (workspace / "right.txt").write_text("Updated after the timeout")
            finished = cli(*retry, status=1 if source_changed else 0)
        result = finished["steps"]["review"]
        if source_changed:
            assert len(script.requests) == started
            assert result["state"] == "failed" and result["reason"] == WORKFLOW_REVIEW_REVISION_CHANGED
            assert result["service"]["changed_source_members"] == [2]
            assert result["service"]["members"][0]["read_receipts"] == [left_proof]
            assert finished["steps"]["save"]["state"] == "skipped"
            return
        assert script.left_calls == 2 and len(script.requests) == started + 1
        assert result["state"] == "succeeded" and "recovery_pending" not in result and "reason" not in result
        assert [row["read_receipts"] for row in result["service"]["members"]] == [[left_proof], [prepared["id"]]]
        [delivered] = read_receipts(journal, str(workspace), batch, member=2)
        assert delivered["confirmation"]
        assert finished["steps"]["save"]["state"] == "awaiting_approval"
        retries = [row["body"] for row in journal.events(str(workspace), "swarm", batch)
                   if row["kind"] == "batch.resumed" and row["body"].get("retry_unknown")]
        assert len(retries) == 1 and retries[0]["ordinals"] == [2]
        attempts = [row for row in cli("budget", "show", budget, "--attempts")["attempts"] if row["id"] != "hold"]
        assert len(attempts) == started + 1
        assert sum(row["state"] == "unknown" for row in attempts) == 1
        assert sum(row["state"] == "settled" for row in attempts) == started
        assert (workspace / "report.txt").read_text() == "Pending"


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize(("cut", "scheduled", "roles", "routes"), [
    ("in_flight", False, False, False),
    ("saved_reply", False, False, False),
    ("saved_reply", True, False, False),
    ("saved_reply", False, True, False),
    ("saved_reply", False, True, True),
], ids=["member-return", "saved-reply", "scheduled-saved-reply", "pinned-role-saved-reply", "pinned-review-routes"])
def test_workflow_swarm_reuses_native_reviews_and_checks_file_scope(tmp_path, monkeypatch, cut, scheduled, roles, routes):
    pytest.importorskip("openai")
    if cut == "saved_reply" and not scheduled:
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.started = set()
            self.parallel = threading.Event()

        def answer(self, body):
            messages = body["messages"]
            assignment = next(row["content"] for row in messages if row["role"] == "user")
            own, other = ("left", "right") if "left.txt" in assignment else ("right", "left")
            system = next(row["content"] for row in messages if row["role"] == "system")
            if ("RETIRED_ROLE" in system or ("PINNED_ROLE" in system) != (roles and own == "right")
                    or "Use read_file_lines on your assigned file" not in system):
                raise ValueError("The provider received a different system prompt than this reviewer's pinned role")
            if (
                f"{own}.txt" not in assignment
                or not body.get("stream")
                or not body.get("stream_options", {}).get("include_usage")
                or body.get("model") != fixture.MODEL
                or body.get("thinking") != {"type": "disabled"}
                or "reasoning_effort" in body
                or body.get("max_tokens") != 50
                or [tool["function"]["name"] for tool in body.get("tools", [])]
                != ["read_file_lines"]
            ):
                raise ValueError("The reviewer did not use its approved route and reader")
            feedback = {
                row["tool_call_id"]: row["content"] for row in messages if row["role"] == "tool"
            }
            if feedback:
                if (
                    own.upper() + "_SCOPE" not in feedback.get("own", "")
                    or other.upper() + "_SCOPE" in str(feedback)
                    or "only its assigned" not in feedback.get("cross", "")
                ):
                    raise ValueError(f"The native tool feedback crossed its assignment: {feedback}")
                return f"{own.capitalize()} finding. GOAL_COMPLETE"
            self.started.add(own)
            if len(self.started) == 2:
                self.parallel.set()

            def calls():
                if not self.parallel.wait(10):
                    raise ValueError("The other reviewer failed to start concurrently")
                return [
                    ("cross", "read_file_lines", {"path": f"{other}.txt"}),
                    ("own", "read_file_lines", {"path": f"{own}.txt"}),
                ]

            return calls

    root = tmp_path / "workspace"
    root.mkdir()
    left = root / "left.txt"
    left.write_text("LEFT_SCOPE\n")
    (root / "right.txt").write_text("RIGHT_SCOPE\n")
    report = root / "report.txt"
    report.write_text("Pending\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = overlay / "rituals" / "review.ritual.yaml"
    role_id = "team/roles/evidence"
    role_file = overlay / "spells" / "evidence.spell.md"
    if roles:
        role_file.parent.mkdir()
        role_file.write_text(
            f"---\nid: {role_id}\nname: Evidence specialist\nversion: 1.0.0\n"
            "requires_runes: [wairu/plugins/files/read_file_lines]\n"
            "attributes:\n  grimoire_role:\n    schema: grimoire.role.v1\n"
            "    output: wairu.swarm.review.v2\n    effects: [read_fs]\n"
            "---\n\n# SYSTEM\nPINNED_ROLE. Cite the exact line that supports your finding.\n"
        )
        role_text = role_file.read_text()
    definition = (
        RITUAL.replace("      exports: [batch", f"        member_roles: [null, {role_id}]\n      exports: [batch")
        if roles else RITUAL
    )
    alternate = f"deepseek-specialist:{fixture.MODEL}?effort=none"
    inputs = tmp_path / "inputs.json"
    if routes:
        inputs.write_text(json.dumps({"reviewer_route": alternate}))
        definition = definition.replace(
            "      exports: [batch", "        member_routes: [null, {input: reviewer_route}]\n      exports: [batch",
        )
    ritual.write_text(definition)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    trace_dir = tmp_path / "workflow captures"
    trace_dir.mkdir()
    tracing = ("--worker-trace-dir", str(trace_dir), "--trace-http", "--trace-context")
    retain_worker_bodies = scheduled and cut == "saved_reply"
    if retain_worker_bodies:
        tracing += ("--trace-worker-http-bodies", "10")

    script = Script()
    with fixture.serve(script) as endpoint, tempfile.TemporaryDirectory(prefix="wf-review-") as ipc:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        config.write_text(config.read_text().replace('thinking="disabled"', 'thinking="enabled"'))
        with config.open("a") as stream:
            stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
            if routes:
                stream.write(
                    f'\n[providers.deepseek-specialist]\ntype="deepseek"\napi_key="{fixture.KEY}"\n'
                    f'base_url="{endpoint}/specialist/v1"\ndefault_model="{fixture.MODEL}"\nthinking="enabled"\n'
                )
            if scheduled:
                stream.write(
                    f"\n[wairu.daemon]\nsocket_path={json.dumps(str(Path(ipc) / 'wairu.sock'))}\n"
                    f"pid_file={json.dumps(str(Path(ipc) / 'wairu.pid'))}\nworkflow_poll_seconds=1\n"
                )
        enrolled_config = config.read_text()

        def cli(*args, status=0, cut=None, json_lines=False, error=None):
            child = {**env, **({"SWARM_CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, root, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            if error:
                assert error in stderr.decode(errors="replace")
            if json_lines:
                return [json.loads(line) for line in stdout.splitlines()]
            return json.loads(stdout) if stdout and status >= 0 else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        cli("workflow", "plan", "team/review", status=2)
        cli("workflow", "run", "invalid", "--trace-http", status=2)

        def drive(run, *, fault=None, status=0):
            if scheduled:
                command = ("workflow", "schedule", "worker", "--once")
                return cli(*command, *tracing, cut=fault, status=0 if status == 1 else status)
            return cli("workflow", "run", run, *tracing, cut=fault, status=status)

        def offer_review(*, pin_role=False):
            authority = (
                "team/review",
                "--model-route",
                f"deepseek:{fixture.MODEL}?effort=none",
                "--budget",
                budget,
                "--model-tokens",
                "50",
            )
            if routes:
                authority += ("--inputs", str(inputs))
                if pin_role:
                    cli("workflow", "plan", *authority, status=2, error="--review-route")
                    assert not script.requests
                authority += ("--review-route", alternate)
            if pin_role:
                ritual.write_text(definition.replace(f"member_roles: [null, {role_id}]",
                                                      "role: wairu/subagents/roles/worktree-coder"))
                cli("workflow", "plan", *authority, status=2, error="needs a managed worktree")
                assert not script.requests
                ritual.write_text(definition)
            if scheduled:
                cli("workflow", "schedule", "create", *authority, "--at", format_due(int(time.time()) - 1))
                offered = drive(None)
                run = offered["id"]
            else:
                opened = cli("workflow", "open", *authority)
                run = opened["id"]
                if pin_role:
                    # A new definition with the same name must not affect the ongoing workflow.
                    assert opened["plan"]["version"] == (SWARM_ROUTE_PLAN_VERSION if routes else SWARM_ROLE_PLAN_VERSION)
                    role_file.write_text(role_text.replace("PINNED_ROLE", "RETIRED_ROLE"))
                offered = drive(run)
            record = offered["steps"]["review"]
            assert record["state"] == "awaiting_approval"
            assert record["request"]["review"]["route"]["grant"] == f"deepseek/{fixture.MODEL}?effort=none"
            assert [row["path"] for row in record["request"]["review"]["files"]] == [
                str(left),
                str(root / "right.txt"),
            ]
            if pin_role:
                from wairu.tui.workflow_inspector import _approval_body

                archived = record["request"]["review"]["role_manifest"]
                default, specialist = archived["member_roles"]
                assert default is None
                assert "PINNED_ROLE" in archived["role_bindings"][specialist]["system"]
                assert [tool["name"] for tool in archived["reader_catalog"]] == ["read_file_lines"]
                body = _approval_body("review", "swarm.review", record)
                assert "Standard reviewer · 1" in body and "Evidence specialist 1.0.0 · 1" in body
                if routes:
                    pinned = record["request"]["review"]["member_routes"]
                    assert [route["instance"] for route in pinned] == ["deepseek", "deepseek-specialist"]
                    assert pinned[0]["destination_revision"] != pinned[1]["destination_revision"]
                    assert f"deepseek-specialist/{fixture.MODEL}?effort=none · 1" in body
            cli("workflow", "decide", run, record["approval"], "approve")
            return run, record["call_id"]

        run, batch = offer_review(pin_role=roles)
        assert not script.requests and not list(trace_dir.iterdir()) and report.read_text() == "Pending\n"
        if scheduled:
            cli("daemon", "start", "--workflow-schedules", *tracing, cut=cut, status=-signal.SIGKILL)
        else:
            drive(run, fault=cut, status=-signal.SIGKILL)
        first = cli("swarm", "status", batch)
        assert first["workflow"] == {"run": run, "step": "review"}
        assert "steering" not in first
        assert first["generation"] == 1 and [m["state"] for m in first["members"]] == [
            "completed",
            "started",
        ]
        [watch, *activity] = cli("workflow", "watch", run, "--step", "review", "--once", "--recorded-captures",
                                 "--json", json_lines=True)
        [review] = watch["steps"]
        assert not watch["coordinator_active"] and review["state"] == "running"
        assert review["child"]["id"] == batch and review["child"]["kind"] == "swarm"
        assert [member["state"] for member in review["child"]["activity"]["members"]] == ["completed", "started"]
        assert {row["member"] for row in activity if row["type"] == "watch.trace"} == {1, 2}
        assert all(row["workflow_step"] == "review" and row["child_id"] == batch for row in activity)
        assert any(row.get("link") == "verified" and row.get("step") == 0 for row in activity)
        assert "LEFT_SCOPE" not in json.dumps([watch, *activity])
        if cut == "saved_reply" and not scheduled and hasattr(socket, "SO_PEERCRED"):
            from tests.integration.test_shared_workflow import companion_child

            running, remote = companion_child(root, Path(env["HOME"]), run, "review", batch, sibling="save")
            assert running["state"] == "running"
            assert [member["state"] for member in running["live_roster"]["members"]] == ["completed", "started"]
            assert remote["kind"] == "review"
            assert not remote["report"]["captures"]
            assert remote["report"]["parent"]["run_id"] == run
            assert any(entry["kind"] == "tool.result" for entry in remote["report"]["worker_events"])
        assert len(script.requests) == 4 and not script.failures
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(attempts) == 4 and all(row["state"] == "settled" for row in attempts)
        assert all(row["owner"].startswith(f"swarm/{batch}/generation/1/") for row in attempts)

        originals = sorted(trace_dir.glob(f"swarm-{batch}-*-g1-*.jsonl"))
        assert len(originals) == 2
        assert all(path.stat().st_mode & 0o777 == 0o600 for path in originals)
        drive(run, fault="after_seal", status=-signal.SIGKILL)
        second = cli("swarm", "status", batch)
        assert second["generation"] == 2
        assert [m.get("generation", 1) for m in second["members"]] == [1, 2]
        config.write_text(enrolled_config.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
        paths = sorted(trace_dir.glob(f"swarm-{batch}-2-*.jsonl"))
        assert len(paths) == (2 if cut == "saved_reply" else 1)
        recovered = drive(run)
        assert sorted(trace_dir.glob(f"swarm-{batch}-2-*.jsonl")) == paths
        result = recovered["steps"]["review"]
        assert result["state"] == "succeeded" and result["recovery"] == "sealed_swarm"
        assert result["outputs"]["batch"] == batch and result["outputs"]["count"] == 2
        members = json.loads(result["outputs"]["text"])
        assert [row["item"] for row in members] == ["left.txt", "right.txt"]
        assert [row["summary"] for row in members] == ["Left finding.", "Right finding."]
        assert all(len(row["read_receipts"]) == 1 and row["ok"] for row in members)
        if roles:
            assert "role" not in members[0]
            assert members[1]["role"]["id"] == role_id
            assert members[1]["role"]["version"] == "1.0.0"
            assert len(members[1]["role"]["sha256"]) == 64
            assert "PINNED_ROLE" not in result["outputs"]["text"]
        if routes:
            assert [row["route"]["instance"] for row in members] == ["deepseek", "deepseek-specialist"]
            for entry in script.requests:
                assignment = next(row["content"] for row in entry["body"]["messages"] if row["role"] == "user")
                assert entry["path"].startswith("/specialist/") == ("right.txt" in assignment)
        assert len(script.requests) == 4 and not script.failures
        assert cli("budget", "show", budget, "--attempts")["attempts"] == attempts
        flags = [arg for path in paths for arg in ("--capture", str(path))]
        joined = cli("swarm", "timeline", batch, "--member", "2", *flags)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        receipts = {row["kind"]: row["seq"] for row in journal.replay(str(root), "workflow", run)
                    if row["body"].get("step") == "review"}
        assert joined["parent"] == {"kind": "workflow", "run_id": run, "step": "review",
                                    "approval_sequence": receipts["step.decided"],
                                    "start_sequence": receipts["step.started"]}
        owned = cli("workflow", "timeline", run, "review")
        assert owned["kind"] == "review" and owned["report"]["parent"] == joined["parent"]
        assert {Path(source["path"]) for source in owned["report"]["captures"]} == set(originals) | set(paths)
        assert all(not source["unavailable_links"] for source in owned["report"]["captures"])
        assert not any(source["unavailable_links"] or source["unlinked_routes"] for source in joined["captures"])
        from wairu.sessions.trace_explain import explain_trace_call

        scope = {"journal": journal, "workspace": str(root)}
        indexed_calls = [(capture, item) for capture in paths
                         for item in explain_trace_call(capture, **scope)["calls"] if item["tool"] == "read_file_lines"]
        assert indexed_calls
        outcomes = []
        for capture, item in indexed_calls:
            explained = explain_trace_call(capture, str(item["call"]), **scope)
            assert explained["journal"]["state"] == "verified"
            outcomes.append(explained["journal"]["disposition"])
        assert "succeeded" in outcomes and set(outcomes) <= {"succeeded", "failed", "skipped"}
        if cut == "in_flight":
            assert "failed" in outcomes
        assert all(("http_bodies" in read_trace_report(path)) == retain_worker_bodies for path in paths)
        if retain_worker_bodies:
            assert all(source["http_bodies"]["version"] == 1 for source in joined["captures"])
            body_path = tmp_path / "workflow-worker-request.json"
            body = cli("trace", "body", str(paths[0]), "1", "1", "--direction", "request", "--output", str(body_path))
            assert body["state"] == "complete"
            assert json.loads(body_path.read_bytes()) in [entry["body"] for entry in script.requests]
        requests = [entry for entry in joined["worker_events"] if entry["kind"] == "attempt.started"]
        assert len(requests) == 2 and all(entry["generation"] == 1 for entry in requests)
        from llmcore.routing.context_manifest import AttemptContextPolicy

        for entry in requests:
            [observation] = entry["observed_in"]
            [route] = observation["routes"]
            assert observation["capture"] == 1
            assert [exchange["status_code"] for exchange in route["http"]["exchanges"]] == [200]
            assert observation["input_basis"]["system_source"] == (
                "archived_grimoire_role" if roles else "approved_workflow_review"
            )
            prepared = route["prepared_inputs"]
            assert prepared["system"] == {"status": "matched", "position": 1}
            if entry["step"] == 0:
                assert prepared["query"] == {"status": "matched", "position": 2}
                assert prepared["feedback"] == []
            else:
                assert prepared["query"] == {"status": "matched", "position": 6}
                feedback = prepared["feedback"]
                if "feedback_probes" in inspect.signature(AttemptContextPolicy).parameters:
                    assert [row["status"] for row in feedback] == ["matched", "matched"]
                    assert [row["position"] for row in feedback] == [4, 5]
                    assert [row["request_position"] for row in feedback] == [3, 3]
                    assert [row["result_sequence"] for row in feedback] == [
                        event["sequence"] for event in joined["worker_events"] if event["kind"] == "tool.result"
                    ]
                else:
                    assert feedback is None
        if cut == "saved_reply":
            assert [capture["closed"] for capture in joined["captures"]] == [False, True]
            [adopted] = [entry for entry in joined["worker_events"] if entry["kind"] == "attempt.reconciled"]
            assert adopted["original_attempt_sequence"] == requests[-1]["sequence"]
            assert adopted["observed_in"][0]["capture"] == 2
            assert "routes" not in adopted["observed_in"][0]

        config.write_text(enrolled_config)
        patch = recovered["steps"]["save"]
        assert patch["state"] == "awaiting_approval" and report.read_text() == "Pending\n"
        if cut == "saved_reply" and importlib.util.find_spec("avui") is not None:
            from tests.unit.test_avui_app import run_terminal_case

            actions = [(b"Awaiting approval", b"l"), ((b"Workflow step review", b"F4 Trace"), b"\x1bOS")]
            if retain_worker_bodies:
                actions.extend([
                    ((b"Saved trace", b"F9 request text"), b"\x1b[20~"),
                    (b"Private request text", b"\x1b"),
                    (b"request text", b"\x1b"),
                ])
            else:
                actions.append((b"Saved trace", b"\x1b"))
            actions.extend([(b"Workflow step review", b"\x1b"),
                            (b"Awaiting approval", b"\x11")])
            run_terminal_case(
                [str(harness), "--config", str(config), "workflow", "attach", run],
                {**env, "TERM": "xterm-256color"}, actions,
                cwd=root, dimensions=(28, 80), line_input=False,
            )
            assert cli("workflow", "show", run)["steps"]["save"] == patch
        cli("workflow", "decide", run, patch["approval"], "approve")
        assert drive(run)["state"] == "completed"
        assert json.loads(report.read_text()) == members

        if cut == "in_flight":
            with journal.transaction(write=True) as db:
                db.execute("UPDATE events SET body=json_set(body,'$.approval',?) WHERE stream=? AND seq=?",
                           ("0" * 64, run, receipts["step.decided"]))
            cli("swarm", "timeline", batch, "--member", "2", *flags, status=2)

        if routes:
            drifted, batch = offer_review()
            config.write_text(enrolled_config.replace("/specialist/v1", "/changed/v1"))
            refused = drive(drifted, status=1)
            assert refused["steps"]["review"]["reason"] == "swarm_destination_changed"
            cli("swarm", "status", batch, status=2)
            assert len(script.requests) == 4
            config.write_text(enrolled_config)
        stale, batch = offer_review()
        left.write_text("Changed after approval.\n")
        refused = drive(stale, status=1)
        assert refused["steps"]["review"]["reason"] == "approved_request_changed"
        assert refused["steps"]["save"]["reason"] == "dependency_unsatisfied"
        cli("swarm", "status", batch, status=2)
        assert not list(trace_dir.glob(f"swarm-{batch}-*.jsonl"))
        assert len(script.requests) == 4


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize("cut", [
    "review_before_workers", "review_after_members", "review_retained_all", "review_retained_first",
], ids=["subset", "offline-seal", "retained-offline", "retained-selective"])
def test_workflow_swarm_recovers_with_reviewers_offline(tmp_path, cut):
    from llmcore.api import LLMCore

    from benchmarks import replacement as fixture
    from wairu.sessions.swarm_recovery_view import format_swarm_recovery

    root = tmp_path / "workspace"
    root.mkdir()
    items = ("left.txt", "right.txt", "third.txt")
    for item in items:
        (root / item).write_text(f"Evidence in {item}\n")
    (root / "report.txt").write_text("Pending\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    route_names = ("deepseek", "review-right", "review-third")
    routes = [f"{name}:{fixture.MODEL}" for name in route_names]
    ritual = RITUAL.replace(
        "        items: [left.txt, right.txt]\n",
        f"        items: {json.dumps(items)}\n        member_routes: {json.dumps([None, *routes[1:]])}\n",
    )
    (overlay / "rituals" / "review.ritual.yaml").write_text(ritual)

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            assignment = next(row["content"] for row in messages if row["role"] == "user")
            item, = [item for item in items if item in assignment]
            feedback = fixture.native_feedback(messages, "read")
            if not feedback:
                return ("read", "read_file_lines", {"path": item})
            assert f"Evidence in {item}" in feedback[-1][1]
            return f"Reviewed {item}. GOAL_COMPLETE"

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = Path(flags[1])
        profile = config.read_text().replace(f'api_key="{fixture.KEY}"\n', "", 1)
        profile += f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n"
        if cut.startswith("review_retained_"):
            profile += "\n[wairu.subagents]\nmax_parallel=1\n"
        for name in (*route_names[1:], "unrelated"):
            profile += (
                f'\n[providers.{name}]\ntype="deepseek"\nbase_url="{endpoint}/{name}/v1"\n'
                f'default_model="{fixture.MODEL}"\nthinking="disabled"\n'
            )

        def credentials(*enabled):
            text = profile
            for name in (*enabled, "unrelated"):
                header = f"[providers.{name}]\n"
                assert header in text
                text = text.replace(header, f'{header}api_key="{fixture.KEY}"\n', 1)
            config.write_text(text)

        startup_log = tmp_path / "review-startup.out"

        def cli(*args, expected=0, interrupt=False, startup=None):
            child = {**env, **({"SWARM_CUT": cut} if interrupt else {})}
            if startup is not None:
                startup_log.unlink(missing_ok=True)
                child["WORKFLOW_REVIEW_STARTUP_LOG"] = str(startup_log)
            command = ["-B", "-c", CLI] if interrupt or startup is not None else ["-B", "-m", "wairu.cli.main"]
            code, expired, output, error = fixture.invoke(
                Path(sys.executable), [*command, *flags[:2], *args], child, root, 75,
            )
            assert not expired and code == (-signal.SIGKILL if interrupt else expected), (output[-3000:], error)
            assert not script.failures, script.failures
            if startup is not None:
                initialized = set(startup_log.read_text(encoding="utf-8").splitlines()) if startup_log.exists() else set()
                if not startup or getattr(LLMCore, "supports_scoped_provider_startup", False):
                    assert initialized == set(startup)
                else:
                    assert set(startup) <= initialized
            return json.loads(output) if output and not interrupt else None

        credentials(*route_names)
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        run = cli("workflow", "open", "team/review", "--model-route", routes[0], "--model-tokens", "100",
                  "--budget", budget, "--review-route", routes[1], "--review-route", routes[2], startup=route_names)["id"]
        offer = cli("workflow", "run", run)["steps"]["review"]
        batch = offer["call_id"]
        cli("workflow", "decide", run, offer["approval"], "approve")
        cli("workflow", "run", run, interrupt=True, startup=route_names)
        before = cli("swarm", "status", batch)
        assert before["generation"] == 1
        if cut.startswith("review_retained_"):
            recovery = cli("swarm", "recovery", batch)
            assert not recovery["choices"] and recovery["workflow"] == {"run": run, "step": "review"}
            assert f"wairu workflow run {run}" in format_swarm_recovery(recovery)
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            with journal.transaction() as db:
                [row] = db.execute("SELECT ordinal, payload FROM swarm_completed_members WHERE batch=?", (batch,))
                saved_ordinal, saved_result = row["ordinal"], json.loads(row["payload"])["result"]
        if cut == "review_before_workers":
            assert [member["state"] for member in before["members"]] == ["queued"] * 3
            assert not script.requests
            credentials("review-right")
            partial = cli("workflow", "run", run, expected=1, startup=route_names)["steps"]["review"]
            assert partial["recovery_pending"] and partial["reason"] == "swarm_client_unavailable"
            assert partial["approval"] == offer["approval"]
            assert [member["ordinal"] for member in partial["service"]["pending_reviewers"]] == [1, 3]
            middle = cli("swarm", "status", batch)
            assert [member["state"] for member in middle["members"]] == ["queued", "completed", "queued"]
            assert len(script.requests) == 2 and all(row["path"].startswith("/review-right/") for row in script.requests)
            credentials("deepseek", "review-third")
            recovered = cli("workflow", "run", run, startup=("deepseek", "review-third"))
            finished = cli("swarm", "status", batch)
            assert finished["generation"] == 3
            assert finished["members"][1] == middle["members"][1]
        elif cut == "review_retained_first":
            assert [member["state"] for member in before["members"]] == ["started", "queued", "queued"]
            assert before["members"][0]["retained_completion"] and len(script.requests) == 2
            cli("swarm", "resume", batch, "--generation", "1", "--settle", "--at", str(before["through_seq"]), expected=2)
            assert cli("swarm", "status", batch) == before
            credentials()
            cli("swarm", "pause", batch, "--generation", "1")
            held = cli("workflow", "run", run, expected=1, startup=())["steps"]["review"]
            assert held["recovery_pending"] and held["reason"] == "swarm_dispatch_paused"
            assert held["service"]["pending_reviewers"][0] == {"ordinal": 1, "state": "result_settlement_pending"}
            paused_batch = cli("swarm", "status", batch)
            assert paused_batch["through_seq"] == before["through_seq"] and paused_batch["members"][0]["retained_completion"]
            cli("swarm", "continue", batch, "--generation", "1")
            pending = cli("workflow", "run", run, expected=1, startup=route_names[1:])["steps"]["review"]
            assert pending["approval"] == offer["approval"] and pending["recovery_pending"]
            assert [member["ordinal"] for member in pending["service"]["pending_reviewers"]] == [2, 3]
            local = cli("swarm", "status", batch)
            assert local["state"] == "open" and local["generation"] == 1
            assert [member["state"] for member in local["members"]] == ["completed", "queued", "queued"]
            assert len(script.requests) == 2
            credentials(*route_names[1:])
            recovered = cli("workflow", "run", run, startup=route_names[1:])
            finished = cli("swarm", "status", batch)
            assert finished["generation"] == 2 and finished["members"][0] == local["members"][0]
        else:
            staged = cut == "review_retained_all"
            assert [member["state"] for member in before["members"]] == [
                "completed", "completed", "started" if staged else "completed",
            ]
            if staged:
                assert before["members"][2]["retained_completion"]
            assert len(script.requests) == 6
            old_attempts = cli("budget", "show", budget, "--attempts")["attempts"]
            credentials()
            recovered = cli("workflow", "run", run, startup=())
            finished = cli("swarm", "status", batch)
            assert finished["generation"] == 1 and finished["members"][:2] == before["members"][:2]
            assert [member["state"] for member in finished["members"]] == ["completed"] * 3
            if not staged:
                assert finished["members"][2] == before["members"][2]
            assert cli("budget", "show", budget, "--attempts")["attempts"] == old_attempts
        if cut.startswith("review_retained_"):
            assert finished["members"][saved_ordinal - 1]["result"] == saved_result
            timeline = cli("swarm", "timeline", batch)
            [publication] = [event for event in timeline["batch_events"] if "retained_completion" in event]
            assert publication["member"] == saved_ordinal and publication["generation"] == 1
            assert publication["retained_completion"]["settled_from"] == before["through_seq"]
        review = recovered["steps"]["review"]
        assert review["state"] == "succeeded" and review["approval"] == offer["approval"]
        assert review["outputs"]["batch"] == batch and review["outputs"]["count"] == 3
        assert [row["item"] for row in json.loads(review["outputs"]["text"])] == list(items)
        assert len(script.requests) == 6 and len(cli("budget", "show", budget, "--attempts")["attempts"]) == 6
        assert recovered["steps"]["save"]["state"] == "awaiting_approval"
        assert (root / "report.txt").read_text() == "Pending\n"


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize("key_loss", [False, True], ids=["available", "missing-at-opening"])
def test_workflow_swarm_recovers_an_unsent_budget_waiter(tmp_path, key_loss):
    from benchmarks import replacement as fixture

    root, overlay = tmp_path / "workspace", tmp_path / "grimoire"
    root.mkdir()
    (root / "left.txt").write_text("LEFT_VALUE\n")
    (root / "right.txt").write_text("RIGHT_VALUE\n")
    (root / "report.txt").write_text("Pending\n")
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "review.ritual.yaml").write_text(RITUAL)
    waiting = tmp_path / "budget-waiter"

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            messages = body["messages"]
            assignment = next(row["content"] for row in messages if row["role"] == "user")
            name = "left" if "left.txt" in assignment else "right"
            if feedback := fixture.native_feedback(messages, "read"):
                assert name.upper() + "_VALUE" in feedback[-1][1]
                return f"Reviewed {name}. GOAL_COMPLETE"
            call = ("read", "read_file_lines", {"path": f"{name}.txt"})
            if len(self.requests) != 1:
                return call

            def read_when_peer_waits():
                deadline = time.monotonic() + 45
                while not waiting.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert waiting.exists(), "The peer did not reach its shared-budget wait"
                return call

            return read_when_peer_waits

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]), BUDGET_WAITER=str(waiting))
        config = Path(flags[1])
        working_profile = config.read_text() + f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n"
        config.write_text(working_profile)

        def cli(*args, interrupt=False, expected=0):
            prefix = ["-B", "-c", CLI] if interrupt else ["-B", "-m", "wairu.cli.main"]
            code, expired, output, error = fixture.invoke(
                Path(sys.executable), [*prefix, *flags[:2], *args],
                {**env, **({"SWARM_CUT": "budget_waiter"} if interrupt else {})}, root, 120,
            )
            assert not expired and code == (-signal.SIGKILL if interrupt else expected), (output[-3000:], error)
            assert not script.failures, script.failures
            return json.loads(output) if output and not interrupt else None

        budget = cli("budget", "create", "--usd", "0.45", "--max-output-tokens", "100")["budget_id"]
        run = cli("workflow", "open", "team/review", "--model-route", f"deepseek:{fixture.MODEL}",
                  "--model-tokens", "100", "--budget", budget)["id"]
        offer = cli("workflow", "run", run)["steps"]["review"]
        assert offer["request"]["review"]["wait_for_peer_reservations"] is True
        cli("workflow", "decide", run, offer["approval"], "approve")
        batch = offer["call_id"]
        if key_loss:
            config.write_text(working_profile.replace(f'api_key="{fixture.KEY}"\n', ""))
            blocked = cli("workflow", "run", run, expected=1)
            pending = blocked["steps"]["review"]
            assert blocked["state"] == "recovery_pending" and pending["reason"] == "swarm_client_unavailable"
            assert pending["approval"] == offer["approval"]
            assert pending["service"] == {"batch": batch, "generation": 0, "pending_reviewers": []}
            assert blocked["steps"]["save"]["state"] == "pending" and not script.requests
            assert cli("budget", "show", budget, "--attempts")["attempts"] == []
            watch = cli("workflow", "watch", run, "--step", "review", "--once", "--json")["steps"][0]
            assert watch["recovery_pending"] and watch["reason"] == pending["reason"] and "child" not in watch
            config.write_text(working_profile)
        cli("workflow", "run", run, interrupt=True)
        before = cli("swarm", "status", batch)
        assert before["wait_for_peer_reservations"] and len(script.requests) == 2
        [winner] = [row for row in before["members"] if row["state"] == "completed"]
        [waiter] = [row for row in before["members"] if row["state"] == "started"]
        charges = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(charges) == 2 and all(row["state"] == "settled" for row in charges)
        assert all(row["owner"].endswith(f"/generation/1/member/{winner['ordinal']}") for row in charges)
        result = cli("workflow", "run", run)["steps"]
        assert result["review"]["state"] == "succeeded" and result["save"]["state"] == "awaiting_approval"
        assert len(script.requests) == 4 and result["review"]["outputs"]["count"] == 2
        again = cli("swarm", "status", batch)
        assert again["generation"] == 2
        assert again["members"][winner["ordinal"] - 1]["result"] == winner["result"]
        assert again["members"][waiter["ordinal"] - 1]["generation"] == 2
        assert len(cli("budget", "show", budget, "--attempts")["attempts"]) == 4


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
def test_workflow_swarm_pins_a_sixty_file_git_roster_and_report(tmp_path):
    from benchmarks import replacement as fixture

    waiting = tmp_path / "budget-waiter"

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.active = self.peak = 0
            self.full = threading.Event()

        def answer(self, body):
            messages = body["messages"]
            assignment = next(row["content"] for row in messages if row["role"] == "user")
            assigned_paths = [path for path in paths if path in assignment]
            assert len(assigned_paths) == 1 and body["model"] == fixture.MODEL and body["max_tokens"] == 450
            [path] = assigned_paths
            assert [item["function"]["name"] for item in body["tools"]] == ["read_file_lines"]
            if feedback := fixture.native_feedback(messages, "read"):
                assert f"Evidence for {path}" in feedback[-1][1]
                return f"Finding for {path}. " + 'Résumé with "quoted" evidence. ' * 50 + "GOAL_COMPLETE"
            self.active += 1
            self.peak = max(self.peak, self.active)
            if self.active == 3:
                self.full.set()

            def read():
                assert self.full.wait(45), "Three budgeted workers did not reach the provider concurrently"
                deadline = time.monotonic() + 45
                while not waiting.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert waiting.exists(), "No reviewer waited on the first three requests' reservations"
                with self.lock:
                    self.active -= 1
                return "read", "read_file_lines", {"path": path}

            return read

    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    fixture.git(root, "init", "-q", "-b", "main")
    identity = ("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid")
    fixture.git(root, *identity, "commit", "--allow-empty", "-qm", "base")
    base = fixture.git(root, "rev-parse", "HEAD").strip()
    paths = [f"src/review-{i:02d}.txt" for i in range(60)]
    for path in paths:
        (root / path).write_text(f"Evidence for {path}\n")
    (root / "report.txt").write_text("Pending\n")
    fixture.git(root, "add", ".")
    fixture.git(root, *identity, "commit", "-qm", "review sources")
    head = fixture.git(root, "rev-parse", "HEAD").strip()
    inputs = tmp_path / "revisions.json"
    inputs.write_text(json.dumps({"base": base, "head": head}))
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = RITUAL.replace(
        "steps:\n", "steps:\n  - id: roster\n    wairu:\n      tool: git.changed_files\n"
        "      arguments: {path: src, base: {input: base}, head: {input: head}}\n      exports: [files, count]\n",
    ).replace("items: [left.txt, right.txt]", "items: {step: roster, output: files}")
    (overlay / "rituals" / "review.ritual.yaml").write_text(ritual)

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        env["BUDGET_WAITER"] = str(waiting)
        config = Path(flags[1])
        common = config.read_text() + f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n"
        config.write_text(common + "\n[wairu.subagents]\nmax_parallel=8\nworkflow_max_members=60\n"
                          "workflow_max_iterations_per_child=4\nworkflow_timeout_seconds=260\n"
                          "workflow_report_bytes=24000\n")

        def cli(*args, cut=False, status=0):
            prefix = ["-B", "-c", CLI] if cut else ["-B", "-m", "wairu.cli.main"]
            code, expired, stdout, stderr = fixture.invoke(
                Path(sys.executable), [*prefix, *flags[:2], *args],
                {**env, **({"SWARM_CUT": "after_seal"} if cut else {})}, root, 300,
            )
            assert not expired and code == status and not script.failures, (stdout[-4096:], stderr, script.failures)
            return json.loads(stdout) if stdout and not cut else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "450")["budget_id"]
        capacity = cli("swarm", "capacity", "set-route", f"deepseek:{fixture.MODEL}", "--limit", "8")
        assert capacity["limit"] == 8
        run = cli("workflow", "open", "team/review", "--inputs", str(inputs), "--model-route", f"deepseek:{fixture.MODEL}",
                  "--model-tokens", "450", "--budget", budget)["id"]
        pending = cli("workflow", "run", run)
        assert pending["plan"]["version"] == SWARM_BUDGET_WAIT_PLAN_VERSION
        profile = pending["plan"]["swarm_review"]
        assert profile == {"max_members": 60, "max_parallel": 8, "max_iterations_per_child": 4,
                           "timeout_seconds": 260, "report_bytes": 24000, "max_cost_per_child": 0.0,
                           "wait_for_peer_reservations": True}
        offer = pending["steps"]["review"]
        assert offer["request"]["arguments"]["items"] == paths
        assert [item["path"] for item in pending["steps"]["roster"]["collection"]["items"]] == paths
        assert offer["request"]["review"]["policy"]["max_parallel"] == 8 and not script.requests
        cli("workflow", "decide", run, offer["approval"], "approve")
        smaller = common + ("\n[wairu.subagents]\nmax_parallel=1\nworkflow_max_members=16\nworkflow_timeout_seconds=1\n"
                            "workflow_wait_for_peer_reservations=false\n")
        config.write_text(smaller)
        cli("workflow", "run", run, cut=True, status=-signal.SIGKILL)
        assert script.peak == 3 and len(script.requests) == 120

    config.write_text(smaller.replace(f"{endpoint}/v1", "http://127.0.0.1:1/v1"))
    outcome = cli("workflow", "run", run)["steps"]
    review = outcome["review"]
    assert review["state"] == "succeeded" and review["recovery"] == "sealed_swarm"
    assert review["service"]["budget_waits"] > 0 and review["service"]["budget_wait_ms"] > 0
    text = review["outputs"]["text"]
    members = json.loads(text)
    assert len(text.encode()) <= 24000 and review["outputs"]["count"] == len(members) == 60
    assert [row["item"] for row in members] == paths
    assert all(row["ok"] and row["summary_truncated"] and len(row["read_receipts"]) == 1 for row in members)
    assert all(row["summary"].startswith(f"Finding for {row['item']}.") for row in members)
    assert outcome["save"]["state"] == "awaiting_approval" and (root / "report.txt").read_text() == "Pending\n"
    attempts = cli("budget", "show", budget, "--attempts")["attempts"]
    assert len(attempts) == 120 and all(row["state"] == "settled" for row in attempts)


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
def test_workflow_discovery_freezes_roster_before_approval(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            assignment = next(row["content"] for row in messages if row["role"] == "user")
            assert "src/first.txt" in assignment and "late.txt" not in assignment
            assert [tool["function"]["name"] for tool in body["tools"]] == ["read_file_lines"]
            feedback = [row["content"] for row in messages if row["role"] == "tool"]
            if feedback:
                assert "FIRST_FILE" in feedback[0]
                return "First finding. GOAL_COMPLETE"
            return [("read", "read_file_lines", {"path": "src/first.txt"})]

    root = tmp_path / "workspace"
    source = root / "src"
    source.mkdir(parents=True)
    first = source / "first.txt"
    first.write_text("FIRST_FILE\n")
    (root / "report.txt").write_text("Pending\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = RITUAL.replace(
        "steps:\n",
        "steps:\n  - id: roster\n    wairu:\n      tool: files.glob\n"
        "      arguments: {path: src, pattern: '**/*.txt'}\n      exports: [files, count]\n",
    ).replace("items: [left.txt, right.txt]", "items: {step: roster, output: files}")
    (overlay / "rituals" / "review.ritual.yaml").write_text(ritual)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")

        def cli(*args, status=0, cut=None):
            child = {**env, **({"SWARM_CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, root, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        authority = (
            "--model-route",
            f"deepseek/{fixture.MODEL}",
            "--budget",
            budget,
            "--jobs",
            "2",
        )
        plan = cli("workflow", "plan", "team/review", *authority)
        assert plan["version"] == SWARM_BUDGET_WAIT_PLAN_VERSION and plan["steps"][1]["needs"] == ["roster"]
        run = cli("workflow", "open", "team/review", *authority, "--expect", plan["sha256"])["id"]
        cli("workflow", "run", run, cut="after_discovery", status=-signal.SIGKILL)
        roster = cli("workflow", "show", run)["steps"]["roster"]
        assert roster["outputs"] == {"files": ["src/first.txt"], "count": 1}

        late = source / "late.txt"
        late.write_text("LATE_FILE\n")
        offer = cli("workflow", "run", run)["steps"]["review"]
        assert offer["state"] == "awaiting_approval"
        assert offer["request"]["review"]["discovery"] == {
            "step": "roster",
            "call_id": roster["call_id"],
            "roster_sha256": contract_digest(["src/first.txt"]),
        }
        assert [row["path"] for row in offer["request"]["review"]["files"]] == [str(first)]
        assert script.requests == []
        cli("workflow", "decide", run, offer["approval"], "approve")
        cli("workflow", "run", run, cut="after_seal", status=-signal.SIGKILL)
        recovered = cli("workflow", "run", run)["steps"]
        review = recovered["review"]
        assert review["state"] == "succeeded" and review["recovery"] == "sealed_swarm"
        assert review["outputs"]["count"] == 1 and recovered["roster"] == roster
        (member,) = json.loads(review["outputs"]["text"])
        assert member["summary"] == "First finding." and len(member["read_receipts"]) == 1
        assert len(script.requests) == 2 and not script.failures
        assert recovered["save"]["state"] == "awaiting_approval"

        stale = cli("workflow", "open", "team/review", *authority)["id"]
        stale_offer = cli("workflow", "run", stale)["steps"]["review"]
        assert stale_offer["request"]["arguments"]["items"] == ["src/first.txt", "src/late.txt"]
        cli("workflow", "decide", stale, stale_offer["approval"], "approve")
        first.write_text("CHANGED\n")
        refused = cli("workflow", "run", stale, status=1)["steps"]["review"]
        assert refused["state"] == "failed" and refused["reason"] == "approved_request_changed"
        assert len(script.requests) == 2 and not script.failures
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(attempts) == 2 and all(row["state"] == "settled" for row in attempts)
