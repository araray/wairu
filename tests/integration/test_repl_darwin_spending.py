"""Drive guarded Darwin through a real terminal and its original SQLite receipts."""

import asyncio
import json
import os
import select
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.turn_steering import steering_receipts


def wait_for(peer, ready):
    while not ready() and peer.process.poll() is None and time.monotonic() < peer.deadline:
        if select.select([peer.output], [], [], 0.05)[0]:
            peer.read("a native Darwin boundary")
    assert ready(), peer.log


@pytest.mark.parametrize("kind", ["direct", "pool", "pool-picker", "ambiguous"])
def test_terminal_darwin_recovers_guarded_phases(tmp_path, monkeypatch, kind):
    pytest.importorskip("avui")
    from llmcore.context.native_input import measure_native_input

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "artifact.txt"
    barrier = tmp_path / "reply-retained"
    primary, fallback = Script(), Script()
    calls = []

    def respond(body, source):
        rendered = json.dumps(body["messages"])
        assert body.get("max_tokens", body.get("max_completion_tokens")) == 256
        if "strategic planning agent" in rendered:
            calls.append((source, "plan"))
            return "1. Write the artifact.\n2. Report the result."
        if not target.exists():
            calls.append((source, "write"))
            assert body["stream"] is True
            if source == "primary" and kind != "direct":
                return replacement.HttpFailure(503 if kind == "ambiguous" else 429, {"message": "test response"})
            return "terminal-write", "write_file", {"path": target.name, "content": "Approved bytes\n"}
        if "You are a reflective AI agent" in rendered:
            calls.append((source, "reflect"))
            return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
        calls.append((source, "answer"))
        return "Final Answer: The guarded terminal finished."

    primary.answer = lambda body: respond(body, "primary")
    fallback.answer = lambda body: respond(body, "fallback")
    launcher = [sys.executable, "-c", f"""
import asyncio
import threading
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_attempts import FlyDarwinAttempts
from wairu.sessions.darwin_parent_spending import DarwinParentSpending

finish = FlyDarwinAttempts.finish
save = DarwinParentSpending._save

async def hold(self, number, record, **kwargs):
    if record["phase"] == "think" and record["outcome"] == "completed":
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return await finish(self, number, record, **kwargs)

def retain(self, binding, key, proof):
    save(self, binding, key, proof)
    if binding['phase'] == 'think':
        Path({str(barrier)!r}).touch()
        threading.Event().wait()

if {kind!r} == 'direct':
    DarwinParentSpending._save = retain
else:
    FlyDarwinAttempts.finish = hold
main()
"""]
    with replacement.serve(primary) as first, replacement.serve(fallback) as second:
        env, profile = profile_for(tmp_path, first)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        with profile.open("a") as config:
            config.write(f"""
repl_stream_native_decisions = true
repl_stream_decision_bytes = 4096
repl_owner_steering = false
[providers.standby]
type = "kimi"
base_url = "{second}/v1"
default_model = "moonshot-v1-8k"
responses_api = "never"
api_key = "{replacement.KEY}"
[routing.pools.parent]
strategy = "priority"
affinity = "session"
max_attempts = 2
targets = ["deepseek:{replacement.MODEL}", "standby:moonshot-v1-8k"]
[wairu.personas.receipt-writer]
system_prompt = "Work only on the required artifact."
tool_allow = ["write_file"]
""")
        key_variable = "WAIRU_DARWIN_TERMINAL_RETAINED_TEST_KEY"
        if kind == "direct":
            profile.write_text(profile.read_text().replace(
                f'api_key="{replacement.KEY}"', f'api_key_env_var="{key_variable}"',
            ))
            env[key_variable] = replacement.KEY
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(1_000_000_000, 256)
        direct = ["--model", f"deepseek:{replacement.MODEL}"]
        choice = direct if kind == "direct" else ["--pool", "parent"]
        entry = [str(Path(sys.executable).with_name("wairu-next" if kind != "ambiguous" else "wairu"))]
        options = ["--config", str(profile), "run", "--tui-backend", "avui", "--session", "guard-test"]
        persona = ["--persona", "receipt-writer"] if kind == "direct" else []
        with Peer([*launcher, *options, "--engine", "darwin", "--budget", budget, *choice, *persona],
                  env, workspace, 85, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Write the artifact once.\r")
            if kind == "ambiguous":
                peer.terminal(b"no confirmed reply")
            else:
                wait_for(peer, barrier.exists)
            assert not target.exists()
            peer.kill()
        before = ledger.status(budget, attempts=True)["attempts"]
        assert len(before) == (3 if kind.startswith("pool") else 2)
        turns = invoke(workspace, env, profile, "turn", "list", timeout=35)
        [turn] = [row["id"] for row in json.loads(turns.stdout) if row.get("engine") == "darwin"]
        saved = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
        assert saved["parent_budget_id"] == budget
        context = saved["last_native_input"]
        measured = 1 if kind == "direct" else 2
        assert context["attempt"] == measured and context["configured_instance"] == "deepseek"
        tokens, size = measure_native_input(primary.requests[measured - 1]["body"])
        assert context["estimate"] == {"version": 1, "exchange": 1, "input_tokens": tokens, "input_bytes": size}
        totals = saved["native_input_summary"]
        samples = [measure_native_input(request["body"]) for request in primary.requests[:measured]]
        assert totals["measured_attempts"] == measured
        assert totals["recorded_attempts"] == len(before)
        assert totals["estimated_input_tokens"] == sum(tokens for tokens, _ in samples)
        assert totals["input_bytes"] == sum(size for _, size in samples)
        assert totals["peak"]["attempt"] == 1 + samples.index(max(samples))
        assert totals["peak"]["configured_instance"] == "deepseek"
        if kind != "direct":
            assert saved["parent_pool"] == "parent"
        listing = json.loads(invoke(workspace, env, profile, "session", "list").stdout)
        [conversation] = listing["sessions"]
        assert (conversation["resume_engine"], conversation["resume_turn_id"], conversation["state"]) == (
            "darwin", turn, "pending",
        )
        reopen = {
            "direct": ["--resume-turn", turn],
            "pool": ["--continue"],
            "pool-picker": ["--session", "guard-test"],
            "ambiguous": ["--resume", "guard-test"],
        }[kind]
        if kind == "direct":
            assert before[-1]["state"] == "started"
            key = env.pop(key_variable)
            with Peer([*entry, *options[:-2], *reopen], env, workspace, 85, tmp_path / "offline.log") as peer:
                peer.terminal(b"needs its configured provider to resume")
                assert not target.exists()
                peer.send(b"/recovery\r")
                peer.terminal(b"Its charge is settled.")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            settled = ledger.status(budget, attempts=True)["attempts"]
            assert settled[0] == before[0] and settled[1]["id"] == before[1]["id"] and settled[1]["state"] == "settled"
            assert calls == [("primary", "plan"), ("primary", "write")]
            env[key_variable] = key
        with Peer([*entry, *options[:-2], *reopen], env, workspace, 85, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            if kind == "ambiguous":
                peer.terminal(b"no confirmed reply")
                peer.send(b"/recovery pick\r")
                peer.terminal(b"Darwin turn recovery")
                peer.terminal(b"charge unknown")
                peer.terminal(b"Inspect the existing charge")
                panel = (tmp_path / "resumed.log").read_bytes()
                assert b"Review provider resend" not in panel and b"Resume saved turn" not in panel
                peer.send(b"\r")
                peer.terminal(b"Abandon this turn")
                peer.send(b"\x1b[B\r")
                peer.terminal(b"Its effect and charge receipts remain available")
                peer.send(b"\x1b")
                peer.terminal(b"Enter sends")
                assert not target.exists()
            else:
                if kind == "pool-picker":
                    peer.send(b"/recovery pick\r")
                    peer.terminal(b"Resume saved turn")
                    peer.send(b"\r")
                peer.terminal(b"/allow 1")
                assert not target.exists()
                peer.send(b"/allow 1\r")
                peer.terminal(b"The guarded terminal finished")
                assert target.read_text() == "Approved bytes\n"
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        after = ledger.status(budget, attempts=True)["attempts"]
        assert [row["id"] for row in after[:len(before)]] == [row["id"] for row in before]
        assert len(after) == len(calls)
        assert calls.count(("primary", "plan")) == calls.count(("primary", "write")) == 1
        assert calls.count(("fallback", "write")) == (1 if kind.startswith("pool") else 0)
        assert not (primary.failures or fallback.failures)
        if kind == "ambiguous":
            assert [row["state"] for row in after] == ["settled", "unknown"]
            closed = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
            assert closed["state"] == "abandoned" and closed["native_effects_count"] == 0
        else:
            assert after[-1]["state"] == "settled"
            closed = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
            assert closed["state"] == "completed" and closed["native_effects_count"] == 1
            totals = closed["native_input_summary"]
            samples = [measure_native_input(request["body"]) for request in primary.requests + fallback.requests]
            assert totals["measured_attempts"] == totals["recorded_attempts"] == len(samples) == len(calls)
            assert totals["input_bytes"] == sum(size for _, size in samples)
            assert totals["estimated_input_tokens"] == sum(tokens for tokens, _ in samples)
            tokens, size = max(samples)
            assert totals["peak"]["estimate"]["input_bytes"] == size
            assert totals["peak"]["estimate"]["input_tokens"] == tokens
            matches = json.loads(invoke(workspace, env, profile, "session", "search", "guarded terminal").stdout)
            assert matches["sessions"][0]["match_turn_id"] == turn
            detail = json.loads(invoke(workspace, env, profile, "session", "show", "guard-test").stdout)
            assert detail["turns"][0]["response"] == "The guarded terminal finished."
        if kind == "direct":
            before_replay = len(primary.requests)
            headless = invoke(workspace, env, profile, "--resume-turn", turn)
            assert headless.returncode and "wairu run --resume-turn" in headless.stderr
            override = invoke(workspace, env, profile, "run", "--resume", "guard-test",
                              "--model", f"deepseek:{replacement.MODEL}")
            assert override.returncode and "with its saved engine, persona, budget and route" in override.stdout
            with Peer([*entry, *options[:-2]], env, workspace, 85, tmp_path / "browser.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume\r")
                peer.terminal(b"Workspace sessions")
                peer.terminal(b"guard-test")
                peer.terminal(b"The guarded terminal finished")
                peer.send(b"\r")
                peer.terminal(b"The guarded terminal finished")
                peer.terminal(b"Enter sends")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=20) == 0
            assert len(primary.requests) == before_replay


@pytest.mark.parametrize("boundary", ["direct", "fallback-reply", "pool-rejection"])
def test_guarded_terminal_freezes_steering_at_phase_admission(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from tests.integration.test_companion_socket import local_host, ready_socket

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "result.txt"
    barrier = tmp_path / "cut"
    first = "Include the first exact correction."
    raced = "Include the correction committed before admission."
    later = "Keep the later correction for a fresh phase."
    plan_started, tool_started, release_plan, release_tool = (Event() for _ in range(4))
    primary, standby = Script(), Script()
    requests = []
    shared = boundary == "pool-rejection"

    def respond(body, member):
        messages = json.dumps(body["messages"])
        seen = [marker for marker in (first, raced, later) if marker in messages]
        if "strategic planning agent" in messages:
            requests.append((member, "plan", seen))
            plan_started.set()

            def plan():
                assert release_plan.wait(45)
                return "1. Write the original file.\n2. Report the result."

            return plan
        if not target.exists():
            requests.append((member, "tool", seen))
            assert seen == [first, raced]
            assert messages.index(first) < messages.index(raced)
            if member == "standby":
                return "steered-write", "write_file", {"path": target.name, "content": "Approved once\n"}
            tool_started.set()

            def tool():
                assert release_tool.wait(45)
                if boundary == "direct":
                    return "steered-write", "write_file", {"path": target.name, "content": "Approved once\n"}
                return replacement.HttpFailure(429, {"message": "Fixture rate limit"})

            return tool
        requests.append((member, "answer", seen))
        assert seen == [first, raced, later]
        return "Final Answer: The guarded corrections survived."

    primary.answer = lambda body: respond(body, "primary")
    standby.answer = lambda body: respond(body, "standby")
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_attempts import FlyDarwinAttempts
from wairu.sessions.journal import JournalWriter
from wairu.sessions.turn_steering import queue_steering

begin, finish, record = FlyDarwinAttempts.begin, FlyDarwinAttempts.finish, JournalWriter.record
raced = False

async def race(self, provider, model, **kwargs):
    global raced
    if kwargs["phase"] == "think" and not raced:
        raced = True
        writer = self._manager.writer
        await asyncio.to_thread(queue_steering, writer.journal, writer.workspace, writer.id,
                                {"c" * 32!r}, None, {raced!r})
    return await begin(self, provider, model, **kwargs)

async def cut_reply(self, number, row, **kwargs):
    if {boundary!r} != "pool-rejection" and row["phase"] == "think" and row["outcome"] == "completed":
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return await finish(self, number, row, **kwargs)

async def cut_rejection(self, key, kind, body, **kwargs):
    result = await record(self, key, kind, body, **kwargs)
    if {boundary!r} == "pool-rejection" and body.get("darwin_parent_rejection"):
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return result

FlyDarwinAttempts.begin, FlyDarwinAttempts.finish, JournalWriter.record = race, cut_reply, cut_rejection
main()
"""]
    with ExitStack() as stack:
        first_url = stack.enter_context(replacement.serve(primary))
        second_url = stack.enter_context(replacement.serve(standby))
        stack.callback(release_plan.set)
        stack.callback(release_tool.set)
        env, profile = profile_for(tmp_path, first_url)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        with profile.open("a") as config:
            config.write(f"""
repl_stream_native_decisions = true
repl_stream_decision_bytes = 4096
repl_max_model_attempts = {3 if boundary == "direct" else 4}
repl_shared_steering = {str(shared).lower()}
[providers.standby]
type = "kimi"
base_url = "{second_url}/v1"
default_model = "moonshot-v1-8k"
responses_api = "never"
api_key = "{replacement.KEY}"
[routing.pools.parent]
strategy = "priority"
affinity = "session"
max_attempts = 2
targets = ["deepseek:{replacement.MODEL}", "standby:moonshot-v1-8k"]
""")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(1_000_000_000, 256)
        choice = ["--model", f"deepseek:{replacement.MODEL}"] if boundary == "direct" else ["--pool", "parent"]
        entry = str(Path(sys.executable).with_name("wairu"))
        options = ["--config", str(profile), "run", "--tui-backend", "avui", "--session", "guard-steering"]
        launch = [*launcher, *options, "--engine", "darwin", "--budget", budget, *choice]
        if shared:
            socket = tmp_path / "host.sock"
            host = stack.enter_context(local_host(workspace, env["HOME"], socket, command=(entry, "host"), env=env))

            async def steer_from_companion(turn):
                async with ready_socket(host, socket, workspace) as client:
                    activity = await client.darwin_activity(turn)
                    assert activity["steering_enabled"]
                    at = activity["through_seq"]
                    command = "d" * 32
                    receipt = await client.steer_turn(turn, command, at=at, text=later)
                    assert receipt["state"] == "queued"
                    assert await client.steer_turn(turn, command, at=at, text=later) == receipt

        with Peer(launch, env, workspace, 120, tmp_path / "owner.log") as owner:
            owner.terminal(b"Enter sends")
            owner.send(b"Write the original fixture file and report the result.\r")
            wait_for(owner, plan_started.is_set)
            owner.send(first.encode() + b"\x13\x13")
            owner.terminal(b"Steering queued for the next model step")
            release_plan.set()
            wait_for(owner, tool_started.is_set)
            if shared:
                [running] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
                asyncio.run(steer_from_companion(running["id"]))
            else:
                owner.send(later.encode() + b"\x13\x13")
                owner.terminal(b"Steering queued for the next model step")
            release_tool.set()
            wait_for(owner, barrier.exists)
            assert not target.exists()
            owner.kill()

        before = ledger.status(budget, attempts=True)["attempts"]
        [turn] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
        turn_id = turn["id"]
        original = steering_receipts(journal, str(workspace), turn_id)
        assert [row["state"] for row in original] == ["admitted", "admitted", "queued"]
        assert original[0]["attempt_seq"] == original[1]["attempt_seq"]

        if boundary == "fallback-reply":
            def set_first(text):
                with journal.transaction(write=True) as db:
                    db.execute("UPDATE coding_turn_steering SET text=? WHERE turn_id=? AND command_id=?",
                               (text, turn_id, original[0]["command_id"]))

            set_first("Changed fixture correction.")
            try:
                with Peer([entry, *options], env, workspace, 90, tmp_path / "changed.log") as peer:
                    peer.terminal(b"Enter sends")
                    peer.send(b"/resume-turn\r")
                    peer.terminal(b"changed before retry.")
                    assert len(requests) == 3 and not target.exists()
                    assert ledger.status(budget, attempts=True)["attempts"] == before
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
            finally:
                set_first(first)

        with Peer([entry, *options], env, workspace, 120, tmp_path / "successor.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            peer.terminal(b"saved rejection" if boundary == "pool-rejection" else b"has a saved reply")
            peer.send(b"/resume-turn\r")
            peer.terminal(b"/allow 1")
            assert not target.exists()
            peer.send(b"/allow 1\r")
            peer.terminal(b"The guarded corrections survived")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert target.read_text() == "Approved once\n"
        expected = [("primary", "plan", []), ("primary", "tool", [first, raced])]
        if boundary != "direct":
            expected.append(("standby", "tool", [first, raced]))
        expected.append(("primary" if boundary == "direct" else "standby", "answer", [first, raced, later]))
        assert requests == expected and not (primary.failures or standby.failures)
        after = ledger.status(budget, attempts=True)["attempts"]
        assert [row["id"] for row in after[:len(before)]] == [row["id"] for row in before]
        assert len(after) == len(expected)
        receipts = steering_receipts(journal, str(workspace), turn_id)
        assert [row["state"] for row in receipts] == ["delivered", "delivered", "delivered"]
        assert [row["command_id"] for row in receipts] == [row["command_id"] for row in original]
        assert receipts[2]["attempt_seq"] > receipts[0]["attempt_seq"]
