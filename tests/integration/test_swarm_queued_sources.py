"""Hold the only route slot while an approved worktree observation becomes stale."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import pytest

import wairu
from benchmarks import replacement
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_scheduling import RouteScheduler

_HOLD_AFTER_READ = """
import asyncio
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_scheduling import RouteScheduler
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add
async def hold(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'tool.result' and body['result']['tool_name'] == 'read_file_lines':
        Path('read-settled').touch()
        while not Path('allow-next-request').exists():
            await asyncio.sleep(.025)

RecordedWorkerTurn.add = hold

settle = RouteScheduler.settle
async def cut(self, token, state, *args, **kwargs):
    result = await settle(self, token, state, *args, **kwargs)
    if cut_after_refusal and state == 'source_changed_before_dispatch':
        os._exit(74)
    return result

RouteScheduler.settle = cut
main()
"""


def _inspect_source_stop_in_terminals(cli, args, env, origin, report, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(replacement.__file__).parent))
    from replacement_interactive import Peer

    terminal_env = {**env, "TERM": "xterm-256color", "PROMPT_TOOLKIT_NO_CPR": "1"}
    for launcher in (cli, cli.with_name("wairu-next")):
        next_ui = launcher.name == "wairu-next"
        if next_ui and (find_spec("avui") is None or not launcher.exists()):
            continue
        argv = [str(launcher), *args, "run", "--session", report["session_id"]]
        with Peer(argv, terminal_env, origin, 30, tmp_path / f"{launcher.name}-recovery.log", screen=next_ui,
                  dimensions=(24, 80)) as peer:
            if next_ui:
                peer.visible("Enter sends")
            else:
                peer.terminal(b"wairu [")
            peer.send(f'/swarm recovery {report["batch_id"]}\r'.encode())
            if next_ui:
                peer.visible("Swarm recovery", "limits.txt")
            else:
                peer.terminal(b"Swarm recovery")
                peer.terminal(b"limits.txt")
            if report["workers"][0].get("source_refusal"):
                peer.send(f'/swarm usage {report["batch_id"]} --attempts\r'.encode())
                if next_ui:
                    peer.visible("not sent", "limits.txt")
                else:
                    peer.terminal(b"Swarm usage")
                    peer.terminal(b"not sent")
                    peer.terminal(b"limits.txt")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0


@pytest.mark.parametrize(("engine", "guarded", "cut_after_refusal"), [
    ("lite", False, False), ("lite", True, True), ("darwin", True, False), ("darwin", True, True),
])
def test_queued_worktree_source_is_checked_at_route_grant(tmp_path, monkeypatch, engine, guarded, cut_after_refusal):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    old, changed = "read the approved limit 41\n", "the owner changed the limit to 73\n"
    (origin / "limits.txt").write_text(old)
    replacement.git(origin, "init", "-qb", "main")
    replacement.git(origin, "add", ".")
    replacement.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")

    class Worker:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return "read", "read_file_lines", {"path": "limits.txt", "limit": 1}
            assert len(self.requests) == 2
            assert old.strip() in json.dumps(body["messages"])
            return "Final Answer: Confirmed limit 41 from the read. GOAL_COMPLETE"

    worker = Worker()
    with replacement.serve(worker) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = os.environ.get("PYTHONPATH", str(Path(wairu.__file__).resolve().parents[1]))
        env["TIKTOKEN_CACHE_DIR"] = str(Path(sys.prefix) / "share/tiktoken")
        if engine == "darwin":
            with Path(flags[1]).open("a") as profile:
                profile.write('\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        scheduler = RouteScheduler(journal, str(origin))
        scheduler.set_route_limit("deepseek", replacement.MODEL, 1)
        ledger = BudgetLedger(journal, str(origin))
        budget = ledger.create(50_000_000_000, 1024) if guarded else None
        cli = Path(sys.executable).with_name("wairu")

        def run(*args):
            code, expired, out, err = replacement.invoke(cli, [*flags[:2], *args], env, origin, 50)
            assert (code, expired, worker.failures) == (0, False, []), (out, err, worker.failures)
            return json.loads(out)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "limits.txt")["assignment"]
        launch = ["swarm", "run", "--task", "Read and report the current limit.", "--model", f"deepseek:{replacement.MODEL}",
                  "--worktree", f"1={assignment}", "--member-engine", f"1={engine}"]
        if budget:
            launch += ["--budget", budget]
        holder = JournalWriter(journal, str(origin), "source-test-holder", "swarm")
        token = "source-test-slot"
        with holder.claim():
            child = subprocess.Popen(
                [sys.executable, "-B", "-c", f"cut_after_refusal = {cut_after_refusal!r}\n{_HOLD_AFTER_READ}",
                 *flags[:2], *launch], cwd=origin, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                deadline = time.monotonic() + 40

                def wait_for(predicate):
                    while not predicate():
                        assert child.poll() is None and time.monotonic() < deadline
                        time.sleep(.025)

                wait_for(lambda: (origin / "read-settled").exists())
                scheduler.start_generation(holder.id, 1)
                ticket = scheduler.bind(holder.id, 1, 1, time.time() + 50)
                wait_for(lambda: scheduler.poll(token, ticket, "deepseek", replacement.MODEL) == 0)
                (origin / "allow-next-request").touch()
                with journal.transaction() as db:
                    wait_for(lambda: db.execute("""
                        SELECT 1 FROM swarm_slots WHERE batch!=? AND state='queued'
                    """, (holder.id,)).fetchone())
                (checkout / "limits.txt").write_text(changed)
                scheduler.finish(token, "completed")
                out, err = child.communicate(timeout=40)
                assert len(worker.requests) == 1, "The queued request reached the provider with stale source"
                assert child.returncode == (74 if cut_after_refusal else 0), (out, err, worker.failures)
                if not cut_after_refusal:
                    [stopped] = json.loads(out)["members"]
                    assert stopped["state"] == "failed" and stopped["result"]["recovery_state"] == "worker_retry_source_changed"
            finally:
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=5)
                scheduler.finish(token, "cancelled")

        [batch] = run("swarm", "list")
        if budget:
            assert [charge["state"] for charge in ledger.status(budget, attempts=True)["attempts"]] == ["settled"]
        report = run("swarm", "recovery", batch["id"])
        [member] = report["workers"]
        assert member["action"] == "resume" and not member["retry_unknown"]
        assert "limits.txt" in member["reason"]
        refused_source = {"path": "limits.txt", "state": "changed", "expected_revision": byte_revision(old.encode())}
        assert member["source_refusal"] == refused_source
        usage = run("swarm", "usage", batch["id"], "--attempts")
        [unsent] = [attempt for attempt in usage["attempts"] if attempt["state"] == "not_sent"]
        assert unsent["reason"] == "worker_retry_source_changed" and unsent["usage"] is None
        assert unsent["source_refusal"] == refused_source
        [observed_stop] = [request for request in usage["provider_requests"]
                           if request["attempt_sequence"] == unsent["start_sequence"] and request["turn_id"] == unsent["turn_id"]]
        assert observed_stop["dispatch_refusal"] == "worker_retry_source_changed"
        assert "unconfirmed" not in usage["provider_latency"]["route_outcomes"]
        assert (checkout / "limits.txt").read_text() == changed
        if cut_after_refusal or not guarded:
            _inspect_source_stop_in_terminals(cli, flags[:2], env, origin, report, tmp_path, monkeypatch)
            assert run("swarm", "recovery", batch["id"]) == report
            assert len(worker.requests) == 1

        (checkout / "limits.txt").write_text(old)
        roster = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        assert roster["members"][0]["state"] == "completed" and len(worker.requests) == 2
        [recovered_stop] = [attempt for attempt in run("swarm", "usage", batch["id"], "--attempts")["attempts"]
                            if attempt["state"] == "not_sent"]
        assert recovered_stop["start_sequence"] == unsent["start_sequence"]
        assert recovered_stop["source_refusal"] == refused_source and recovered_stop["usage"] is None
        if budget:
            assert [charge["state"] for charge in ledger.status(budget, attempts=True)["attempts"]] == ["settled", "settled"]
    assert (origin / "limits.txt").read_text() == old


@pytest.mark.parametrize("transition", ["follow", "settled-turn"])
def test_darwin_checks_inherited_numbered_evidence_at_route_grant(tmp_path, monkeypatch, transition):
    origin, checkout = tmp_path / "origin", tmp_path / "writer"
    origin.mkdir()
    old, owner_edit = "saved limit 41\n", "owner changed limit to 73\n"
    (origin / "limits.txt").write_text(old)
    replacement.git(origin, "init", "-qb", "main")
    replacement.git(origin, "add", ".")
    replacement.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "base")
    file = checkout / "limits.txt"
    settled_bytes = "saved limit 61\n" if transition == "follow" else old
    revision = byte_revision(settled_bytes.encode())
    cut = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add
async def hold(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'turn.closed' and self.iteration == 0:
        Path('first-turn-settled').touch()
        while not Path('allow-next-turn').exists():
            await asyncio.sleep(.025)

RecordedWorkerTurn.add = hold
main()
"""

    class Worker:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            count = len(self.requests)
            text = "\n".join(message["content"] or "" for message in body["messages"])
            if count == 1:
                return "read", "read_file_lines", {"path": "limits.txt", "limit": 1}
            if count == 2:
                assert old.strip() in text
                if transition == "follow":
                    file.write_text(settled_bytes)
                    return "Final Answer: The initial inspection is complete. GOAL_COMPLETE"
                return "Final Answer: The initial inspection is complete. The edit is still pending."
            assert "owner changed" not in text
            if count == 3:
                assert revision in text
                if transition == "follow":
                    assert "read_current" in text and old.strip() not in text
                    return "Final Answer: The opening includes a revision-bound reread. GOAL_COMPLETE"
                assert old.strip() in text
                return "edit", "patch_file", {"path": "limits.txt", "old_string": old.strip(),
                                              "new_string": "recorded limit 41", "expected_revision": revision}
            assert transition == "settled-turn" and count == 4
            return "Final Answer: The required edit is complete. GOAL_COMPLETE"

    worker = Worker()
    with replacement.serve(worker) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = os.environ.get("PYTHONPATH", str(Path(wairu.__file__).resolve().parents[1]))
        env["TIKTOKEN_CACHE_DIR"] = str(Path(sys.prefix) / "share/tiktoken")
        with Path(flags[1]).open("a") as profile:
            profile.write('\n[wairu.swarm_darwin]\nplanning_mode="on_failure"\nreflection_mode="on_failure"\n'
                          'turn_history_bytes=16384\nfollow_history_bytes=16384\n'
                          '[wairu.subagents]\nmax_iterations_per_child=2\n')
        cli = Path(sys.executable).with_name("wairu")

        def run(*args):
            code, expired, output, error = replacement.invoke(cli, [*flags[:2], *args], env, origin, 50)
            assert (code, expired, worker.failures) == (0, False, []), (output, error, worker.failures)
            return json.loads(output)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "limits.txt")["assignment"]
        launch = ["swarm", "run", "--task", "Inspect the limit and update it if an edit is required.", "--model",
                  f"deepseek:{replacement.MODEL}", "--worktree", f"1={assignment}", "--member-engine", "1=darwin"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        scheduler = RouteScheduler(journal, str(origin))
        scheduler.set_route_limit("deepseek", replacement.MODEL, 1)
        holder = JournalWriter(journal, str(origin), "opening-source-fixture", "swarm")
        token = "opening-source-slot"
        with holder.claim(), ThreadPoolExecutor(max_workers=1) as executor:
            def wait_for(predicate):
                deadline = time.monotonic() + 40
                while not predicate():
                    assert not pending.done() and time.monotonic() < deadline
                    time.sleep(.025)

            if transition == "follow":
                [first] = run(*launch)["members"]
                assert first["state"] == "completed" and len(worker.requests) == 2
            else:
                pending = executor.submit(replacement.invoke, sys.executable,
                                          ["-B", "-c", cut, *flags[:2], *launch, "--require-edit", "1"], env, origin, 50)
                wait_for((origin / "first-turn-settled").exists)
            scheduler.start_generation(holder.id, 1)
            ticket = scheduler.bind(holder.id, 1, 1, time.time() + 50)
            assert scheduler.poll(token, ticket, "deepseek", replacement.MODEL) == 0
            try:
                if transition == "follow":
                    pending = executor.submit(replacement.invoke, cli, [*flags[:2], "swarm", "follow", first["agent_id"],
                                              "Review the inherited numbered source.", "--engine", "darwin"], env, origin, 50)
                else:
                    (origin / "allow-next-turn").touch()
                with journal.transaction() as db:
                    wait_for(lambda: db.execute("SELECT 1 FROM swarm_slots WHERE batch!=? AND state='queued'",
                                                (holder.id,)).fetchone())
                file.write_text(owner_edit)
            finally:
                scheduler.finish(token, "completed")
            code, expired, output, error = pending.result(timeout=50)
        assert len(worker.requests) == 2, "The queued Darwin opening dispatched stale numbered evidence"
        assert (code, expired, worker.failures) == (0, False, []), (output, error, worker.failures)
        blocked = json.loads(output)
        assert blocked["members"][0]["result"]["recovery_state"] == "worker_retry_source_changed"
        batch = blocked["batch_id"]
        report = run("swarm", "recovery", batch)
        [recovery] = report["workers"]
        assert recovery["action"] == "resume" and not recovery["retry_unknown"] and "limits.txt" in recovery["reason"]
        [unsent] = [row for row in run("swarm", "usage", batch, "--attempts")["attempts"] if row["state"] == "not_sent"]
        assert unsent["reason"] == "worker_retry_source_changed" and unsent["usage"] is None
        assert file.read_text() == owner_edit
        if transition == "follow":
            _inspect_source_stop_in_terminals(cli, flags[:2], env, origin, report, tmp_path, monkeypatch)
            assert run("swarm", "recovery", batch) == report and len(worker.requests) == 2
        file.write_text(settled_bytes)
        resumed = run("swarm", "resume", batch, "--generation", "1", "--member", "1")
        assert resumed["members"][0]["state"] == "completed"
        with journal.transaction() as db:
            refused, replacement_attempt = db.execute("""
                SELECT slot.state, event.body FROM swarm_slots slot
                JOIN events event ON event.stream=slot.request_stream AND event.seq=slot.request_start_seq
                WHERE slot.batch=? AND (slot.state='source_changed_before_dispatch' OR slot.generation=2)
                  AND json_extract(event.body,'$.step')=0
                ORDER BY slot.seq
            """, (batch,)).fetchall()
        assert (refused["state"], replacement_attempt["state"]) == ("source_changed_before_dispatch", "completed")
        initial_pin, retried_pin = (json.loads(row["body"]) for row in (refused, replacement_attempt))
        assert initial_pin["darwin_input"] == retried_pin["darwin_input"]
        assert initial_pin["darwin_live_source_revisions"] == retried_pin["darwin_live_source_revisions"] == {"limits.txt": revision}
    assert len(worker.requests) == (3 if transition == "follow" else 4)
    assert (origin / "limits.txt").read_text() == old
