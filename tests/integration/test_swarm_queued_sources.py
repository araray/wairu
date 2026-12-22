"""Hold the only route slot while an approved worktree observation becomes stale."""

import json
import os
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import pytest

import wairu
from benchmarks import replacement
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


@pytest.mark.parametrize(("engine", "guarded", "cut_after_refusal"), [
    ("lite", False, False), ("lite", True, True), ("darwin", True, False),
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
        assert ("source" if cut_after_refusal else "limits.txt") in member["reason"].lower()
        usage = run("swarm", "usage", batch["id"], "--attempts")
        [unsent] = [attempt for attempt in usage["attempts"] if attempt["state"] == "not_sent"]
        assert unsent["reason"] == "worker_retry_source_changed" and unsent["usage"] is None
        assert (checkout / "limits.txt").read_text() == changed
        if not guarded:
            monkeypatch.syspath_prepend(str(Path(replacement.__file__).parent))
            from replacement_interactive import Peer

            terminal_env = {**env, "TERM": "xterm-256color", "PROMPT_TOOLKIT_NO_CPR": "1"}
            for launcher in ("wairu", "wairu-next"):
                next_ui = launcher == "wairu-next"
                if next_ui and (find_spec("avui") is None or not (cli.parent / launcher).exists()):
                    continue
                argv = [str(cli.parent / launcher), *flags[:2], "run", "--session", report["session_id"]]
                with Peer(argv, terminal_env, origin, 30, tmp_path / f"{launcher}-recovery.log", screen=next_ui,
                          dimensions=(24, 80)) as peer:
                    if next_ui:
                        peer.visible("Enter sends")
                    else:
                        peer.terminal(b"wairu [")
                    peer.send(f'/swarm recovery {batch["id"]}\r'.encode())
                    if next_ui:
                        peer.visible("Swarm recovery", "limits.txt")
                    else:
                        peer.terminal(b"Swarm recovery")
                        peer.terminal(b"limits.txt")
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=15) == 0
            assert run("swarm", "recovery", batch["id"]) == report
            assert len(worker.requests) == 1

        (checkout / "limits.txt").write_text(old)
        roster = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1")
        assert roster["members"][0]["state"] == "completed" and len(worker.requests) == 2
        if budget:
            assert [charge["state"] for charge in ledger.status(budget, attempts=True)["attempts"]] == ["settled", "settled"]
    assert (origin / "limits.txt").read_text() == old
