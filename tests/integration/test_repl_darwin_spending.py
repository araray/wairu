"""Drive guarded Darwin through a real terminal and its original SQLite receipts."""

import json
import os
import select
import sys
import time
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger


@pytest.mark.parametrize("kind", ["direct", "pool", "ambiguous"])
def test_terminal_darwin_recovers_guarded_phases(tmp_path, monkeypatch, kind):
    pytest.importorskip("avui")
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
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_attempts import FlyDarwinAttempts

finish = FlyDarwinAttempts.finish

async def hold(self, number, record, **kwargs):
    if record["phase"] == "think" and record["outcome"] == "completed":
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return await finish(self, number, record, **kwargs)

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
""")
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(1_000_000_000, 256)
        direct = ["--model", f"deepseek:{replacement.MODEL}"]
        choice = direct if kind == "direct" else ["--pool", "parent"]
        entry = [str(Path(sys.executable).with_name("wairu-next" if kind == "pool" else "wairu"))]
        options = ["--config", str(profile), "run", "--tui-backend", "avui", "--session", "guard-test"]
        with Peer([*launcher, *options, "--engine", "darwin", "--budget", budget, *choice],
                  env, workspace, 85, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Write the artifact once.\r")
            if kind == "ambiguous":
                peer.terminal(b"no confirmed reply")
            else:
                while not barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    if select.select([peer.output], [], [], 0.05)[0]:
                        peer.read("the retained Darwin reply")
                assert barrier.exists(), (primary.failures, fallback.failures, peer.log)
            assert not target.exists()
            peer.kill()
        before = ledger.status(budget, attempts=True)["attempts"]
        assert len(before) == (3 if kind == "pool" else 2)
        turns = invoke(workspace, env, profile, "turn", "list", timeout=35)
        [turn] = [row["id"] for row in json.loads(turns.stdout) if row.get("engine") == "darwin"]
        saved = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
        assert saved["parent_budget_id"] == budget
        if kind != "direct":
            assert saved["parent_pool"] == "parent"
        with Peer([*entry, *options], env, workspace, 85, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            peer.terminal(b"has a charge record and no saved reply" if kind == "ambiguous" else b"has a saved reply")
            peer.send(b"/resume-turn\r")
            if kind == "ambiguous":
                peer.terminal(b"no confirmed reply")
                assert not target.exists()
            else:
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
        assert calls.count(("fallback", "write")) == (1 if kind == "pool" else 0)
        assert not (primary.failures or fallback.failures)
        if kind == "ambiguous":
            assert [row["state"] for row in after] == ["settled", "unknown"]
        else:
            assert after[-1]["state"] == "settled"
            closed = json.loads(invoke(workspace, env, profile, "turn", "show", turn).stdout)
            assert closed["state"] == "completed" and closed["native_effects_count"] == 1
