"""Exercise ready-step concurrency, effect barriers and native schedule recovery."""

import json
import os
import signal
import sqlite3
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

import wairu

RITUAL = """\
id: team/parallel
steps:
  - id: slow
    wairu:
      tool: model.ask
      arguments: {instruction: Hold the slow operation.}
      exports: [text]
  - id: fast
    wairu:
      tool: model.ask
      arguments: {instruction: Finish the fast operation.}
      exports: [text]
  - id: audit
    wairu:
      tool: files.read_file_lines
      arguments: {path: evidence.txt}
      when: {value: {step: fast, output: text}, equals: Fast completed}
      exports: [text]
  - id: publish
    wairu:
      tool: files.patch_file
      arguments:
        path: report.txt
        old_string: Pending
        new_string: {step: audit, output: text}
"""

CLI = """\
import os
import signal
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_scheduling import RouteScheduler

record = JournalWriter.record
async def interrupt(self, command, kind, body, **kwargs):
    if (os.getenv("PARALLEL_CUT") == "slow_result"
        and kind == "step.finished" and body.get("step") == "slow"):
        os.killpg(os.getpid(), signal.SIGKILL)
    await record(self, command, kind, body, **kwargs)
    if kind == "step.finished" and body.get("step") == "audit" and body["state"] == "succeeded":
        Path(os.environ["PARALLEL_GATE"]).touch()

poll = RouteScheduler.poll
def interrupt_at_slot(self, token, owner, provider, model):
    delay = poll(self, token, owner, provider, model)
    if delay == 0 and os.getenv("PARALLEL_CUT") == "route_slot":
        os.killpg(os.getpid(), signal.SIGKILL)
    return delay

JournalWriter.record = interrupt
RouteScheduler.poll = interrupt_at_slot
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises hard kills and native SDK recovery")
def test_parallel_workflow_refills_ready_slot_and_recovers_its_route_generation(
    tmp_path, monkeypatch
):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    gate = tmp_path / "audit-finished"

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.slow_started = threading.Event()

        def answer(self, body):
            user = next(row["content"] for row in body["messages"] if row["role"] == "user")
            if not body["stream"] or body.get("tools"):
                raise ValueError("The scheduled model step must use the guarded text stream")
            if "Hold the slow operation." in user:
                self.slow_started.set()

                def slow():
                    deadline = time.monotonic() + 15
                    while time.monotonic() < deadline:
                        if gate.exists():
                            return "Slow completed"
                        time.sleep(0.02)
                    raise ValueError("The dependent audit did not run while the slow call was live")

                return slow
            if "Finish the fast operation." in user:

                def fast():
                    if self.slow_started.wait(10):
                        return "Fast completed"
                    raise ValueError("The independent model requests did not overlap")

                return fast
            raise ValueError("Unexpected model instruction")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Verified independently.\n")
    target = workspace / "report.txt"
    target.write_text("Pending\n")
    grimoire = tmp_path / "grimoire"
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text(
        "name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n"
    )
    (grimoire / "rituals" / "parallel.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        env["PARALLEL_GATE"] = str(gate)
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n")

        def cli(*args, status=0, cut=None):
            child = {**env, **({"PARALLEL_CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, workspace, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        options = (
            "team/parallel",
            "--model-route",
            f"deepseek/{fixture.MODEL}",
            "--budget",
            budget,
        )
        serial = cli("workflow", "plan", *options)
        plan = cli("workflow", "plan", *options, "--jobs", "2")
        assert serial["version"] == 2 and "jobs" not in serial
        assert plan["version"] == 6 and plan["jobs"] == 2 and plan["sha256"] != serial["sha256"]
        cli("workflow", "open", *options, "--expect", plan["sha256"], status=2)
        run = cli("workflow", "open", *options, "--jobs", "2", "--expect", plan["sha256"])["id"]
        pending = cli("workflow", "run", run)
        for name in ("slow", "fast"):
            cli("workflow", "decide", run, pending["steps"][name]["approval"], "approve")
        assert not script.requests

        def tickets():
            journal = tmp_path / "home/.local/share/wairu/journal/sessions.sqlite3"
            with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True)) as db:
                return db.execute(
                    "SELECT generation, member, state FROM swarm_slots WHERE batch=? ORDER BY seq",
                    (run,),
                ).fetchall()

        cli("workflow", "run", run, cut="route_slot", status=-signal.SIGKILL)
        original = tickets()
        assert original and any(state == "active" for _, _, state in original)
        assert not script.requests and not cli("budget", "show", budget, "--attempts")["attempts"]

        cli("workflow", "run", run, cut="slow_result", status=-signal.SIGKILL)
        interrupted = cli("workflow", "show", run)["steps"]
        assert interrupted["slow"]["state"] == "running"
        assert interrupted["fast"]["state"] == interrupted["audit"]["state"] == "succeeded"
        assert interrupted["publish"]["state"] == "pending" and target.read_text() == "Pending\n"
        settled = tickets()
        assert [state for _, _, state in settled[: len(original)]] == ["abandoned"] * len(original)
        assert {member for _, member, state in settled if state == "completed"} == {1, 2}
        assert max(generation for generation, _, _ in settled) > original[0][0]
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(attempts) == len(script.requests) == 2 and all(
            row["state"] == "settled" for row in attempts
        )

        recovered = cli("workflow", "run", run)["steps"]
        assert recovered["slow"]["recovery"] == "saved_completion"
        assert recovered["slow"]["outputs"]["text"] == "Slow completed"
        assert recovered["audit"] == interrupted["audit"]
        assert cli("budget", "show", budget, "--attempts")["attempts"] == attempts
        assert len(script.requests) == 2 and not script.failures
        patch = recovered["publish"]
        assert patch["state"] == "awaiting_approval"
        cli("workflow", "decide", run, patch["approval"], "approve")
        assert cli("workflow", "run", run)["state"] == "completed"
        assert target.read_text() == "Verified independently.\n"
