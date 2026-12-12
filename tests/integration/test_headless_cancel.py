"""Stop a recorded headless run through the installed CLI and SQLite journal."""

import json
import os
import shlex
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from threading import Event, Lock

import pytest

from benchmarks import replacement
from tests.integration.test_openrouter_stream_recovery import MODEL, configure, stream_response
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, ProcessJobs
from wairu.sessions.trace import inspect_trace


@pytest.mark.parametrize("cut", ["foreground-shell", "dead-owner", "supervised-live", "supervised-dead", "supervised-detached"])
def test_installed_headless_cancel_preserves_the_observed_boundary(tmp_path, monkeypatch, cut):
    pytest.importorskip("openrouter")
    supervised = cut.startswith("supervised-")
    if supervised and os.name != "posix":
        pytest.skip("Requires a local POSIX supervisor")
    shell = cut != "dead-owner"
    live_owner = cut in {"foreground-shell", "supervised-live"}
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=None))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    started, release = Event(), Event()
    child = workspace / "shell.pid"
    (workspace / "hold.py").write_text(
        "import os, signal, time\nfrom pathlib import Path\n"
        + (
            "def stopping(*_):\n    Path('stop-signal').touch()\n    time.sleep(2)\n"
            "signal.signal(signal.SIGTERM, stopping)\n" if supervised else ""
        )
        + "Path('shell.pid').write_text(str(os.getpid()))\n"
        "time.sleep(35)\nPath('unexpected-completion').touch()\n"
    )

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, _body):
            if len(self.requests) != 1:
                raise ValueError("Cancellation allowed an extra provider request")
            if shell:
                started.set()
                return "wait", "run_command", {"command": f"exec {shlex.quote(sys.executable)} -B hold.py"}

            def hold():
                started.set()
                release.wait(30)
                return "Late provider reply."

            return hold

    script = Script()
    trace = tmp_path / "cancel.jsonl"
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        if supervised:
            with profile.open("a") as config:
                config.write("\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\n")
        base = [str(entry), "--config", str(profile)]
        options = ["--engine", "lite", "--provider", "openrouter", "--model", MODEL,
                   "--allowed-tools", "run_command", "--output-format", "jsonl"]

        def cli(*args, code=0):
            process = subprocess.run([*base, *args], cwd=workspace, env=env, capture_output=True, text=True, timeout=25)
            assert process.returncode == code, process.stderr
            if args[0] == "trace":
                return [json.loads(process.stdout)]
            return [json.loads(line) for line in process.stdout.splitlines()]

        argv = [*base, *options, "-p", "Run the requested check.", "--record-turn", "--trace-file", str(trace), "--trace-http"]
        jobs = job = None
        with subprocess.Popen(argv, cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as owner:
            try:
                assert started.wait(20) and owner.poll() is None
                if shell:
                    deadline = time.monotonic() + 15
                    while not child.exists() or not child.read_text():
                        if owner.poll() is not None:
                            pytest.fail(owner.communicate()[1])
                        assert time.monotonic() < deadline
                        time.sleep(.02)
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                [turn] = journal.streams(str(workspace), "coding")
                identifier, cursor = turn["id"], turn["tail"]
                if supervised:
                    observed = CodingReceipts(journal, str(workspace), identifier)
                    observed.load()
                    [effect] = observed.effects.values()
                    job = effect["proof"]["foreground_job"]
                    jobs = ProcessJobs(journal, str(workspace), f"headless-{identifier}")
                    assert jobs.inspect(job)["state"] == "running"
                    with journal.transaction(write=True) as db:
                        db.execute("CREATE TABLE test_stop_boundary (job TEXT PRIMARY KEY, state TEXT)")
                        db.execute("INSERT INTO test_stop_boundary VALUES (?, NULL)", (job,))
                        db.execute("""
                            CREATE TRIGGER test_foreground_at_cancel AFTER INSERT ON events
                            WHEN NEW.kind = 'turn.cancelled' BEGIN
                                UPDATE test_stop_boundary SET state =
                                    (SELECT state FROM local_jobs WHERE id = test_stop_boundary.job);
                            END
                        """)
                if cut == "dead-owner":
                    deadline = time.monotonic() + 5
                    while not inspect_trace(trace)["provider_attempts"]:
                        assert owner.poll() is None and time.monotonic() < deadline
                        time.sleep(.02)
                if not live_owner:
                    owner.kill()
                    owner.communicate(timeout=10)
                if cut == "supervised-detached":
                    assert jobs.detach(job)["attachment"] == "detached"
                stop = ("turn", "cancel", identifier, "--at", str(cursor), "--command-id", "c" * 32)
                [receipt] = cli(*stop)
                assert receipt["state"] in ({"queued", "stopped"} if live_owner else {"stopped"})
                if live_owner:
                    output, error = owner.communicate(timeout=12)
                    assert owner.returncode == 130, error
                    frames = [json.loads(line) for line in output.splitlines()]
                    assert frames[-1]["status"] == "cancelled" and "result" not in frames[-1]
                    assert not Path(f"/proc/{int(child.read_text())}").exists()
                    assert not (workspace / "unexpected-completion").exists()
                    [timeline] = cli("trace", "timeline", str(trace))
                    [event] = [item for item in timeline["events"] if item["kind"] == "turn.cancelled"]
                    assert event["observed_in"][0]["kind"] == "turn.cancelled"
                if supervised:
                    state = jobs.inspect(job)
                    with journal.transaction() as db:
                        at_cancel = db.execute("SELECT state FROM test_stop_boundary WHERE job=?", (job,)).fetchone()[0]
                    if cut == "supervised-detached":
                        assert at_cancel == "running"
                        assert state["attachment"] == "detached" and state["state"] == "running"
                        assert not (workspace / "stop-signal").exists()
                    else:
                        assert at_cancel == "cancelled"
                        assert state["state"] == "cancelled"
                        assert (workspace / "stop-signal").exists()
                        assert not Path(f"/proc/{int(child.read_text())}").exists()
                [stopped] = cli(*stop)
                assert stopped["state"] == "stopped" and stopped["at"] == cursor
                watched = cli("turn", "watch", identifier, "--once", "--json")
                [watch] = [row for row in watched if row["type"] == "watch.cancel"]
                assert watch["stop_seq"] == stopped["stop_seq"] and watched[-1]["state"] == "cancelled"
                [recovery] = cli("turn", "recovery", identifier, "--json")
                assert recovery["phase"] == "cancelled"
                if cut == "dead-owner":
                    [attempt] = inspect_trace(trace)["provider_attempts"]
                    assert attempt["outcome"] == "unconfirmed" and recovery["recovery"] is None
                    assert recovery["unconfirmed_model_step"] == 0
            finally:
                release.set()
                if owner.poll() is None:
                    owner.kill()
                    owner.communicate(timeout=10)
                if jobs is not None and jobs.stop(job)["state"] in ACTIVE_JOB_STATES:
                    deadline = time.monotonic() + 5
                    while jobs.inspect(job)["state"] in ACTIVE_JOB_STATES:
                        assert time.monotonic() < deadline
                        time.sleep(.02)

    # Terminal replay works with no endpoint and no credentials.
    env.pop("OPENROUTER_API_KEY")
    replay = cli(*options, "--resume-turn", identifier, code=130)
    assert replay[-1]["status"] == "cancelled" and replay[-1]["replayed"] is True
    assert len(script.requests) == 1 and not script.failures
    events = list(journal.replay(str(workspace), "coding", identifier))
    assert events[-1]["kind"] == "turn.cancelled" and events[-1]["seq"] == stopped["stop_seq"]
    assert [row["kind"] for row in events].count("attempt.started") == 1
