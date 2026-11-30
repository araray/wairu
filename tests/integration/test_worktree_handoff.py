"""Qualify a scheduled worktree handoff through real CLI processes and Git."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pytest

import wairu
from wairu.daemon.client import DaemonClient
from wairu.sessions.journal import SessionJournal
from wairu.sessions.schedule_rules import format_due
from wairu.sessions.swarm_view import _summary
from wairu.sessions.swarm_worktrees import worktree_progress

HOST = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter, SessionJournal

record = JournalWriter.record
async def cut_stage(self, command, kind, body, **kwargs):
    if kind == os.getenv("CUT_HANDOFF_STAGE"):
        os.killpg(os.getpid(), signal.SIGKILL)
    await record(self, command, kind, body, **kwargs)

JournalWriter.record = cut_stage
append = SessionJournal.append_in_transaction
def cut_delivery(self, db, **kwargs):
    if kwargs["kind"] == os.getenv("CUT_HANDOFF_STAGE"):
        os.killpg(os.getpid(), signal.SIGKILL)
    return append(self, db, **kwargs)

SessionJournal.append_in_transaction = cut_delivery
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises cold process recovery")
def test_due_handoff_reuses_both_settled_stages_without_repeating_effects(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    origin = tmp_path / "repo"
    origin.mkdir()
    checkout = tmp_path / "assignment"
    owner_note = origin / "owner.txt"
    (origin / "left.txt").write_text("original\n")
    owner_note.write_text("committed\n")
    fixture.git(origin, "init", "-q", "-b", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost", "commit", "-qm", "base")
    owner_note.write_text("owner staged\n")
    fixture.git(origin, "add", "owner.txt")
    baseline = fixture.snapshot(origin), fixture.git_state(origin)

    host = tmp_path / "wairu-host"
    host.write_text(f"#!{sys.executable}\n" + HOST)
    host.chmod(0o700)
    counter = tmp_path / "verifier-invocations"
    profile = tmp_path / "checks.toml"
    argv = [sys.executable, "-c",
            "import sys; assert open('left.txt').read() == 'candidate\\n'; "
            "assert open('owner.txt').read() == 'committed\\n'; open(sys.argv[1], 'a').write('checked\\n')",
            str(counter)]
    profile.write_text(f'version=1\n[[checks]]\nname="candidate"\nargv={json.dumps(argv)}\ntimeout_seconds=10\n')

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            brief = json.loads(next(m["content"] for m in body["messages"] if m["role"] == "user"))
            evidence = brief["review_evidence"]
            if ("+candidate" not in evidence["diff"] or "owner staged" in evidence["diff"]
                or evidence["verifications"][0]["state"] != "passed" or body.get("tools")):
                raise ValueError("The scheduled review received invalid candidate evidence")
            choice = "approve" if body["model"] == fixture.MODEL else "changes-requested"
            return json.dumps({"choice": choice, "rationale": "Scoped change.",
                               "strongest_objection": "Check other callers.", "verification": "Read the named receipt."})

    script = Script()
    with fixture.serve(script) as base_url, tempfile.TemporaryDirectory(prefix="wairu-ipc-") as ipc_dir:
        env, _ = fixture.configure("wairu", tmp_path, base_url)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        socket_path = Path(ipc_dir) / "wairu.sock"
        pid_file = Path(ipc_dir) / "wairu.pid"
        with config.open("a") as stream:
            stream.write(
                '\n[wairu.council.presets.release]\nrevision=1\n'
                'seats=["primary=deepseek/deepseek-flash","second=deepseek/deepseek-chat"]\n'
                f'\n[wairu.daemon]\nsocket_path={json.dumps(str(socket_path))}\n'
                f'pid_file={json.dumps(str(pid_file))}\nhandoff_poll_seconds=1\n',
            )

        def invoke(*args, status=0, cut=None):
            local_env = {**env, **({"CUT_HANDOFF_STAGE": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                host, ["--config", str(config), *args], local_env, origin, 45,
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else None

        def daemon_cli(action):
            code, expired, stdout, stderr = fixture.invoke(
                host, ["--config", str(config), "daemon", action], env, origin, 45,
            )
            assert not expired and code == 0, (stdout + stderr).decode(errors="replace")
            return stdout

        @contextmanager
        def daemon(*, cut=None):
            local_env = {**env, **({"CUT_HANDOFF_STAGE": cut} if cut else {})}
            argv = [str(host), "--config", str(config), "daemon", "start", "--worktree-handoffs"]
            with subprocess.Popen(argv, cwd=origin, env=local_env, start_new_session=True,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                try:
                    yield process
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                    process.communicate(timeout=5)

        async def observed(client, process, identifier, *, key="id"):
            async with asyncio.timeout(30):
                while True:
                    assert process.poll() is None
                    try:
                        status = await client.status()
                        if (status["worktree_handoffs"]["last"] or {}).get(key) == identifier:
                            return status
                    except (ConnectionError, TimeoutError):
                        pass
                    await asyncio.sleep(0.1)

        def commit(contents, title):
            (checkout / "left.txt").write_text(contents)
            fixture.git(checkout, "add", "left.txt")
            fixture.git(checkout, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost", "commit", "-qm", title)
            return fixture.git(checkout, "rev-parse", "HEAD").strip()

        budget = invoke("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
        created = invoke("worktree", "create", str(checkout), "--target", "main", "--owns", "left.txt",
                         "--verifier-profile", str(profile), "--reviewer-preset", "release", "--review-budget", budget)
        assignment, base = created["assignment"], created["base"]
        head = commit("candidate\n", "candidate")
        transition = ("worktree", "handoff")
        enqueue = (*transition, "enqueue", assignment, "--base", base, "--head", head)
        future = invoke(*enqueue, "--at", "2041-01-01T00:00:00Z")
        assert future == invoke(*enqueue, "--at", "2041-01-01T01:00:00+01:00")
        assert invoke(*transition, "worker", "--once") is None
        assert invoke(*transition, "run", future["id"], status=1) == future
        assert not counter.exists() and not script.requests

        job = invoke(*enqueue)
        assert job == invoke(*enqueue)
        run = (*transition, "run", job["id"])
        invoke(*run, cut="handoff.verified", status=-signal.SIGKILL)
        assert invoke(*transition, "show", job["id"])["state"] == "verifying"
        assert counter.read_text() == "checked\n" and not script.requests

        admitted_config = config.read_text()
        config.write_text(admitted_config.replace(f"{base_url}/v1", f"{base_url}/moved/v1"))
        try:
            blocked = invoke(*run, status=1)
            assert blocked["state"] == "review_blocked" and blocked["block"]["council"]
            assert invoke(*transition, "worker", "--once") is None
            assert counter.read_text() == "checked\n" and not script.requests
        finally:
            config.write_text(admitted_config)
        assert invoke(*transition, "retry", job["id"])["state"] == "reviewing"
        with daemon(cut="handoff.reviewed") as process:
            stdout, stderr = process.communicate(timeout=45)
            assert process.returncode == -signal.SIGKILL, (stdout + stderr).decode(errors="replace")
        at_cut = invoke(*transition, "show", job["id"])
        assert at_cut["state"] == "reviewing"
        assert at_cut["verification"]["round"] == job["verifier_round"]
        assert counter.read_text() == "checked\n" and len(script.requests) == 2
        [council] = invoke("council", "list")
        memo = invoke("council", "show", council["id"])
        assert len(memo["rounds"]) == 1 and memo["recommendation"] is None and memo["status"] == "unresolved"

        client = DaemonClient(str(socket_path), timeout=1)
        with daemon() as process:
            status = asyncio.run(observed(client, process, job["id"]))
            assert status["running"] and not status["goal_active"] and not status["heartbeat_running"]
            assert status["worktree_handoffs"] == {
                "repository": str(origin), "poll_seconds": 1, "last": {"id": job["id"], "state": "reviewed"},
            }
            assert socket_path.stat().st_mode & 0o777 == 0o600
            stdout = daemon_cli("status")
            assert b"Worktree Handoffs" in stdout and b"reviewed" in stdout
            assert b"Daemon paused" in daemon_cli("pause")
            next_head = commit("candidate two\n", "new candidate")
            stale_job = invoke(*transition, "enqueue", assignment, "--base", base, "--head", next_head)
            assert invoke(*transition, "show", stale_job["id"])["state"] == "queued"
            assert asyncio.run(client.status())["paused"]
            commit("candidate three\n", "supersede candidate")
            assert b"Daemon resumed" in daemon_cli("resume")
            status = asyncio.run(observed(client, process, stale_job["id"]))
            assert status["worktree_handoffs"]["last"]["state"] == "candidate_stale"
            assert asyncio.run(client.stop())
            stdout, stderr = process.communicate(timeout=15)
            assert process.returncode == 0, (stdout + stderr).decode(errors="replace")
        assert not pid_file.exists() and not socket_path.exists()

        settled = invoke(*run)
        assert settled["state"] == "reviewed" and settled["council"]["id"] == council["id"]
        assert memo["review_evidence"]["sha256"] == settled["council"]["evidence_sha256"]
        assert invoke(*transition, "worker", "--once") is None
        worktree = invoke("worktree", "show", assignment)
        assert worktree["reviews"] == [] and worktree["prepared"] == []
        cancelled = invoke(*transition, "cancel", future["id"])
        assert cancelled["state"] == "cancelled"
        assert invoke(*transition, "cancel", future["id"]) == cancelled

        stale = invoke(*transition, "show", stale_job["id"])
        assert stale["id"] == stale_job["id"] and stale["state"] == "candidate_stale"
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        binding = {"assignment": assignment, "common": str(origin / ".git"), "path": str(checkout),
                   "base": base, "owned_paths": ["left.txt"]}
        progress = worktree_progress(journal, [binding])[assignment]
        assert progress["handoff"] == {"id": stale_job["id"], "due_utc": None, "state": "candidate_stale"}
        assert f"Handoff {stale_job['id'][:8]} · candidate stale" in _summary({"worktree": {**binding, **progress}})
        assert not script.failures and len(script.requests) == 2 and counter.read_text() == "checked\n"
        assert (fixture.snapshot(origin), fixture.git_state(origin)) == baseline

        recurring_head = commit("candidate\n", "Recurring candidate")
        due = int(time.time()) - 5
        schedule_cmd = (*transition, "schedule")
        created = invoke(*schedule_cmd, "create", assignment, "--base", base, "--head", recurring_head,
                         "--at", format_due(due), "--every", "600")
        assert created["next_occurrences"][0] == format_due(due)
        previous_jobs = invoke(*transition, "list")
        with daemon(cut="schedule.delivered") as process:
            stdout, stderr = process.communicate(timeout=45)
            assert process.returncode == -signal.SIGKILL, (stdout + stderr).decode(errors="replace")
        assert invoke(*schedule_cmd, "show", created["id"]) == created
        assert invoke(*transition, "list") == previous_jobs
        assert len(script.requests) == 2 and counter.read_text() == "checked\n"

        with daemon() as process:
            status = asyncio.run(observed(client, process, created["id"], key="schedule_id"))
            last = status["worktree_handoffs"]["last"]
            assert last["state"] == "reviewed"
            condition = invoke(*schedule_cmd, "show", created["id"])
            assert condition["last_handoff"] == last["id"] and condition["next_due_utc"] == due + 600
            occurrence = invoke(*transition, "show", last["id"])
            assert occurrence["due_utc"] == due and occurrence["schedule_revision"] == 1
            observed_tree = invoke("worktree", "show", assignment)
            retirement = ("worktree", "retire", assignment, "--at", str(observed_tree["through_seq"]),
                          "--head", recurring_head)
            invoke(*retirement, status=2)
            assert checkout.exists()
            if hasattr(socket, "SO_PEERCRED"):
                from tests.integration.test_companion_socket import local_host, ready_socket

                async def companion_pause():
                    # A companion launched from the linked checkout resolves the
                    # same Git common directory as the daemon in the primary checkout.
                    endpoint = Path(ipc_dir) / "view.sock"
                    launcher = str(Path(sys.executable).with_name("wairu"))
                    with local_host(checkout, tmp_path / "home", endpoint, command=(launcher, "host")) as listener:
                        async with ready_socket(listener, endpoint, checkout) as observer:
                            selected = {"kind": "worktree", "schedule": created["id"]}
                            [listed] = (await observer.schedule_view("list", kind="worktree"))["schedules"]
                            assert listed == await observer.schedule_view("show", **selected)
                            assert listed["last_occurrence"]["id"] == occurrence["id"]
                            assert listed["last_occurrence"]["claimed"] and listed["last_occurrence"]["receipt"] == "handoff.reviewed"
                            change = await observer.schedule_view("change", **selected, revision=1,
                                                                  action="pause", command_id=uuid4().hex)
                            assert change["schedule"]["state"] == "paused"
                asyncio.run(companion_pause())
                paused = invoke(*schedule_cmd, "show", created["id"])
            else:
                paused = invoke(*schedule_cmd, "pause", created["id"], "--revision", "1")
            assert paused["state"] == "paused"
            history = invoke(*schedule_cmd, "history", created["id"])
            assert [event["kind"] for event in history] == ["schedule.opened", "schedule.delivered", "schedule.pause"]
            assert asyncio.run(client.stop())
            stdout, stderr = process.communicate(timeout=15)
            assert process.returncode == 0, (stdout + stderr).decode(errors="replace")
        assert len(invoke(*transition, "list")) == len(previous_jobs) + 1
        retired = invoke(*retirement)
        assert retired["state"] == "retired" and not checkout.exists()
        assert retired["verifications"] == observed_tree["verifications"]
        assert invoke(*transition, "show", last["id"]) == occurrence
        invoke(*schedule_cmd, "resume", created["id"], "--revision", str(paused["revision"]), status=2)
        assert invoke(*schedule_cmd, "show", created["id"]) == paused
        assert not script.failures and len(script.requests) == 4 and counter.read_text() == "checked\nchecked\n"
        assert (fixture.snapshot(origin), fixture.git_state(origin)) == baseline
