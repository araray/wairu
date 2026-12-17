"""Exercise detached processes and their durable status across clients."""

import asyncio
import base64
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest

from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import (
    PAGE_BYTES,
    RETAIN_BYTES,
    JobCursorError,
    JobError,
    ProcessJobs,
    recorded_job_id,
    wait_for_jobs,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")

ACTIVE = {"queued", "running", "stopping"}
PYTHON = sys.executable


def until(probe, *, seconds=15):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := probe():
            return result
        time.sleep(0.025)
    pytest.fail("Local job did not reach the expected state")


def settled(jobs, job_id):
    def terminal():
        row = jobs.inspect(job_id)
        return row if row["state"] not in ACTIVE else None

    return until(terminal)


def test_foreground_observation_checks_scope_without_claiming_a_lease(tmp_path, monkeypatch):
    from wairu.cli.turn_watch import watch_turn

    journal = SessionJournal(tmp_path / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owner")
    turn = "d" * 32
    job = recorded_job_id(turn, 0, "verify")
    steps = ("turn.opened", "attempt.started", "attempt.settled", "effect.started")
    bodies = ({}, {"step": 0}, {"step": 0, "calls": [{"id": "verify", "name": "run_command"}]},
              {"step": 0, "call_id": "verify", "proof": {"foreground_job": job}})
    for tail, (kind, body) in enumerate(zip(steps, bodies, strict=True)):
        journal.append(stream=turn, workspace=str(tmp_path), parent="owner", category="coding", expected_tail=tail,
                       command=kind, kind=kind, body=body)
    row = jobs.start(["/bin/sh", "-c", "printf out; printf err >&2; while [ ! -f release ]; do sleep .05; done"],
                     job_id=job, foreground_turn=turn, timeout_seconds=20)

    def lease(*args):
        pytest.fail("A watcher may only observe a supervisor lease")

    try:
        assert row["job_id"] == job
        with monkeypatch.context() as patch:
            patch.setattr(ProcessJobs, "worker_lease", lease)

            def observed_bytes():
                observation = jobs.observe_foreground(job, turn)
                return observation if observation["stdout_bytes"] == observation["stderr_bytes"] == 3 else None

            observation = until(observed_bytes)
            assert (observation["job_state"], observation["attachment"], observation["output_basis"]) == (
                "running", "foreground", "retained",
            )
            if sys.platform == "linux":
                live = until(lambda: jobs.observe_foreground(job, turn).get("process_sample"))
                assert live["basis"] == "linux_proc_session"
            frames = []
            watch_turn(journal, str(tmp_path), turn, frames.append, after=len(steps), once=True)
            checkpoint, state = frames
            [pending] = checkpoint["pending"]
            assert checkpoint["coordinator_active"] is False and state["state"] == "idle"
            assert pending["job_state"] == "running" and pending["stdout_bytes"] == 3 and pending["job_id"] == job
            if sys.platform == "linux":
                assert pending["process_sample"]["at_ms"] >= live["at_ms"]
            with pytest.raises(JobError, match="does not belong"):
                jobs.observe_foreground(job, "e" * 32)
            with pytest.raises(JobError, match="Unknown local job"):
                ProcessJobs(journal, tmp_path, "other owner").observe_foreground(job, turn)
            with pytest.raises(JobError, match="requires the conversation owner"):
                ProcessJobs(journal, tmp_path).observe_foreground(job, turn)
        if sys.platform == "linux":
            # Detaching the recorded tool's wait leaves the same supervisor sampling.
            jobs.detach(job)

            def after_detach():
                state = jobs.observe_foreground(job, turn)
                sample = state.get("process_sample", {})
                return state if sample.get("at_ms", 0) > live["at_ms"] else None

            assert until(after_detach)["attachment"] == "detached"
            assert "process_sample" in jobs.inspect(job, include_sample=True)
            assert "process_sample" not in jobs.inspect(job)
            assert "process_sample" not in jobs.read(job, "stdout", 0, 128)[0]["job"]
    finally:
        (tmp_path / "release").touch()
    assert settled(jobs, job)["returncode"] == 0
    assert "process_sample" not in jobs.inspect(job, include_sample=True)


@pytest.mark.parametrize("classic", [False, True], ids=["avui", "classic"])
def test_local_chat_runs_and_reattaches_shells_without_a_model(tmp_path, monkeypatch, classic):
    if not classic:
        pytest.importorskip("avui")
    entry = Path(PYTHON).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    env, _ = fixture.configure("wairu", tmp_path, "http://127.0.0.1:1")
    env.update(TERM="xterm-256color", WAIRU_OPERATOR_TEST="local operator", SHELL="/bin/sh", PS1="WairuShell$ ")
    profile = tmp_path / "wairu.toml"
    profile.write_text(profile.read_text().replace(f'api_key="{fixture.KEY}"\n', ""))
    (tmp_path / "child").mkdir()
    release = tmp_path / "release"
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owner")
    command = (
        "printf 'stdout: %s\\n' \"$WAIRU_OPERATOR_TEST\" | tr 'a-z' 'A-Z'; "
        "printf 'stderr: command started\\n' >&2; "
        "while [ ! -f release ]; do sleep 0.05; done; exit 7"
    )
    launch = [str(entry), "--config", str(profile), "run", "--session", "owner"]
    if classic:
        launch.append("--no-tui")
    prompt = b"wairu [owner]>" if classic else b"Enter sends"
    with Peer(launch, env, tmp_path, 40, tmp_path / "shell.log") as peer:
        peer.terminal(prompt)
        try:
            peer.send((("/shell " if classic else "!") + command + "\r").encode())
            if classic:
                peer.terminal(b"Started shell job")
            else:
                peer.terminal(b"STDOUT: LOCAL OPERATOR")
                peer.send(b"\x1b[C")
                peer.terminal(b"stderr: command started")
            job_id = until(jobs.list)[0]["id"]
            until(lambda: jobs.inspect(job_id)["state"] == "running")
        finally:
            release.touch()
        assert settled(jobs, job_id)["returncode"] == 7
        if classic:
            peer.send(f"/jobs read {job_id} stderr\r".encode())
            peer.terminal(b"exit 7")
            peer.terminal(b"stderr: command started")
        else:
            peer.terminal(b"exit 7")
            peer.send(b"\x1b")
            peer.terminal(prompt)

        peer.send(b"!\r" if classic else b"/shell\r")
        terminal_id = None
        try:
            peer.terminal(b"WairuShell$ ")
            terminal_id = next(row["id"] for row in jobs.list() if row.get("terminal") == "pty")
            peer.send(b"cd child; export WAIRU_PTY_STATE=saved; printf 'state=%s\\n' \"$WAIRU_PTY_STATE\"\r")
            peer.terminal(b"state=saved")
            peer.send(b"\x1d")
            peer.terminal(prompt if classic else b"Returned to chat")
            assert jobs.inspect(terminal_id)["state"] == "running"
            peer.send(f"/jobs attach {terminal_id}\r".encode())
            peer.terminal(b"disconnects from this job")
            peer.send(b"printf 'continued=%s:%s\\n' \"$WAIRU_PTY_STATE\" \"${PWD##*/}\"; exit 9\r")
            peer.terminal(b"continued=saved:child")
            peer.terminal(prompt if classic else b"Returned to chat")
            assert settled(jobs, terminal_id)["returncode"] == 9
        finally:
            if terminal_id and jobs.inspect(terminal_id)["state"] in ACTIVE:
                jobs.stop(terminal_id)
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    assert jobs.read(job_id, "stdout", 0, 4096)[1] == b"STDOUT: LOCAL OPERATOR\n"
    assert jobs.read(job_id, "stderr", 0, 4096)[1] == b"stderr: command started\n"


def test_cli_detaches_and_reads_both_streams_through_new_processes(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    jobs = ProcessJobs(journal, workspace)
    command = [str(Path(PYTHON).with_name("wairu")), "jobs"]
    env = {**os.environ, "HOME": str(home), "OPENAI_API_KEY": "fixture-operator-owned"}

    def cli(*arguments):
        result = subprocess.run([*command, *arguments], cwd=workspace, env=env, capture_output=True,
                                text=True, timeout=15, check=True)
        return json.loads(result.stdout)

    code = (
        "import os,time\nfrom pathlib import Path\n"
        "assert os.getenv('OPENAI_API_KEY') == 'fixture-operator-owned'\n"
        "os.write(1, b'one'); os.write(2, b'warning');\n"
        "while not Path('release').exists(): time.sleep(.03)\n"
        "os.write(1, '😀two'.encode()); raise SystemExit(7)\n"
    )
    admit = cli("start", "--session", "conversation", "--label", "Fixture build", "--", PYTHON, "-c", code)
    job_id = admit["job_id"]
    try:
        first = cli("read", job_id, "--wait", "5")
        assert first["text"] == "one" and first["next_offset"] == 3
        assert first["job"]["state"] == "running"
        waiting = cli("wait", job_id, "--wait", "0")
        assert waiting["timed_out"] and waiting["jobs"][0]["id"] == job_id
        with pytest.raises(JobError, match="in this scope"):
            ProcessJobs(journal, workspace, "different-conversation").read(job_id, "stdout", 0, 1)
        with pytest.raises(JobError, match="in this scope"):
            ProcessJobs(journal, tmp_path).stop(job_id)
    finally:
        (workspace / "release").touch()
    assert settled(jobs, job_id)["returncode"] == 7
    second = cli("read", job_id, "--offset", str(first["next_offset"]), "--limit", "2", "--base64")
    third = cli("read", job_id, "--offset", str(second["next_offset"]), "--base64")
    assert base64.b64decode(second["base64"]) + base64.b64decode(third["base64"]) == "😀two".encode()
    assert cli("read", job_id, "--stream", "stderr")["text"] == "warning"
    assert cli("stop", job_id)["returncode"] == 7
    [completion] = cli("completions", "--session", "conversation", "--after", "0")["records"]
    assert (completion["id"], completion["sequence"], completion["returncode"]) == (job_id, 1, 7)


def test_cli_terminal_input_resize_and_reattach_preserve_the_process(tmp_path):
    import fcntl
    import select
    import stat
    import struct
    import termios
    from contextlib import contextmanager

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / ("home-with-a-long-journal-path-" * 4 if sys.platform == "linux" else "home")
    home.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    jobs = ProcessJobs(journal, workspace, "conversation")
    command = [str(Path(PYTHON).with_name("wairu")), "jobs"]
    options = {"cwd": workspace, "env": {
        **os.environ, "HOME": str(home), "XDG_DATA_HOME": str(home / ".local/share"),
    }}

    def cli(*arguments, data=None):
        return subprocess.run([*command, *arguments], **options, input=data, capture_output=True, timeout=15)

    def read_until(master, marker):
        output = bytearray()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if select.select([master], [], [], 0.1)[0]:
                output.extend(os.read(master, 4096))
                if marker in output:
                    return bytes(output)
        pytest.fail(f"Terminal did not produce {marker!r}. Received {bytes(output)!r}")

    code = (
        "import os,signal,sys,termios\n"
        "assert os.isatty(0) and os.isatty(1) and os.isatty(2)\n"
        "assert os.tcgetpgrp(0) == os.getpgrp()\n"
        "flags=termios.tcgetattr(0); flags[3] &= ~termios.ECHO; termios.tcsetattr(0,termios.TCSANOW,flags)\n"
        "def resized(*_):\n"
        " size=os.get_terminal_size(0); os.write(1, f'resized {size.lines}x{size.columns}\\n'.encode())\n"
        "signal.signal(signal.SIGWINCH,resized)\n"
        "print('ready', flush=True)\n"
        "for i in range(3):\n"
        " line=input(); size=os.get_terminal_size(0)\n"
        " assert line == ('fixture', 'first', 'second')[i]\n"
        " print(f'answer-{i} {size.lines}x{size.columns}',file=sys.stderr,flush=True)\n"
        "raise SystemExit(7)\n"
    )
    start = cli("start", "--pty", "--session", "conversation", "--timeout", "45", "--", PYTHON, "-c", code)
    start.check_returncode()
    admission = json.loads(start.stdout)
    assert admission["terminal"] == "pty"
    job_id = admission["job_id"]

    @contextmanager
    def attach(rows, columns, offset=0):
        master, slave = os.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
        settings = termios.tcgetattr(slave)
        with subprocess.Popen(
            [*command, "attach", job_id, "--offset", str(offset), "--session", "conversation"],
            **options, stdin=slave, stdout=slave, stderr=slave,
        ) as process:
            try:
                yield master
                assert process.wait(timeout=10) == 0
                assert termios.tcgetattr(slave) == settings
            finally:
                if process.poll() is None:
                    process.kill()
                os.close(master)
                os.close(slave)

    try:
        until(lambda: b"ready" in jobs.read(job_id, "stdout", 0, 200)[1])
        if sys.platform == "linux":
            directory = jobs.journal.path.parent / "terminals"
            [endpoint] = list(directory.iterdir())
            assert len(os.fsencode(endpoint)) > 107 and stat.S_ISSOCK(endpoint.stat().st_mode)
            assert stat.S_IMODE(endpoint.stat().st_mode) == 0o600
            assert stat.S_IMODE(directory.stat().st_mode) == 0o700
            sample = until(lambda: jobs.inspect(job_id, include_sample=True).get("process_sample"))
            assert sample["states"].get("sleeping") and sample["basis"] == "linux_proc_session"
            shown = cli("show", job_id)
            shown.check_returncode()
            assert json.loads(shown.stdout)["process_sample"]["at_ms"] >= sample["at_ms"]
        wrong_owner = cli("send", job_id, "--session", "other", data=b"unwanted\n")
        assert wrong_owner.returncode == 1 and b"in this scope" in wrong_owner.stderr
        with pytest.raises(JobError, match="in this scope"):
            ProcessJobs(journal, tmp_path).inspect(job_id)
        cli("resize", job_id, "29", "98").check_returncode()
        sent = cli("send", job_id, data=b"fixture\n")
        sent.check_returncode()
        assert json.loads(sent.stdout)["sent_bytes"] == 8
        until(lambda: b"answer-0 29x98" in jobs.read(job_id, "stdout", 0, 200)[1])
        with attach(33, 93) as terminal:
            read_until(terminal, b"answer-0 29x98")
            os.write(terminal, b"first\n")
            read_until(terminal, b"answer-1 33x93")
            os.write(terminal, b"\x1d")
        live = jobs.inspect(job_id)
        assert live["state"] == "running"
        with attach(34, 94, offset=live["stdout_bytes"]) as terminal:
            initial = read_until(terminal, b"resized 34x94")
            assert b"answer-1" not in initial
            fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 37, 103, 0, 0))
            read_until(terminal, b"resized 37x103")
            os.write(terminal, b"second\n")
            read_until(terminal, b"answer-2 37x103")
        assert settled(jobs, job_id)["returncode"] == 7
        if sys.platform == "linux":
            assert not endpoint.exists()
        page, data = jobs.read(job_id, "stdout", 0, 200)
        assert page["job"]["terminal"] == "pty"
        assert [line for line in data.split(b"\r\n") if not line.startswith(b"resized ")] == [
            b"ready", b"answer-0 29x98", b"answer-1 33x93", b"answer-2 37x103", b"",
        ]
        assert jobs.read(job_id, "stderr", 0, 200)[1] == b""
        assert cli("send", job_id, data=b"late").returncode == 1
        [completed] = jobs.completions(0)["records"]
        assert completed["returncode"] == 7
    finally:
        if jobs.inspect(job_id)["state"] in ACTIVE:
            jobs.stop(job_id)
            settled(jobs, job_id)


def test_stop_terminal_targets_its_foreground_group_and_leaves_a_sibling(tmp_path):
    import fcntl

    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    foreground = (
        "import fcntl,signal,time\nfrom pathlib import Path\n"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        "lock=open('foreground.lock','w'); fcntl.flock(lock,fcntl.LOCK_EX)\n"
        "Path('ready').touch(); time.sleep(60)\n"
    )
    leader = (
        "import os,signal,subprocess,sys\nfrom pathlib import Path\n"
        f"child=subprocess.Popen([sys.executable,'-c',{foreground!r}],process_group=0)\n"
        "os.tcsetpgrp(0,child.pid); Path('foreground').touch(); child.wait()\n"
    )
    terminal = jobs.start([PYTHON, "-c", leader], timeout_seconds=30, terminal=True)["job_id"]
    sibling = jobs.start([PYTHON, "-c", "print('sibling',flush=True); input()"],
                         timeout_seconds=30, terminal=True)["job_id"]
    try:
        until(lambda: (tmp_path / "ready").exists() and (tmp_path / "foreground").exists())
        jobs.stop(terminal)
        assert settled(jobs, terminal)["state"] == "cancelled"
        assert jobs.inspect(sibling)["state"] == "running"
        with (tmp_path / "foreground.lock").open() as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        for job_id in (terminal, sibling):
            jobs.stop(job_id)
            settled(jobs, job_id)


def test_terminal_timeout_commits_one_completion(tmp_path):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    job_id = jobs.start([PYTHON, "-c", "print('waiting', flush=True); input()"],
                        timeout_seconds=1, terminal=True)["job_id"]
    result = settled(jobs, job_id)
    assert result["state"] == "timed_out" and result["returncode"] is None
    assert jobs.read(job_id, "stdout", 0, 100)[1] == b"waiting\r\n"
    [completion] = jobs.completions(0)["records"]
    assert completion["id"] == job_id and completion["state"] == "timed_out"


def test_retains_exact_tail_and_reports_gap_after_large_output(tmp_path):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    code = "import os; os.write(1,b'A'*600000+b'TAIL'); os.write(2,b'retained')"
    job_id = jobs.start([PYTHON, "-c", code])["job_id"]
    result = settled(jobs, job_id)
    assert result["state"] == "exited" and result["stdout_bytes"] == 600004
    page, data = jobs.read(job_id, "stdout", 0, PAGE_BYTES)
    assert page["offset"] == result["stdout_bytes"] - RETAIN_BYTES
    assert page["gap"] == [0, page["offset"]] and data == b"A" * PAGE_BYTES
    page, data = jobs.read(job_id, "stdout", result["stdout_bytes"] - 4, 10)
    assert page["gap"] is None and data == b"TAIL"
    assert jobs.read(job_id, "stderr", 0, 10)[1] == b"retained"


def test_supervisor_drains_verbose_dual_streams_with_a_small_runtime(tmp_path):
    subprocess.run([
        PYTHON, "-c",
        "import sys; import wairu.sessions.job_worker; assert 'llmcore' not in sys.modules",
    ], check=True, timeout=10)
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    code = "import os\nfor i in range(128):\n os.write(1, b'a'*65536); os.write(2, b'e'*65536)"
    job_id = jobs.start([PYTHON, "-c", code], timeout_seconds=8)["job_id"]
    row = settled(jobs, job_id)
    assert row["state"] == "exited" and row["returncode"] == 0
    for stream, byte in (("stdout", b"a"), ("stderr", b"e")):
        assert row[f"{stream}_bytes"] == 8 * 1024 * 1024
        page, data = jobs.read(job_id, stream, 0, PAGE_BYTES)
        assert page["offset"] == row[f"{stream}_bytes"] - RETAIN_BYTES
        assert data == byte * PAGE_BYTES


def test_stop_kills_ordinary_descendants_and_leaves_sibling_running(tmp_path):
    import fcntl

    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    grandchild = (
        "import fcntl,signal,time\nfrom pathlib import Path\n"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        "lock=open('descendant.lock','w'); fcntl.flock(lock,fcntl.LOCK_EX)\n"
        "Path('ready').touch(); time.sleep(60)\n"
    )
    parent = f"import subprocess,sys; subprocess.run([sys.executable,'-c',{grandchild!r}])"
    child = jobs.start([PYTHON, "-c", parent])["job_id"]
    sibling = jobs.start([PYTHON, "-c", "import time; time.sleep(60)"])["job_id"]
    try:
        until((tmp_path / "ready").exists)
        assert jobs.stop(child)["state"] == "stopping"
        assert jobs.stop(child)["state"] in {"stopping", "cancelled"}
        assert settled(jobs, child)["state"] == "cancelled"
        assert jobs.inspect(sibling)["state"] in {"queued", "running"}
        with (tmp_path / "descendant.lock").open() as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        for job_id in (child, sibling):
            jobs.stop(job_id)
            settled(jobs, job_id)


def test_loss_of_supervisor_reports_unknown_without_signalling_a_pid(tmp_path):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    code = (
        "import os,time\nfrom pathlib import Path\n"
        "Path('pids').write_text(f'{os.getppid()} {os.getpid()}')\n"
        "time.sleep(60)\n"
    )
    job = jobs.start([PYTHON, "-c", code])["job_id"]
    pid_file = tmp_path / "pids"
    pids = until(lambda: pid_file.read_text().split() if pid_file.exists() else None)
    supervisor, child = map(int, pids)
    try:
        if sys.platform == "linux":
            until(lambda: jobs.inspect(job, include_sample=True).get("process_sample"))
        os.kill(supervisor, signal.SIGKILL)
        row = settled(jobs, job)
        assert row["state"] == "unknown" and row["returncode"] is None and row["finished"] is None
        assert "resource_usage" not in row
        assert "process_sample" not in jobs.inspect(job, include_sample=True)
        assert jobs.stop(job)["state"] == "unknown"
        os.kill(child, 0)
    finally:
        with suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def test_timed_out_and_failed_to_spawn_have_distinct_results(tmp_path):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    slow = jobs.start([PYTHON, "-c", "import time; time.sleep(60)"], timeout_seconds=1)["job_id"]
    missing = jobs.start([str(tmp_path / "missing-executable")])["job_id"]
    timed_out, failed = settled(jobs, slow), settled(jobs, missing)
    assert timed_out["state"] == "timed_out"
    assert failed["state"] == "failed" and "resource_usage" not in failed
    if sys.platform == "linux":
        assert timed_out["resource_usage"]["basis"] == "waited_children"


def test_older_job_schema_remains_readable_when_resource_usage_is_added(tmp_path):
    import sqlite3

    if sys.platform != "linux" or sqlite3.sqlite_version_info < (3, 35):
        pytest.skip("Requires Linux resource accounting and SQLite DROP COLUMN")
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    old = jobs.start([PYTHON, "-c", "pass"])["job_id"]
    assert settled(jobs, old)["state"] == "exited"
    with jobs._db(write=True) as database:
        database.execute("ALTER TABLE local_jobs DROP COLUMN resource_usage")
        database.execute("ALTER TABLE local_jobs DROP COLUMN process_sample")
    assert "resource_usage" not in jobs.inspect(old)
    assert "process_sample" not in jobs.inspect(old, include_sample=True)
    new = jobs.start([PYTHON, "-c", "pass"])["job_id"]
    usage = settled(jobs, new)["resource_usage"]
    assert "resource_usage" not in jobs.inspect(old)
    assert [row.get("resource_usage") for row in jobs.completions(0)["records"]] == [None, usage]


async def test_wait_for_named_jobs_and_page_committed_outcomes(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    jobs = ProcessJobs(journal, tmp_path, "owner")
    other = ProcessJobs(journal, tmp_path, "other")
    assert jobs.completions() == {"records": [], "next_after": 0, "through": 0, "has_more": False}
    assert not jobs.journal.path.exists()
    command = "import time; from pathlib import Path\nwhile not Path('release').exists(): time.sleep(.03)"
    slow = (await asyncio.to_thread(jobs.start, [PYTHON, "-c", command]))["job_id"]
    foreign = (await asyncio.to_thread(other.start, [PYTHON, "-c", "raise SystemExit(4)"]))["job_id"]
    fast = (await asyncio.to_thread(jobs.start, [PYTHON, "-c", "raise SystemExit(7)"]))["job_id"]
    try:
        first = await wait_for_jobs(jobs, [slow, fast], 8, mode="any")
        assert not first["timed_out"] and [row["id"] for row in first["jobs"]] == [slow, fast]
        assert first["jobs"][1]["returncode"] == 7
        assert (await wait_for_jobs(jobs, [slow, fast], 0.05))["timed_out"]
        observed_exit = await wait_for_jobs(jobs, [slow, fast], 8, mode="any", steering_pending=lambda: True)
        assert not observed_exit["timed_out"] and "interrupted" not in observed_exit
        assert observed_exit["jobs"][1]["returncode"] == 7
        interrupted = await wait_for_jobs(jobs, [slow, fast], 8, steering_pending=lambda: True)
        assert interrupted["interrupted"] == "steering" and not interrupted["timed_out"]
        assert interrupted["jobs"][0]["state"] in ACTIVE
        with pytest.raises(JobError, match="in this scope"):
            await wait_for_jobs(jobs, [fast, foreign], 0)
        await asyncio.to_thread(settled, other, foreign)
    finally:
        await asyncio.to_thread((tmp_path / "release").touch)
    final = await wait_for_jobs(jobs, [slow, fast], 8)
    assert not final["timed_out"] and [row["returncode"] for row in final["jobs"]] == [0, 7]
    page = await asyncio.to_thread(jobs.completions, 0, 1)
    assert page["has_more"] and [(row["id"], row["sequence"]) for row in page["records"]] == [(fast, 1)]
    page = await asyncio.to_thread(jobs.completions, page["next_after"])
    assert not page["has_more"] and [(row["id"], row["sequence"]) for row in page["records"]] == [(slow, 2)]
    assert (await asyncio.to_thread(other.completions, 0))["through"] == 1
    with pytest.raises(JobCursorError):
        await asyncio.to_thread(other.completions, 2)


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("supervised_shell", [False, True], ids=["plain-shell", "supervised-shell"])
def test_headless_coding_waits_for_two_jobs_it_started(plan_host, supervised_shell):
    workspace, _, model, transport, command, env = plan_host
    profile = Path(command[-1])
    settings = profile.read_text().replace(f'api_key="{transport.KEY}"', 'api_key_env_var="FIXTURE_GATEWAY_TOKEN"')
    profile.write_text(settings + "\n[wairu.plugins.jobs]\nenabled=true\n" + (
        "foreground=true\n" if supervised_shell else ""
    ))
    env.update(
        FIXTURE_GATEWAY_TOKEN=transport.KEY, OPENAI_API_KEY="fixture-other-provider-key",
        LLMCORE_PROVIDERS__ALTERNATE__API_KEY="fixture-config-override",
        FIXTURE_BUILD_FLAG="present",
    )
    verify = (
        "import os\n"
        "assert all(name not in os.environ for name in "
        "('FIXTURE_GATEWAY_TOKEN', 'OPENAI_API_KEY', 'LLMCORE_PROVIDERS__ALTERNATE__API_KEY'))\n"
        "assert os.getenv('FIXTURE_BUILD_FLAG') == 'present'\n"
        "print('build environment verified')\n"
    )
    admissions = []

    def answer(body):
        messages = body["messages"]
        if exchange := transport.native_feedback(messages, "wait"):
            result = json.loads(exchange[1][1])
            assert not result["timed_out"]
            assert [row["id"] for row in result["jobs"]] == [job["job_id"] for job in admissions]
            assert [row["returncode"] for row in result["jobs"]] == [0, 4]
            return "The first check passed and the second exited with code 4."
        if transport.native_feedback(messages, "first"):
            for wire in ("first", "second"):
                admissions.append(json.loads(transport.native_feedback(messages, wire)[1][1]))
            return "wait", "wait_jobs", {"job_ids": [job["job_id"] for job in admissions]}
        if exchange := transport.native_feedback(messages, "shell"):
            feedback = exchange[1][1]
            assert "Exit code: 0" in feedback and "build environment verified" in feedback
            return [
                (name, tool, {"argv": [PYTHON, "-c", verify + f"raise SystemExit({code})"], "label": name})
                for name, tool, code in (("first", "start_job", 0), ("second", "start_terminal", 4))
            ]
        return "shell", "run_command", {"command": shlex.join([PYTHON, "-c", verify])}

    model.answer = answer
    result = subprocess.run(
        [*command, "-p", "Run and wait for both checks.", "--engine", "lite", "--record-turn", "--output-format", "json",
         "--allowed-tools", "run_command,start_job,start_terminal,wait_jobs"],
        cwd=workspace, env=env, text=True, capture_output=True, timeout=55, check=True,
    )
    response = json.loads(result.stdout)
    assert response["response"] == "The first check passed and the second exited with code 4."
    assert [job["owner"] for job in admissions] == [f"headless-{response['turn_id']}"] * 2
    assert admissions[1]["terminal"] == "pty"


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
def test_headless_index_uses_the_session_config_layers(plan_host):
    pytest.importorskip("chromadb")
    pytest.importorskip("semantiscan.api")
    workspace, _, model, transport, command, env = plan_host
    (workspace / ".git").mkdir()
    (workspace / "empty").mkdir()
    prefs = workspace / ".config/wairu/config.toml"
    prefs.parent.mkdir(parents=True)
    prefs.write_text('[wairu.plugins.semantiscan]\ncollection="from-user-layer"\n')
    profile = Path(command[-1])
    profile.write_text(profile.read_text().replace(
        '[storage.vector]\ntype=""', '[storage.vector]\ntype="chromadb"',
    ) + "\n[wairu.plugins.jobs]\nenabled=true\n")
    admitted = []

    def answer(body):
        if feedback := transport.native_feedback(body["messages"], "index"):
            admitted.append(json.loads(feedback[1][1]))
            return "The background index was admitted."
        assert "start_code_index" in {row["function"]["name"] for row in body["tools"]}
        return "index", "start_code_index", {"target_path": "empty"}

    model.answer = answer
    result = subprocess.run(
        [*command, "-p", "Build the index in the background.", "--engine", "lite", "--record-turn",
         "--output-format", "json", "--allowed-tools", "start_code_index"],
        cwd=workspace, env=env, text=True, capture_output=True, timeout=55, check=True,
    )
    response = json.loads(result.stdout)
    [job] = admitted
    assert job["owner"] == f"headless-{response['turn_id']}"
    assert job["label"] == "Code index · from-user-layer"
    jobs = ProcessJobs(SessionJournal(workspace / ".local/share/wairu/journal"), workspace, job["owner"])
    assert settled(jobs, job["job_id"])["returncode"] == 0
    _, body = jobs.read(job["job_id"], "stdout", 0, 8000)
    assert json.loads(body.splitlines()[-1])["collection"] == "from-user-layer"


@pytest.mark.parametrize("plan_host", ["without-tool-hooks"], indirect=True)
@pytest.mark.parametrize("tool", ["start_code_index", "index_code"], ids=["background", "synchronous"])
def test_budgeted_turn_only_admits_keyword_index_builds(plan_host, tool):
    pytest.importorskip("semantiscan.retrieval.keyword_snapshot")
    workspace, _, model, transport, command, env = plan_host
    (workspace / ".git").mkdir()
    profile = Path(command[-1])
    profile.write_text(profile.read_text() + "\n[wairu.plugins.jobs]\nenabled=true\n")
    admitted = []

    def cli(*args):
        result = subprocess.run([*command, *args], cwd=workspace, env=env, text=True,
                                capture_output=True, timeout=55)
        assert result.returncode == 0, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]

    def answer(body):
        messages = body["messages"]
        if feedback := transport.native_feedback(messages, "local"):
            admitted.append(json.loads(feedback[1][1]))
            return "The local index build was admitted."
        if feedback := transport.native_feedback(messages, "paid"):
            assert "Set keyword_only=true" in feedback[1][1]
            return "local", tool, {"keyword_only": True}
        return "paid", tool, {}

    model.answer = answer
    response = cli("-p", "Build the index.", "--engine", "lite", "--record-turn", "--budget", budget,
                   "--output-format", "json", "--allowed-tools", tool)
    [result] = admitted
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    jobs = ProcessJobs(journal, workspace, f"headless-{response['turn_id']}")
    if tool == "start_code_index":
        job_id = result["job_id"]
        assert [row["id"] for row in jobs.list()] == [job_id]
        assert settled(jobs, job_id)["returncode"] == 0
        _, output = jobs.read(job_id, "stdout", 0, 8000)
        build = json.loads(output.splitlines()[-1])
    else:
        assert not jobs.list()
        build = result
    assert build["vector_index"] is False and build["chunks_embedded"] == 0 and build["chunks_stored"] >= 1
    charges = cli("budget", "show", budget, "--attempts")["attempts"]
    assert len(charges) == len(model.requests) == 3 and all(row["state"] == "settled" for row in charges)
