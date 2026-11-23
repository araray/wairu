"""Exercise detached processes and their durable status across clients."""

import asyncio
import base64
import json
import os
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


def test_cli_detaches_and_reads_both_streams_through_new_processes(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    journal = SessionJournal(home / ".local/share/wairu/journal")
    jobs = ProcessJobs(journal, workspace)
    command = [str(Path(PYTHON).with_name("wairu")), "jobs"]
    env = {**os.environ, "HOME": str(home)}

    def cli(*arguments):
        result = subprocess.run([*command, *arguments], cwd=workspace, env=env, capture_output=True,
                                text=True, timeout=15, check=True)
        return json.loads(result.stdout)

    code = (
        "import os,time\nfrom pathlib import Path\n"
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
        os.kill(supervisor, signal.SIGKILL)
        row = settled(jobs, job)
        assert row["state"] == "unknown" and row["returncode"] is None and row["finished"] is None
        assert jobs.stop(job)["state"] == "unknown"
        os.kill(child, 0)
    finally:
        with suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def test_timed_out_and_failed_to_spawn_have_distinct_results(tmp_path):
    jobs = ProcessJobs(SessionJournal(tmp_path / "journal"), tmp_path, "owner")
    slow = jobs.start([PYTHON, "-c", "import time; time.sleep(60)"], timeout_seconds=1)["job_id"]
    missing = jobs.start([str(tmp_path / "missing-executable")])["job_id"]
    assert settled(jobs, slow)["state"] == "timed_out"
    assert settled(jobs, missing)["state"] == "failed"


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
def test_headless_coding_waits_for_two_jobs_it_started(plan_host):
    workspace, _, model, transport, command, env = plan_host
    profile = Path(command[-1])
    profile.write_text(profile.read_text() + "\n[wairu.plugins.jobs]\nenabled=true\n")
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
        return [
            (name, "start_job", {"argv": [PYTHON, "-c", f"raise SystemExit({code})"], "label": name})
            for name, code in (("first", 0), ("second", 4))
        ]

    model.answer = answer
    result = subprocess.run(
        [*command, "-p", "Run and wait for both checks.", "--engine", "lite", "--record-turn", "--output-format", "json",
         "--allowed-tools", "start_job,wait_jobs"],
        cwd=workspace, env=env, text=True, capture_output=True, timeout=55, check=True,
    )
    response = json.loads(result.stdout)
    assert response["response"] == "The first check passed and the second exited with code 4."
    assert [job["owner"] for job in admissions] == [f"headless-{response['turn_id']}"] * 2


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
