"""Exercise Windows jobs across CLI, supervisor and command processes."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import time
import unittest
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from wairu.host.job_access import LocalJobAccess
from wairu.plugins.builtin.jobs import ProcessJobsPlugin
from wairu.sessions.foreground_jobs import ForegroundCommand
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, JobError, JobNotFound, ProcessJobs


def until(probe, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := probe():
            return result
        time.sleep(0.025)
    raise AssertionError("The Windows job did not reach the expected checkpoint")


@unittest.skipUnless(sys.platform == "win32", "requires a Windows job supervisor")
class TestWindowsProcessJobs(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=os.environ.get("WAIRU_WINDOWS_TEST_ROOT"))
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "data"
        self.journal = SessionJournal(self.data / "wairu" / "journal")
        self.jobs = ProcessJobs(self.journal, self.root, "owner")

    def cli(self, *args):
        entry = "from wairu.cli.main import next_main; next_main()"
        return subprocess.run(
            [sys.executable, "-B", "-P", "-c", entry, "jobs", *args],
            cwd=self.root, env={**os.environ, "XDG_DATA_HOME": str(self.data), "NO_COLOR": "1"},
            capture_output=True, text=True, timeout=30, check=False,
        )

    def settled(self, job):
        def terminal():
            row = self.jobs.inspect(job)
            return row if row["state"] not in ACTIVE_JOB_STATES else None

        result = until(terminal)
        until(lambda: not self.jobs._alive(job))
        return result

    def test_cli_recovers_output_after_the_start_process_exits(self):
        script = """
import sys
import time
from pathlib import Path

sys.stdout.buffer.write(b'out\\n')
sys.stdout.flush()
sys.stderr.buffer.write(b'err\\n')
sys.stderr.flush()
while not Path('release').exists():
    time.sleep(.025)
sys.exit(7)
"""
        result = self.cli("start", "--session", "owner", "--timeout", "25", "--", sys.executable, "-B", "-c", script)
        self.assertEqual(result.returncode, 0, result.stderr)
        job = json.loads(result.stdout)["job_id"]
        try:
            stdout = self.cli("read", job, "--session", "owner", "--base64", "--wait", "10")
            self.assertEqual(stdout.returncode, 0, stdout.stderr)
            page = json.loads(stdout.stdout)
            self.assertEqual(base64.b64decode(page["base64"]), b"out\n")
            self.assertEqual(page["next_offset"], 4)
            self.assertEqual(self.jobs.read(job, "stderr", 0, 32)[1], b"err\n")
            with self.assertRaises(JobNotFound):
                ProcessJobs(self.journal, self.root, "different-owner").inspect(job)
        finally:
            (self.root / "release").touch()
            state = self.settled(job)
        self.assertEqual((state["state"], state["returncode"]), ("exited", 7))
        [record] = self.jobs.completions(0)["records"]
        self.assertEqual((record["id"], record["returncode"]), (job, 7))

    def test_stop_kills_the_owned_tree_without_stopping_the_sibling(self):
        import _winapi

        child = "import os,time; from pathlib import Path; Path('child.pid').write_text(str(os.getpid())); time.sleep(30)"
        command = (
            "import os,subprocess,sys; from pathlib import Path; "
            "Path('command.pid').write_text(str(os.getpid())); "
            f"subprocess.call([sys.executable, '-B', '-c', {child!r}])"
        )
        sibling = self.jobs.start([sys.executable, "-B", "-c", "import time; time.sleep(30)"], timeout_seconds=25)["job_id"]
        handles = []
        job = None
        try:
            job = self.jobs.start([sys.executable, "-B", "-c", command], timeout_seconds=25)["job_id"]
            for name in ("command", "child"):
                marker = self.root / f"{name}.pid"
                pid = int(until(lambda path=marker: path.read_text() if path.is_file() else None))
                handles.append(_winapi.OpenProcess(_winapi.SYNCHRONIZE | 1, False, pid))
            until(lambda: self.jobs.inspect(sibling)["state"] == "running")
            self.jobs.stop(job)
            self.assertEqual(self.settled(job)["state"], "cancelled")
            self.assertEqual(self.jobs.inspect(sibling)["state"], "running")
            self.assertEqual([_winapi.WaitForSingleObject(handle, 1000) for handle in handles], [0, 0])
        finally:
            for handle in handles:
                if _winapi.WaitForSingleObject(handle, 0) != 0:
                    with suppress(OSError):
                        _winapi.TerminateProcess(handle, 1)
                _winapi.CloseHandle(handle)
            for identifier in (job, sibling):
                if identifier:
                    self.jobs.stop(identifier)
                    self.settled(identifier)

    def test_operator_and_recorded_shells_preserve_the_approved_windows_command(self):
        command = 'echo "left & right" & exit /b 7'
        operator = asyncio.run(LocalJobAccess(self.jobs).start_shell(command, {}))
        self.assertEqual(self.settled(operator["job_id"])["returncode"], 7)
        self.assertIn(b'"left & right"', self.jobs.read(operator["job_id"], "stdout", 0, 160)[1])
        job, turn = "a" * 32, "b" * 32

        async def run_foreground():
            runner = ForegroundCommand(self.jobs, job, turn, 100, env=None)
            await runner.launch(command, 20)
            return await runner.collect()

        response = asyncio.run(run_foreground())
        self.assertEqual(response["returncode"], 7)
        self.assertIn('"left & right"', response["stdout"])
        record = self.settled(job)
        self.assertEqual(record["attachment"], "foreground")
        self.jobs.resume_foreground(job, turn, command, allow_launch=True)
        with self.assertRaisesRegex(JobError, "differs"):
            self.jobs.resume_foreground(job, turn, "echo changed", allow_launch=True)
        self.assertEqual(self.jobs.inspect(job), record)

    def test_windows_jobs_expose_pipe_tools_and_report_a_supervisor_timeout(self):
        plugin = ProcessJobsPlugin({"enabled": True})
        asyncio.run(plugin.initialize())
        plugin.jobs = self.jobs
        tools = {definition.name for definition in plugin.get_tools()}
        self.assertTrue({"start_job", "read_job", "wait_jobs", "stop_job"} <= tools)
        self.assertTrue({"start_terminal", "send_terminal", "signal_terminal"}.isdisjoint(tools))
        with self.assertRaisesRegex(JobError, "POSIX terminal"):
            self.jobs.start([sys.executable], terminal=True)

        job = self.jobs.start([sys.executable, "-B", "-c", "import time; time.sleep(8)"], timeout_seconds=1)["job_id"]
        result = self.settled(job)
        self.assertEqual((result["state"], result["returncode"]), ("timed_out", None))
        [completion] = self.jobs.completions(0)["records"]
        self.assertEqual((completion["id"], completion["state"]), (job, "timed_out"))


if __name__ == "__main__":
    unittest.main()
