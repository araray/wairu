"""Exercise Windows command ownership with real child processes."""

import asyncio
import sys
import unittest
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from wairu.sessions.local_process import run_local_command

_CHILD = "import os,time; from pathlib import Path; Path('child.pid').write_text(str(os.getpid())); time.sleep(30)"
_PROCESS_TERMINATE = 1
_COMMAND = [
    sys.executable, "-B", "-c",
    "import os,subprocess,sys; from pathlib import Path; "
    "Path('command.pid').write_text(str(os.getpid())); "
    f"subprocess.call([sys.executable, '-B', '-c', {_CHILD!r}])",
]


@unittest.skipUnless(sys.platform == "win32", "requires Windows process handles")
class TestWindowsLocalProcess(unittest.IsolatedAsyncioTestCase):
    async def exercise_stop(self, mode):
        import _winapi

        with TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = {"cwd": root, "timeout_seconds": 4 if mode == "timeout" else 30, "output_limit": 200}
            owner = task = None
            handles = []
            try:
                if mode == "owner-exit":
                    code = (
                        "import asyncio; from pathlib import Path; "
                        "from wairu.sessions.local_process import run_local_command; "
                        f"asyncio.run(run_local_command({_COMMAND!r}, cwd=Path.cwd(), "
                        "timeout_seconds=30, output_limit=200))"
                    )
                    owner = await asyncio.create_subprocess_exec(sys.executable, "-B", "-c", code, cwd=root)
                else:
                    task = asyncio.create_task(run_local_command(_COMMAND, **arguments))
                async with asyncio.timeout(10):
                    for name in ("command.pid", "child.pid"):
                        pid = ""
                        while not pid:
                            with suppress(FileNotFoundError):
                                pid = (root / name).read_text()
                            if not pid:
                                await asyncio.sleep(0.025)
                        handles.append(_winapi.OpenProcess(_winapi.SYNCHRONIZE | _PROCESS_TERMINATE, False, int(pid)))
                if mode == "cancel":
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                elif mode == "timeout":
                    result = await task
                    self.assertTrue(result["timed_out"], result)
                else:
                    owner.kill()
                    await asyncio.wait_for(owner.wait(), 5)
                self.assertEqual(
                    [await asyncio.to_thread(_winapi.WaitForSingleObject, handle, 1000) for handle in handles],
                    [0, 0],
                )
            finally:
                for handle in handles:
                    if _winapi.WaitForSingleObject(handle, 0) != 0:
                        with suppress(OSError):
                            _winapi.TerminateProcess(handle, 1)
                    _winapi.CloseHandle(handle)
                if owner and owner.returncode is None:
                    owner.kill()
                    await asyncio.wait_for(owner.wait(), 5)
                if task and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def test_cancellation_stops_the_command_tree(self):
        await self.exercise_stop("cancel")

    async def test_timeout_stops_the_command_tree(self):
        await self.exercise_stop("timeout")

    async def test_owner_exit_stops_the_command_tree(self):
        await self.exercise_stop("owner-exit")

    async def test_keeps_stdio_and_exit_code(self):
        script = "import sys; print(sys.stdin.read()); print('stderr', file=sys.stderr); sys.exit(7)"
        direct = await run_local_command(
            [sys.executable, "-B", "-c", script], stdin_data=b"hello", timeout_seconds=5, output_limit=200,
        )
        self.assertEqual(direct, {"returncode": 7, "stdout": "hello\r\n", "stderr": "stderr\r\n", "timed_out": False})
        shell = await run_local_command('echo "left & right" & exit /b 8', timeout_seconds=5, output_limit=200)
        self.assertEqual(shell["returncode"], 8)
        self.assertIn('"left & right"', shell["stdout"])

    async def test_missing_executable_reports_launch_failure(self):
        with self.assertRaises(OSError):
            await run_local_command(["wairu-missing-command-fixture.exe"], timeout_seconds=5, output_limit=200)

    async def test_launcher_refuses_to_start_without_its_job(self):
        from wairu.sessions.windows_command_job import WindowsCommandJob

        with TemporaryDirectory() as directory:
            job = WindowsCommandJob()
            try:
                command = job.wrap([sys.executable, "-B", "-c", "open('launched', 'w').close()"])
            finally:
                job.close()
            launcher = await asyncio.create_subprocess_exec(
                *command, cwd=directory, stderr=asyncio.subprocess.PIPE,
            )
            _, error = await asyncio.wait_for(launcher.communicate(), 5)
            self.assertEqual(launcher.returncode, 1, error)
            self.assertIn(b"Windows command launch failed", error)
            self.assertFalse((Path(directory) / "launched").exists())

    async def test_normal_exit_preserves_a_child_with_independent_pipes(self):
        import _winapi

        script = (
            "import subprocess,sys; from pathlib import Path; "
            f"child=subprocess.Popen([sys.executable, '-B', '-c', {_CHILD!r}], "
            "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
            "Path('started.pid').write_text(str(child.pid))"
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            result = await run_local_command(
                [sys.executable, "-B", "-c", script], cwd=root, timeout_seconds=5, output_limit=200,
            )
            self.assertEqual(result["returncode"], 0, result)
            pid = int((root / "started.pid").read_text())
            process = _winapi.OpenProcess(_winapi.SYNCHRONIZE | _PROCESS_TERMINATE, False, pid)
            try:
                self.assertEqual(_winapi.WaitForSingleObject(process, 100), 258)
            finally:
                with suppress(OSError):
                    _winapi.TerminateProcess(process, 1)
                _winapi.WaitForSingleObject(process, 1000)
                _winapi.CloseHandle(process)


if __name__ == "__main__":
    unittest.main()
