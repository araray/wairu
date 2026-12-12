"""Keep language server workers inside Wairu's Windows process lifetime."""

import asyncio
import json
import os
import subprocess
import sys
import unittest
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.lsp_navigation import WorkspaceNavigator
from wairu.sessions.workflow_artifacts import read_workflow_source

SERVER = Path(__file__).resolve().parents[1] / "fixtures/language_server.py"
_PROCESS_TERMINATE = 1


@unittest.skipUnless(sys.platform == "win32", "requires Windows process handles")
class TestWindowsLspLifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=os.environ.get("WAIRU_WINDOWS_TEST_ROOT"))
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "answer.py").write_text("value = 2\n", encoding="utf-8")
        self.env = {**os.environ, "NO_COLOR": "1", "XDG_CONFIG_HOME": str(self.root / "config")}

    async def marker(self, name):
        path = self.root / name
        async with asyncio.timeout(20):
            while True:
                with suppress(FileNotFoundError):
                    if value := path.read_text():
                        return value
                    if path.is_file() and not name.endswith(".pid"):
                        return ""
                await asyncio.sleep(0.025)

    async def open_workers(self):
        import _winapi

        handles = []
        for name in ("server.pid", "worker.pid"):
            pid = int(await self.marker(name))
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE | _PROCESS_TERMINATE, False, pid)
            self.addCleanup(self.close_handle, handle)
            self.assertEqual(_winapi.WaitForSingleObject(handle, 0), _winapi.WAIT_TIMEOUT)
            handles.append(handle)
        return handles

    @staticmethod
    def close_handle(handle):
        import _winapi

        try:
            if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                _winapi.TerminateProcess(handle, 1)
                _winapi.WaitForSingleObject(handle, 2500)
        finally:
            _winapi.CloseHandle(handle)

    async def assert_workers_stopped(self, handles):
        import _winapi

        for handle in handles:
            self.assertEqual(await asyncio.to_thread(_winapi.WaitForSingleObject, handle, 2500), 0)

    @staticmethod
    def command(mode):
        return [sys._base_executable, "-B", str(SERVER), mode]

    async def start_cli(self, *, query_seconds=20):
        config = self.root / "lsp.toml"
        config.write_text(
            f"[wairu.plugins.lsp]\ntimeout = {query_seconds}\n"
            "[wairu.plugins.lsp.servers.fixture]\n"
            f"command = {json.dumps(self.command('tree'))}\nlanguage = 'python'\nextensions = ['.py']\n",
            encoding="utf-8",
        )
        owner = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-c", "from wairu.cli.main import next_main; next_main()",
            "--config", str(config), "lsp", "hover", "answer.py", "1", "1",
            cwd=self.root, env=self.env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        self.addAsyncCleanup(self.stop_cli, owner)
        return owner

    @staticmethod
    async def stop_cli(owner):
        if owner.returncode is None:
            owner.kill()
            await asyncio.wait_for(owner.communicate(), 5)

    async def test_cli_reaps_a_worker_that_inherits_the_server_pipe(self):
        owner = await self.start_cli()
        handles = await self.open_workers()
        (self.root / "finish-query").touch()
        stdout, stderr = await asyncio.wait_for(owner.communicate(), 10)
        self.assertEqual(owner.returncode, 0, stderr)
        self.assertEqual(json.loads(stdout)["hover"]["text"], "value = 2")
        await self.assert_workers_stopped(handles)

    async def test_cli_timeout_reaps_the_server_and_worker(self):
        owner = await self.start_cli(query_seconds=6)
        handles = await self.open_workers()
        stdout, stderr = await asyncio.wait_for(owner.communicate(), 12)
        self.assertEqual(owner.returncode, 1, stderr)
        self.assertEqual(json.loads(stdout)["code"], "timeout")
        await self.assert_workers_stopped(handles)

    def test_snapshot_pins_the_parent_and_refuses_a_substituted_junction(self):
        source = self.root / "source"
        source.mkdir()
        document = source / "answer.py"
        document.write_bytes(b"original\n")
        original = source.with_name("original")
        with open_canonical_file(document) as stream:
            with self.assertRaises(OSError):
                source.rename(original)
            self.assertEqual(stream.read(), b"original\n")
        self.assertEqual(read_workflow_source(document), b"original\n")
        source.rename(original)
        substitute = source.with_name("substitute")
        substitute.mkdir()
        (substitute / document.name).write_bytes(b"replacement\n")
        result = subprocess.run(
            [os.environ["COMSPEC"], "/d", "/c", "mklink", "/J", str(source), str(substitute)],
            capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.assertRaisesRegex(OSError, "reparse points"):
            read_workflow_source(document)

    async def test_cli_host_exit_reaps_the_server_and_worker(self):
        owner = await self.start_cli()
        handles = await self.open_workers()
        owner.kill()
        await asyncio.wait_for(owner.communicate(), 8)
        await self.assert_workers_stopped(handles)

    async def test_cancelled_graceful_shutdown_reaps_the_worker(self):
        navigator = WorkspaceNavigator(self.root, {"servers": {"fixture": {
            "command": self.command("tree-close"), "language": "python", "extensions": [".py"],
        }}})
        self.addAsyncCleanup(navigator.close)
        (self.root / "finish-query").touch()
        await navigator.query("hover", "answer.py", 1, 1)
        handles = await self.open_workers()
        close = asyncio.create_task(navigator.close())
        await self.marker("shutdown-requested")
        close.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await close
        await self.assert_workers_stopped(handles)


if __name__ == "__main__":
    unittest.main(verbosity=2)
