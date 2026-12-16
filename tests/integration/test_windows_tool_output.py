"""Exercise retained tool bytes and file permissions through Windows APIs."""

import asyncio
import ctypes
import os
import subprocess
import sys
import time
import unittest
from ctypes import wintypes
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from wairu.sessions import tool_artifacts as output
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.local_process import run_local_command, shell_output_sink


@unittest.skipUnless(sys.platform == "win32", "requires Windows file security APIs")
class TestWindowsToolOutput(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=os.environ.get("WAIRU_WINDOWS_TEST_ROOT"))
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        journal = SessionJournal(self.root / "journal")
        self.turn = CodingReceipts(journal, str(self.root))
        asyncio.run(self.turn.add("turn.opened", "", version=2))
        self.directory = self.turn.output_directory
        self.quota = output.WorkspaceOutputQuota(journal, self.turn.workspace)

    def publish(self):
        data = b"start\r\n" + bytes(range(256)) * 30 + b"end\r\n"
        with self.turn.claim(), output.ShellOutputSpill(self.directory, quota=self.quota) as spill:
            spill.append(1, data)
            spill.append(2, b"diagnostic\r\n")
            records = asyncio.run(spill.publish((True, True)))
        return records, data

    def test_short_shell_creates_private_output_only_when_clipped(self):
        async def command(limit):
            spill = output.ShellOutputSpill(self.directory, quota=self.quota)
            with self.turn.claim():
                async with spill.open():
                    token = shell_output_sink.set(spill)
                    try:
                        return await run_local_command(
                            [sys.executable, "-B", "-c", "import os; os.write(1, b'short')"],
                            cwd=self.root, timeout_seconds=10, output_limit=limit,
                        )
                    finally:
                        shell_output_sink.reset(token)

        ordinary = asyncio.run(command(80))
        self.assertEqual((ordinary["returncode"], ordinary["stdout"]), (0, "short"))
        self.assertFalse(self.directory.exists())

        clipped = asyncio.run(command(2))
        self.assertEqual(clipped["returncode"], 0)
        record = clipped["output_artifacts"]["stdout"]
        self.assertEqual(output.read_artifact(self.directory, record, 0, 5), b"short")
        self.assertEqual(list(self.directory.glob("*.part")), [])

    def test_original_streams_read_and_reclaim_as_binary(self):
        records, data = self.publish()
        stdout, stderr = records["stdout"], records["stderr"]
        self.assertEqual(output.read_artifact(self.directory, stdout, 5, len(data)), data[5:])
        self.assertEqual(output.read_artifact(self.directory, stderr, 0, 64), b"diagnostic\r\n")
        self.assertEqual(list(self.directory.glob("*.part")), [])
        with patch.object(output.time, "time", return_value=stdout["expires_at"]):
            with self.assertRaises(output.ArtifactExpired):
                output.read_artifact(self.directory, stdout, 0, 4)
            self.assertEqual(self.quota.reclaim()["removed_bytes"], len(data) + len(b"diagnostic\r\n"))

    def test_snapshot_preserves_exact_id_and_renews_retention(self):
        data = b"supervised\r\n\x00\xff"
        expires = int(time.time()) + 60
        record = output.shell_snapshot_record(uuid4().hex, data, len(data), 0, expires)
        with self.turn.claim():
            output.publish_snapshot(self.directory, record, data, self.quota)
            with self.assertRaises(FileExistsError):
                output.publish_snapshot(self.directory, record, data, self.quota)
            record["expires_at"] += 60
            self.assertTrue(output.recover_snapshot(self.directory, record, renew_expiry=True))
        blob = self.directory / (record["artifact_id"] + ".bin")
        self.assertEqual(int(blob.stat().st_mtime), record["expires_at"] - output.RETENTION_SECONDS)
        self.assertEqual(output.read_artifact(self.directory, record, 0, 64), data)
        blob.write_bytes(b"!" * len(data))
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            output.read_artifact(self.directory, record, 0, 4)

    def allow_other_readers(self, path):
        from wairu.sessions import windows_output

        kernel, security = windows_output._api()
        set_security = security.SetFileSecurityW
        set_security.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p)
        set_security.restype = wintypes.BOOL
        principal = windows_output._sid_string(windows_output._user_sid())
        descriptor = ctypes.c_void_p()
        windows_output._check(security.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            f"D:P(A;;FA;;;{principal})(A;;FR;;;WD)", 1, ctypes.byref(descriptor), None,
        ))
        try:
            windows_output._check(set_security(str(path), 0x80000004, descriptor))
        finally:
            kernel.LocalFree(descriptor)

    def test_reader_refuses_a_broader_access_list(self):
        records, _ = self.publish()
        stdout = records["stdout"]
        blob = self.directory / (stdout["artifact_id"] + ".bin")
        self.allow_other_readers(blob)
        with self.assertRaisesRegex(OSError, "permissions must be restricted"):
            output.read_artifact(self.directory, stdout, 0, 4)

    def test_empty_store_from_an_older_install_is_recreated_privately(self):
        self.directory.parent.mkdir()
        self.allow_other_readers(self.directory.parent)
        records, data = self.publish()
        self.assertEqual(output.read_artifact(self.directory, records["stdout"], 0, 64), data[:64])

    def test_supervised_snapshot_provisions_an_empty_legacy_store(self):
        self.directory.parent.mkdir()
        self.allow_other_readers(self.directory.parent)
        data = b"supervisor output"
        record = output.shell_snapshot_record(uuid4().hex, data, len(data), 0, int(time.time()) + 60)
        with self.turn.claim():
            self.assertFalse(output.recover_snapshot(self.directory, record))
            output.publish_snapshot(self.directory, record, data, self.quota)
            self.assertTrue(output.recover_snapshot(self.directory, record))
        self.assertEqual(output.read_artifact(self.directory, record, 0, 64), data)

    def test_existing_shared_output_is_preserved_without_accepting_new_bytes(self):
        self.directory.parent.mkdir()
        self.allow_other_readers(self.directory.parent)
        legacy = self.directory.parent / "existing.bin"
        legacy.write_bytes(b"existing data")
        records, _ = self.publish()
        self.assertEqual(records["stdout"]["gap"], "storage_error")
        self.assertEqual(legacy.read_bytes(), b"existing data")
        self.assertEqual(list(self.directory.parent.iterdir()), [legacy])

    def test_reader_refuses_a_directory_junction(self):
        records, _ = self.publish()
        moved = self.directory.with_name("moved")
        self.directory.rename(moved)
        result = subprocess.run(
            [os.environ["COMSPEC"], "/d", "/c", "mklink", "/J", str(self.directory), str(moved)],
            capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.assertRaisesRegex(OSError, "reparse points"):
            output.read_artifact(self.directory, records["stdout"], 0, 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
