"""Qualify revision-bound workflow and Council evidence on Windows."""

import os
import subprocess
import sys
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from wairu.plugins.text_edits import byte_revision
from wairu.sessions.council_sources import freeze_sources
from wairu.sessions.workflow_maps import freeze_items, require_item_revision
from wairu.sessions.worktree_verifiers import (
    COUNTER_REPORT,
    collect_verifier_counters,
    verifier_environment,
)


@unittest.skipUnless(sys.platform == "win32", "requires Windows filesystem semantics")
class TestWindowsWorkspaceEvidence(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=os.environ.get("WAIRU_WINDOWS_TEST_ROOT"))
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.workspace = self.root / "workspace"
        self.sources = self.workspace / "docs"
        self.sources.mkdir(parents=True)
        self.source = self.sources / "note.txt"
        self.content = "prefix\r\ncité 😀\r\n".encode()
        self.source.write_bytes(self.content)

    def junction(self, link: Path, destination: Path) -> None:
        result = subprocess.run(
            [os.environ["COMSPEC"], "/d", "/c", "mklink", "/J", str(link), str(destination)],
            capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.addCleanup(link.rmdir)

    def test_mapped_discovery_freezes_the_exact_revision_and_rejects_a_later_edit(self):
        host = SimpleNamespace(root=self.workspace, target=lambda name: str(Path(name).resolve()))
        step = {"for_each": {"step": "discover"}}
        results = {"discover": {
            "state": "succeeded", "call_id": "discovery", "outputs": {"files": ["docs/note.txt"]},
        }}
        revision = byte_revision(self.content)
        frozen = freeze_items(host, step, results)
        self.assertEqual(frozen["items"], [{"path": "docs/note.txt", "revision": revision}])
        require_item_revision(host, str(self.source), revision)
        self.source.write_bytes(b"changed\r\n")
        with self.assertRaisesRegex(ValueError, "evidence revision changed"):
            require_item_revision(host, str(self.source), revision)

    def test_council_preserves_the_granted_bytes_and_refuses_windows_aliases(self):
        def cite(source):
            return freeze_sources([f"lead={source}:2-2"], ["lead", "peer"], None, workspace=True)

        outside = self.root / "outside"
        outside.mkdir()
        private = outside / self.source.name
        private.write_bytes(b"private\r\nprivate\r\n")
        self.junction(self.workspace / "junction", outside)

        with chdir(self.workspace):
            packet = cite("docs/note.txt")
            [entry_id] = packet["seats"]["lead"]
            self.assertFalse(packet["seats"]["peer"])
            entry = packet["entries"][entry_id]
            self.assertEqual(entry["text"], "cité 😀\r\n")
            self.assertEqual(entry["revision"], byte_revision(self.content))
            for source in (str(private), r"..\outside\note.txt", "docs/note.txt:stream"):
                with self.subTest(source=source), self.assertRaisesRegex(ValueError, "workspace-relative paths"):
                    cite(source)
            for source in ("junction/note.txt", "docs/note.txt.", "docs/.. /outside/note.txt"):
                with self.subTest(source=source), self.assertRaisesRegex(ValueError, "Cannot verify workspace text file"):
                    cite(source)

    def test_verifier_report_preserves_counters_and_rejects_a_redirected_path(self):
        scratch = self.root / "verifier"
        scratch.mkdir()
        _, report = verifier_environment(scratch, COUNTER_REPORT)
        missing = {"state": "passed"}
        collect_verifier_counters(missing, report)
        self.assertEqual(missing, {"state": "unavailable", "report_error": "missing"})

        report.write_bytes(b'{"version":1,"counters":{"tests_passed":2}}')
        passed = {"state": "passed"}
        collect_verifier_counters(passed, report)
        self.assertEqual(passed, {"state": "passed", "counters": {"tests_passed": 2}})

        replacement = scratch.with_name("replacement")
        scratch.rename(replacement)
        self.junction(scratch, replacement)
        redirected = {"state": "passed"}
        collect_verifier_counters(redirected, report)
        self.assertEqual(redirected, {"state": "unavailable", "report_error": "invalid"})
