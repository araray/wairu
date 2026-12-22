"""Reverse adjacent recorded writes through an installed Wairu terminal."""

import json
import sys
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import SessionJournal
from wairu.sessions.settled_turn_undo import undo_settled_turn


@pytest.mark.parametrize(("engine", "launcher"), [("lite", "wairu"), ("darwin", "wairu-next")])
def test_terminal_restores_a_settled_turn_as_one_reviewed_group(tmp_path, monkeypatch, engine, launcher):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    first, second, unrelated = [workspace / name for name in ("first.txt", "second.txt", "unrelated.txt")]
    first.write_bytes(b"ORIGINAL\r\n")
    first.chmod(0o640)
    second.write_bytes(b"KEEP MODE\n")
    second.chmod(0o750)
    unrelated.write_text("operator work\n")
    provider = Script()

    def answer(body):
        messages = json.dumps(body["messages"])
        if replacement.TITLE in messages and not body.get("tools"):
            return "Settled file restoration"
        if "strategic planning agent" in messages:
            return "1. Change the first file.\n2. Edit both targets in one patch.\n3. Report verified results."
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: no\nPROGRESS: 0.25"
        current = first.read_text().strip()
        if current == "ORIGINAL":
            return "first-edit", "patch_file", {"path": first.name, "old_string": "ORIGINAL", "new_string": "INTERMEDIATE"}
        if current == "INTERMEDIATE":
            return "second-edit", "patch_files", {"files": [
                {"path": file.name, "expected_revision": byte_revision(file.read_bytes()),
                 "edits": [{"old": before, "new": after}]}
                for file, before, after in ((first, "INTERMEDIATE", "FINAL"), (second, "KEEP MODE", "CHANGED"))
            ]}
        return "Final Answer: Both recorded edits settled." if engine == "darwin" else "Both recorded edits settled."

    provider.answer = answer
    parent = "undo-fixture"

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("\n[wairu.interactive]\nnext_motion=false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")

        def terminal(name, log, *, crash=False):
            entry = str(Path(sys.executable).with_name(name))
            command = [entry]
            if crash:
                command = [sys.executable, "-B", "-c", """
import os
import runpy
import sys
from wairu.plugins.patch_files import _Target
install = _Target.install
def stop_after_first(self, staged, edit):
    result = install(self, staged, edit)
    if self.path.name == 'first.txt':
        os._exit(73)
    return result
_Target.install = stop_after_first
runpy.run_path(sys.argv.pop(1), run_name='__main__')
""", entry]
            flags = ["--config", str(profile), "run", "--session", parent, "--engine", engine, "--record-turns"]
            return Peer([*command, *flags, *(["--no-tui"] if name == "wairu" else [])], env, workspace, 160,
                        tmp_path / log, dimensions=(24, 80), screen=name == "wairu-next")

        result = invoke(workspace, env, profile, "--engine", engine, "--record-turn",
                        "--allowed-tools", "patch_file,patch_files", "--output-format", "json", "-p",
                        "Make the two planned file edits.", timeout=150)
        assert result.returncode == 0, result.stdout + result.stderr
        finished = json.loads(result.stdout)
        assert finished["response"] == "Both recorded edits settled."
        turn = finished["turn_id"]
        assert first.read_bytes() == b"FINAL\r\n" and second.read_bytes() == b"CHANGED\n"
        assert not provider.failures
        requests = len(provider.requests)

        def preview():
            def resolver(path, *, write):
                return Path(path).resolve()

            return undo_settled_turn(journal, workspace, turn, expected=None, resolve_tool=lambda _: resolver)

        reviewed = preview()
        assert reviewed["state"] == "ready" and reviewed["operations"] == 2
        approval = f"/undo {turn} --all --apply {reviewed['digest']}\r".encode()
        with terminal(launcher, "refused.log") as operator:
            operator.terminal(b"Enter sends" if operator.screen else b"wairu [undo-fixture]>")
            operator.send(f"/undo {turn} --all\r".encode())
            operator.terminal(b"Review the inverse")
            second.chmod(0o650)
            if operator.screen:
                operator.send(approval[:-1])
                operator.send(b"\x1bv")
                operator.visible("FAROL", reviewed["digest"][-12:])
                operator.send(b"\r")
            else:
                operator.send(approval)
            operator.terminal(b"A target changed")
            assert first.read_bytes() == b"FINAL\r\n" and second.stat().st_mode & 0o777 == 0o650
            second.chmod(0o750)

        with terminal(launcher, "interrupted.log", crash=True) as interrupted:
            interrupted.terminal(b"Enter sends" if interrupted.screen else b"wairu [undo-fixture]>")
            interrupted.send(approval)
            assert interrupted.process.wait(timeout=80) == 73
        assert first.read_bytes() == b"ORIGINAL\r\n" and second.read_bytes() == b"CHANGED\n"
        assert preview()["state"] == "resume" and preview()["digest"] == reviewed["digest"]
        with terminal(launcher, "restored.log") as operator:
            operator.terminal(b"Enter sends" if operator.screen else b"wairu [undo-fixture]>")
            operator.send(approval)
            operator.terminal(b"Restored the recorded file edits.")
            operator.send(b"/quit\r")
            assert operator.process.wait(timeout=15) == 0

        assert first.read_bytes() == b"ORIGINAL\r\n" and first.stat().st_mode & 0o777 == 0o640
        assert second.read_bytes() == b"KEEP MODE\n" and second.stat().st_mode & 0o777 == 0o750
        assert unrelated.read_text() == "operator work\n" and len(provider.requests) == requests
        assert not list(workspace.glob(".wairu-patch-*"))
        assert preview()["state"] == "applied"
