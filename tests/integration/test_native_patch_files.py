"""Review two file edits with one real AVUI approval and native model feedback."""

import json
import sys
from pathlib import Path
from threading import Lock

import pytest


@pytest.mark.parametrize("move_and_delete", [False, True], ids=["edit", "move-delete"])
def test_avui_reviews_one_patch_for_two_observed_files(tmp_path, monkeypatch, move_and_delete):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    root = tmp_path / "checkout"
    root.mkdir()
    (root / "first.txt").write_text("old first\n")
    (root / "first.txt").chmod(0o751)
    (root / "second.txt").write_text("old second\n")
    (root / "second.txt").chmod(0o640)
    new_path = root / ("moved.txt" if move_and_delete else "first.txt")
    expected_paths = ["moved.txt", "first.txt", "second.txt"] if move_and_delete else ["first.txt", "second.txt"]

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.step = 0

        def answer(self, request):
            messages = request["messages"]
            if fixture.TITLE in json.dumps(messages) and not request.get("tools"):
                return "Two-file review"
            step = self.step
            self.step += 1
            names = {item["function"]["name"] for item in request["tools"]}
            assert "patch_files" in names
            if step in (0, 1):
                name = ("first", "second")[step]
                return name, "read_file_lines", {"path": f"{name}.txt"}
            if step == 2:
                files = []
                for name in ("first", "second"):
                    declaration, reply = fixture.native_feedback(messages, name)
                    assert declaration == ("call", "read_file_lines") and reply[0] == "reply"
                    page = json.loads(reply[1])
                    files.append({"path": page["path"], "expected_revision": page["revision"],
                                  "edits": [{"old": f"old {name}", "new": f"new {name}"}]})
                if move_and_delete:
                    files[0]["move_to"] = "moved.txt"
                    files[1].pop("edits")
                    files[1]["delete"] = True
                return "review", "patch_files", {"files": files}
            assert step == 3
            declaration, reply = fixture.native_feedback(messages, "review")
            assert declaration == ("call", "patch_files") and reply[0] == "reply"
            report = json.loads(reply[1])
            assert report["status"] == "applied"
            assert [row["state"] for row in report["files"]] == ["after"] * len(expected_paths)
            return "Both reviewed edits were installed."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = Path(sys.executable).with_name("wairu")
        config = tmp_path / "wairu.toml"
        command = [str(entry), "--config", str(config), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--record-turns", "--tui-backend", "avui", "--session", "patch-review"]
        with Peer(command, env, root, 55, tmp_path / "patch.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Read both files and propose a single patch.\r")
            peer.terminal(b"/deny 1")
            transcript = (tmp_path / "patch.log").read_bytes()
            assert b"+new first" in transcript
            if move_and_delete:
                assert b"Move first.txt to moved.txt" in transcript and b"+++ /dev/null" in transcript
                assert not new_path.exists()
            else:
                assert b"+new second" in transcript
            assert (root / "first.txt").read_text() == "old first\n"
            assert (root / "second.txt").read_text() == "old second\n"
            peer.send(b"/allow 1\r")
            peer.terminal(b"Both reviewed edits were installed.")
            peer.terminal(b"turn 1")
            assert new_path.read_text() == "new first\n" and new_path.stat().st_mode & 0o777 == 0o751
            if move_and_delete:
                assert not (root / "first.txt").exists() and not (root / "second.txt").exists()
            else:
                assert (root / "second.txt").read_text() == "new second\n"
            if move_and_delete:
                peer.send(b"/diff\r")
                peer.terminal(b"u undo preview")
                peer.send(b"u")
                peer.terminal(b"a applies undo")
                (root / "second.txt").write_text("operator edit\n")
                peer.send(b"a")
                peer.terminal(b"observations changed since preview")
                assert new_path.read_text() == "new first\n"
                assert (root / "second.txt").read_text() == "operator edit\n"
                assert not (root / "first.txt").exists()
                (root / "second.txt").unlink()
                peer.send(b"u")
                peer.terminal(b"a applies undo")
                peer.send(b"a")
                peer.terminal(b"Restored the selected patch.")
                peer.send(b"\x1b")
                peer.terminal(b"Esc chat")
                peer.send(b"\x1b")
                peer.terminal(b"turn 1")
            else:
                (root / "second.txt").write_text("operator edit\n")
                peer.send(b"/undo\r")
                peer.terminal(b"Saved reverse diff for review")
                assert new_path.read_text() == "new first\n"
                assert (root / "second.txt").read_text() == "operator edit\n"
                (root / "second.txt").write_text("new second\n")
                peer.send(b"/undo\r")
                peer.terminal(b"Reverted patch across 2 files.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
    assert script.step == 4 and not script.failures
    assert (root / "first.txt").read_text() == "old first\n"
    assert (root / "second.txt").read_text() == "old second\n"
    if move_and_delete:
        assert not new_path.exists()
        assert (root / "first.txt").stat().st_mode & 0o777 == 0o751
        assert (root / "second.txt").stat().st_mode & 0o777 == 0o640
    from wairu.sessions.journal import SessionJournal

    journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
    [turn] = journal.streams(str(root), "coding")
    [decision] = [event["body"] for event in journal.events(str(root), "coding", turn["id"])
                  if event["kind"] == "approval.decided"]
    assert decision["approved"] and [Path(row["path"]).name for row in decision["files"]] == expected_paths
