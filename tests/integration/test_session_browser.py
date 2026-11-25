"""Reopen recorded parents from AVUI and the classic terminal."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

import pytest


def test_avui_reopens_settled_history_and_pending_approval_in_place(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu
    from tests.unit.test_session_history import add_turn
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    record = workspace / "record.txt"
    record.write_text("before\n")
    marker = "oak-marker"
    saved = "The first history result is saved."
    continued = "The original history continues."
    edited = "The reviewed edit is settled."
    call_id = "reviewed-edit"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures, self.calls = [], [], []

        def answer(self, request):
            messages = request["messages"]
            history = json.dumps(messages)
            if fixture.TITLE in history and not request.get("tools"):
                return "Session browser fixture"
            if "Continue the saved conversation." in history:
                if saved not in history or marker not in history:
                    raise ValueError("The new request lost its original conversation")
                self.calls.append("continue")
                return continued
            if "Review the edit in record.txt." in history:
                if fixture.native_feedback(messages, call_id):
                    if record.read_text() != "approved\n":
                        raise ValueError("The edit feedback lacks its workspace effect")
                    self.calls.append("feedback")
                    return edited
                self.calls.append("offer")
                return call_id, "edit_file", {"path": "record.txt", "edits": [{"old": "before", "new": "approved"}]}
            if marker in history:
                self.calls.append("start")
                return saved
            raise ValueError("Unexpected model request")

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(tmp_path / "wairu.toml")]
        launch = [*command, "run", "--engine", "lite", "--record-turns", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL, "--session"]

        def cli(*args, cwd=workspace):
            result = subprocess.run([*command, "session", *args], cwd=cwd, env=env, capture_output=True,
                                    text=True, check=True, timeout=20)
            return json.loads(result.stdout)

        with Peer([*launch, "original"], env, workspace, 45, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"Find the {marker} from the workspace.\r".encode())
            peer.terminal(saved.encode())
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        with Peer([*launch, "review"], env, workspace, 45, tmp_path / "pending.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Review the edit in record.txt.\r")
            peer.terminal(b"/allow 1")
            peer.kill()
        assert record.read_text() == "before\n"

        pending = cli("show", "review")
        assert pending["state"] == "pending" and pending["turns"] == []
        [match] = cli("search", marker, "--role", "user")["sessions"]
        assert match["session_id"] == "original" and match["role"] == "user"
        foreign = tmp_path / "other-checkout"
        foreign.mkdir()
        assert cli("list", cwd=foreign)["sessions"] == []
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        oldest_page, newest_page = "MAPLE_SAVED_FIRST_PAGE", "ORCHID_RECORDED_PAGE_TAIL"
        for i in range(6):
            answer = oldest_page if i == 1 else newest_page if i == 5 else f"Transcript answer {i}"
            add_turn(journal, "paged", f"Transcript question {i}", answer, workspace=str(workspace))
        pinned_page = cli("show", "paged", "--limit", "4")
        older = cli("show", "paged", "--cursor", pinned_page["next_cursor"])
        assert pinned_page["turns"][-1]["response"] == newest_page and older["turns"][-1]["response"] == oldest_page
        original_requests = len(script.requests)

        with Peer([*launch, "starter"], env, workspace, 100, tmp_path / "browser.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/resume\r")
            peer.terminal(b"Workspace sessions")
            peer.terminal(b"Tab to search")
            peer.send(b"\x1b[C")
            peer.terminal(newest_page.encode())
            peer.terminal(b"Left older")
            peer.send(b"\x1b[D")
            peer.terminal(oldest_page.encode())
            peer.terminal(b"Right newer")
            peer.send(b"\x1b[C")
            peer.terminal(newest_page.encode())
            peer.send(b"\x1b")
            peer.terminal(b"Tab to search")
            peer.send(b"\t\t")
            peer.send(marker.encode() + b"\r")
            peer.terminal(marker.encode() + b" \xc2\xb7 page 1")
            peer.send(b"\r")
            peer.terminal(saved.encode())
            assert len(script.requests) == original_requests and script.calls == ["start", "offer"]
            peer.send(b"Continue the saved conversation.\r")
            peer.terminal(continued.encode())
            peer.terminal(b"turn 2")

            peer.send(b"/resume review\r")
            peer.terminal(b"/allow 1")
            assert record.read_text() == "before\n" and script.calls == ["start", "offer", "continue"]
            peer.send(b"/allow 1\r")
            peer.terminal(edited.encode())
            receipt = CodingReceipts(journal, str(workspace), pending["resume_turn_id"], parent="review")
            receipt.load()
            while receipt.closed is None:
                assert peer.process.poll() is None and monotonic() < peer.deadline
                sleep(0.02)
                receipt.load()
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert record.read_text() == "approved\n"
        result = cli("show", "review")
        assert result["state"] == "settled" and result["resume_turn_id"] == pending["resume_turn_id"]
        assert cli("show", "original")["settled_turns"] == 2

        classic = [*command, "run", "--no-tui", "--session", "classic",
                   "--provider", "deepseek", "--model", fixture.MODEL]
        with Peer(classic, env, workspace, 45, tmp_path / "classic.log") as peer:
            peer.terminal(b"wairu [classic]")
            peer.send(b"/sessions oak-marker\r")
            peer.terminal(b"Workspace sessions")
            peer.terminal(b"SESSION_ID")
            peer.terminal(b"wairu [classic]")
            peer.send(b"/resume original\r")
            peer.terminal(continued.encode())
            peer.terminal(b"wairu [original]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        assert script.calls == ["start", "offer", "continue", "feedback"] and not script.failures
