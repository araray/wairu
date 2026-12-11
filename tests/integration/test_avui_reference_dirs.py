"""Use an attached reference checkout through real recorded Lite turns."""

import json
import sys
import time
from pathlib import Path
from threading import Lock

import pytest

from wairu.sessions.journal import SessionJournal


def test_reference_directory_survives_restart_and_can_be_revoked(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace, extra = tmp_path / "checkout", tmp_path / "reference checkout"
    workspace.mkdir()
    extra.mkdir()
    source = extra / "source.txt"
    source.write_text("REFERENCE_DIRECTORY_FIXTURE\n")

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            admitted = request <= 2
            call_id = "read-added-directory" if admitted else "read-revoked-directory"
            if request % 2:
                user = next(message["content"] for message in reversed(body["messages"]) if message["role"] == "user")
                assert ("Additional reference directories" in user) is admitted
                if admitted:
                    assert str(extra) in user
                return call_id, "read_file_lines", {"path": str(source), "limit": 1}
            exchange = fixture.native_feedback(body["messages"], call_id)
            assert len(exchange) == 2 and exchange[0] == ("call", "read_file_lines")
            content = exchange[1][1]
            assert ("REFERENCE_DIRECTORY_FIXTURE" in content) is admitted
            assert ("outside allowed directories" in content) is not admitted
            return "REFERENCE-AVAILABLE" if admitted else "REFERENCE-REMOVED"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def wait_for_settled_turns(count):
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                with journal.transaction() as db:
                    total = db.execute("""SELECT count(*) FROM events e JOIN streams s ON s.id=e.stream
                        WHERE s.workspace=? AND s.parent='owner' AND s.category='coding' AND e.kind='turn.closed'""",
                        (str(workspace),)).fetchone()[0]
                if total == count:
                    return
                time.sleep(.05)
            pytest.fail(f"Expected {count} settled turns in the conversation")

        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(workspace))}]\n')
        command = [str(entry), "--config", str(config), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--session", "owner", "--record-turns", "--tui-backend", "avui"]
        # A short relative spelling fits in the composer and exercises spaces in paths.
        with Peer(command, env, workspace, 45, tmp_path / "grant.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/add-dir ../reference checkout\r")
            peer.terminal(b"Lite reference directories")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert not model.requests
        with Peer(command, env, workspace, 45, tmp_path / "reads.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/add-dir list\r")
            peer.terminal(b"Lite reference directories")
            peer.send(b"Read the reference file.\r")
            peer.terminal("succeeded · 1 line".encode())
            peer.terminal(b"receipt #")
            peer.terminal(b"REFERENCE-AVAILABLE")
            wait_for_settled_turns(1)
            peer.terminal(b"turn 1")
            with journal.transaction() as db:
                first = db.execute("""SELECT e.stream, e.seq FROM events e JOIN streams s ON s.id=e.stream
                    WHERE s.workspace=? AND s.parent='owner' AND s.category='coding' AND e.kind='tool.result'""",
                    (str(workspace),)).fetchone()
            peer.send(b"/add-dir remove ../reference checkout\r")
            peer.terminal(b"No reference directories attached.")
            peer.send(b"Check the same file again.\r")
            peer.terminal(b"REFERENCE-REMOVED")
            wait_for_settled_turns(2)
            peer.send(f"/tools receipt {first['seq']} --turn {first['stream'][:8]} --output\r".encode())
            peer.terminal(f"Tool result receipt #{first['seq']}".encode())
            peer.terminal(b"REFERENCE_DIRECTORY_FIXTURE")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(model.requests) == 4 and not model.failures
