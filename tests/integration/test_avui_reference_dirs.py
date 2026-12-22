"""Use an attached reference checkout through the installed recorded terminals."""

import json
import sys
import time
from pathlib import Path
from threading import Event, Lock

import pytest

from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("launcher", [None, "wairu", "wairu-next"], ids=["lite", "classic-to-next", "next-to-classic"])
def test_reference_directory_survives_restart_and_can_be_revoked(tmp_path, monkeypatch, launcher):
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
    complex_draft = "Analyze the workspace and create a comprehensive report with recommendations."
    prior = "The Darwin report used the main checkout."
    entered, release = Event(), Event()
    lite_calls = []

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            prepared = json.dumps(body["messages"])
            if complex_draft in prepared and "Read the reference file." not in prepared:
                assert "Additional reference directories" not in prepared
                assert str(extra) not in prepared
                if "strategic planning agent" in prepared:
                    if not entered.is_set():
                        entered.set()
                        assert release.wait(25)
                    return "1. Read the prompt and report the main checkout."
                return f"Final Answer: {prior}"
            lite_calls.append(body)
            request = len(lite_calls)
            admitted = request <= 2
            call_id = "read-added-directory" if admitted else "read-revoked-directory"
            if request % 2:
                user = next(message["content"] for message in reversed(body["messages"]) if message["role"] == "user")
                assert ("Additional reference directories" in user) is admitted
                if admitted:
                    assert str(extra) in user
                    if launcher:
                        assert prior in prepared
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
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"),
                   PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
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
            stream.write("\n[wairu.interactive]\nnext_motion=false\n")
        engine = "auto" if launcher else "lite"
        flags = ["--config", str(config), "run", "--engine", engine, "--provider", "deepseek", "--model", fixture.MODEL,
                 "--session", "owner", "--record-turns"]
        first_launcher = launcher or "wairu"
        next_launcher = {"wairu": "wairu-next", "wairu-next": "wairu"}.get(launcher, first_launcher)

        def terminal(name, log):
            command = [str(entry.with_name(name)), *flags]
            if launcher and name == "wairu":
                command.append("--no-tui")
            elif not launcher:
                command.extend(("--tui-backend", "avui"))
            dimensions = (24, 80) if launcher else (32, 120)
            return Peer(command, env, workspace, 80, tmp_path / f"{log}.log", dimensions=dimensions,
                        screen=not launcher or name == "wairu-next")

        def ready(name):
            return b"wairu [owner]>" if launcher and name == "wairu" else b"Enter sends"

        # A short relative spelling fits in the composer and exercises spaces in paths.
        try:
            with terminal(first_launcher, "grant") as peer:
                peer.terminal(ready(first_launcher))
                peer.send(b"/add-dir ../reference checkout")
                if first_launcher == "wairu-next":
                    peer.send(b"\x1bv")
                    peer.terminal(b"FAROL")
                peer.send(b"\r")
                peer.terminal(b"Lite reference directories")
                if launcher:
                    peer.send(f"/context {complex_draft}\r".encode())
                    peer.terminal(b"recorded Darwin")
                    peer.terminal(b"available to Lite turns")
                    assert not model.requests
                    peer.send(f"{complex_draft}\r".encode())
                    assert entered.wait(25)
                    peer.kill()
                else:
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
        finally:
            release.set()
        assert len(model.requests) == (1 if launcher else 0)
        with terminal(next_launcher, "reads") as peer:
            peer.terminal(ready(next_launcher))
            if launcher:
                peer.send(b"/add-dir remove ../reference checkout\r")
                peer.terminal(b"Settle the pending turn")
                assert len(model.requests) == 1
                peer.send(b"/resume-turn --retry-provider-at 1\r")
                peer.terminal(prior.encode())
            peer.send(b"/add-dir list\r")
            peer.terminal(b"Lite reference directories")
            calls = len(model.requests)
            peer.send(b"/context --text Read the reference file.\r")
            peer.terminal(b"Additional reference directories for this conversation")
            assert len(model.requests) == calls
            peer.send(b"Read the reference file.\r")
            if not launcher:
                peer.terminal("succeeded · 1 line".encode())
                peer.terminal(b"receipt #")
            peer.terminal(b"REFERENCE-AVAILABLE")
            wait_for_settled_turns(1)
            if peer.screen is not None:
                peer.visible(" · turn 1 · est")
            with journal.transaction() as db:
                first = db.execute("""SELECT e.stream, e.seq FROM events e JOIN streams s ON s.id=e.stream
                    WHERE s.workspace=? AND s.parent='owner' AND s.category='coding' AND e.kind='tool.result'""",
                    (str(workspace),)).fetchone()
            peer.send(b"/add-dir remove ../reference checkout\r")
            peer.terminal(b"No reference directories attached.")
            peer.send(b"Check the same file again.\r")
            peer.terminal(b"REFERENCE-REMOVED")
            wait_for_settled_turns(2)
            if peer.screen is not None:
                peer.visible(" · turn 2 · est")
            peer.send(f"/tools receipt {first['seq']} --turn {first['stream'][:8]} --output\r".encode())
            peer.terminal(f"Tool result receipt #{first['seq']}".encode(), "succeeded · proposal #".encode())
            peer.terminal(b"1|REFERENCE_DIRECTORY_FIXTURE")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(lite_calls) == 4 and not model.failures
    assert source.read_text() == "REFERENCE_DIRECTORY_FIXTURE\n"
