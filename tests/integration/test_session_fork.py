"""Fork an earlier tool-bearing conversation, including a killed publication."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock

import pytest


def _wait_for_turn_usage(peer, totals):
    peer.visible(f"tokens: {totals}")
    active = {"Working on a turn", "Receiving a response", "Finishing the turn"}
    while any(line.strip() in active for line in peer.screen.plain_text().splitlines()):
        peer.read("the turn to settle")


def test_fork_replays_earlier_native_history_and_recovers_publication(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from llmcore.api import LLMCore
    from replacement_interactive import Peer

    import wairu
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    file = workspace / "evidence.txt"
    evidence = "Original tool evidence from the fork fixture."
    file.write_text(evidence + "\n")
    guidance = workspace / "WAIRU.md"
    old_guidance = "Original workspace guidance for the source."
    new_guidance = "Updated workspace guidance for the branch."
    guidance.write_text(old_guidance)
    initial, later, branch = "Read the original fixture evidence.", "Add a later source note.", "Continue from the selected branch."
    initial_reply, later_reply, branch_reply = "The original evidence is settled.", "This later note stays in the source.", "The branch has its own reply."
    wire = "branch-evidence"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures, self.calls = [], [], []

        def answer(self, request):
            messages = request["messages"]
            history = json.dumps(messages)
            if fixture.TITLE in history and not request.get("tools"):
                return "Conversation fork fixture"
            reply = fixture.native_feedback(messages, wire)
            if branch in history:
                if (initial_reply not in history or later in history or later_reply in history
                        or new_guidance not in history or old_guidance in history
                        or len(reply) != 2 or reply[0] != ("call", "read_file_lines") or evidence not in reply[1][1]):
                    raise ValueError("Fork input differs from the selected prefix or destination policy")
                self.calls.append("branch")
                return branch_reply
            if later in history:
                self.calls.append("later")
                return later_reply
            if initial not in history:
                raise ValueError("Unexpected model request")
            if reply:
                self.calls.append("read-result")
                return initial_reply
            self.calls.append("read")
            return wire, "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 1}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = str(Path(sys.executable).with_name("wairu"))
        config_path = tmp_path / "wairu.toml"
        config = ["--config", str(config_path)]
        profile = config_path.read_text()
        offline = (getattr(LLMCore, "supports_scoped_provider_startup", False)
                   and getattr(LLMCore, "supports_optional_default_provider", False))
        launch = ["run", "--engine", "lite", "--record-turns", "--tui-backend", "avui",
                  "--provider", "deepseek", "--model", fixture.MODEL, "--session"]
        terminal = None

        def run_cli(command, cwd):
            started = time.monotonic()
            try:
                return subprocess.run(command, env=env, cwd=cwd, capture_output=True, text=True, timeout=25)
            finally:
                # The independent CLI has its own deadline. The terminal is idle while it runs.
                if terminal is not None:
                    terminal.deadline += time.monotonic() - started

        def cli(*args, cwd=workspace, succeeds=True, store_only=False, user_profile=False):
            command = [entry]
            if store_only:
                command = [sys.executable, "-I", "-B", "-c", """\
from llmcore.providers.manager import ProviderManager
from wairu.cli.main import main

def unexpected_provider(*args, **kwargs):
    raise AssertionError('A history operation attempted to initialize a provider')

ProviderManager._initialize_configured_provider = unexpected_provider
main()
"""]
            proc = run_cli([*command, *([] if user_profile else config), *args], cwd)
            if succeeds:
                assert proc.returncode == 0, proc.stderr
                return json.loads(proc.stdout)
            assert proc.returncode != 0
            return proc.stdout + proc.stderr

        with Peer([entry, *config, *launch, "source"], env, workspace, 110,
                  tmp_path / "source.log", screen=True) as peer:
            terminal = peer
            peer.terminal(b"Enter sends")
            peer.send(initial.encode() + b"\r")
            peer.terminal(initial_reply.encode())
            peer.terminal(b"turn 1")
            [turn] = cli("session", "show", "source")["turns"]
            first = turn["turn_id"]
            events = cli("turn", "show", first, "--events")
            assert any(event["body"].get("fork_boundary") for event in events)
            peer.send(later.encode() + b"\r")
            peer.terminal(later_reply.encode())
            _wait_for_turn_usage(peer, "in 60 / out 15")

            peer.send(f'/fork {first} --name "Preferred branch"\r'.encode())
            peer.terminal(b"Conversation fork")
            matching = cli("session", "search", "Preferred branch")["sessions"]
            [found] = matching
            ident = found["session_id"]
            assert found["source_turn_id"] == first and found["state"] == "forked"
            assert found["latest_turn_id"] is None and found["role"] == "title"
            enrolled = cli("session", "fork", first, "--name", "Preferred branch")
            assert enrolled["session_id"] == ident and enrolled["reused"]

            cutoff = """import os
from wairu.sessions.journal import JournalWriter
from wairu.cli.main import app

record = JournalWriter.record
async def cut(self, command, kind, body, **kwargs):
    if kind == 'fork.completed':
        os._exit(71)
    return await record(self, command, kind, body, **kwargs)
JournalWriter.record = cut
app()
"""
            crash = run_cli([sys.executable, "-c", cutoff, *config, "session", "fork", first,
                             "--name", "Interrupted branch"], workspace)
            assert crash.returncode == 71
            assert cli("session", "search", "Interrupted branch")["sessions"] == []
            store = tmp_path / "sessions"
            before_retry = sorted(store.glob("*.json"))
            before_transfer = len(script.requests)
            local_profile = Path(env["HOME"]) / ".config/wairu/config.toml"
            if offline:
                without_key = profile.replace(f'api_key="{fixture.KEY}"\n', "", 1)
                config_path.write_text(without_key)
                local_profile.parent.mkdir(parents=True, exist_ok=True)
                local_profile.write_text(without_key)
            try:
                retrieved = cli("session", "fork", first, "--name", "Interrupted branch", store_only=offline)
                assert sorted(store.glob("*.json")) == before_retry
                archive = tmp_path / "fork.archive.json"
                exported = cli("session", "export", retrieved["session_id"], str(archive),
                               store_only=offline, user_profile=offline)
                copied = cli("session", "import", str(archive), store_only=offline)
                assert copied["sha256"] == exported["sha256"] and copied["tool_results"] == 1
                assert copied["session_id"] != retrieved["session_id"] and copied["reused"] is False
                assert cli("session", "import", str(archive), store_only=offline) == {**copied, "reused": True}
                copied_history = json.loads((store / (copied["session_id"] + ".json")).read_text())["messages"]
                assert [(row["role"], row["content"]) for row in copied_history if row["role"] != "system"][-1] == (
                    "assistant", initial_reply,
                )
                assert later_reply not in json.dumps(copied_history) and len(script.requests) == before_transfer
            finally:
                if offline:
                    config_path.write_text(profile)
                    local_profile.unlink()
            assert retrieved["source_turn"] == first and retrieved["session_id"] != ident
            assert any(retrieved["session_id"] in path.name for path in before_retry)

            journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
            # Reconstruct the older receipt shape using this fixture's private journal.
            with journal.transaction(write=True) as db:
                for row in db.execute("SELECT seq,kind,body FROM events WHERE stream=? AND kind='attempt.settled'", (first,)):
                    payload = json.loads(row["body"])
                    if payload.pop("fork_boundary", None) is not None:
                        body = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                        digest = hashlib.sha256((row["kind"] + "\0" + body).encode()).hexdigest()
                        db.execute("UPDATE events SET body=?,digest=? WHERE stream=? AND seq=?", (body, digest, first, row["seq"]))
            legacy = cli("session", "fork", first, "--name", "Legacy boundary")
            assert legacy["digest"] == enrolled["digest"]
            another = tmp_path / "other-checkout"
            another.mkdir()
            assert "recorded workspace" in cli(*launch, ident, cwd=another, succeeds=False)

            guidance.write_text(new_guidance)
            file.write_text("New working copy text.\n")
            count = len(script.requests)
            peer.send(b'/rewind --name "Preferred branch"\r')
            peer.terminal(b"Rewind conversation")
            peer.terminal(b"Enter branches after the selected reply")
            peer.send(b"\x1b[B")
            peer.terminal(b"original evidence is settled.")
            peer.send(b"\r")
            peer.terminal(initial_reply.encode())
            peer.terminal(b"Enter sends")
            assert len(script.requests) == count
            peer.send(branch.encode() + b"\r")
            assert peer.terminal(branch_reply.encode(), b"Agent error:") == branch_reply.encode(), script.failures
            _wait_for_turn_usage(peer, "in 20 / out 5")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        terminal = None

        assert file.read_text() == "New working copy text.\n"
        assert cli("session", "show", "source")["settled_turns"] == 2
        branches = cli("session", "search", "Preferred branch")["sessions"]
        [rewound] = [row for row in branches if row["session_id"] != ident]
        assert rewound["source_turn_id"] == first and rewound["state"] == "settled"
        assert cli("session", "show", ident)["state"] == "forked"
        child = cli("session", "show", rewound["session_id"])
        assert child["settled_turns"] == 1 and child["source_parent"] == "source"
        assert script.calls == ["read", "read-result", "later", "branch"] and not script.failures
        source_file = store / "source.json"
        data = json.loads(source_file.read_text())
        next(item for item in data["messages"] if item["content"] == initial_reply)["content"] = "Changed saved reply."
        source_file.write_text(json.dumps(data))
        assert "history is unavailable or has changed" in cli("session", "fork", first, "--name", "Changed", succeeds=False)
        repeated = cli("session", "fork", first, "--name", "Preferred branch")
        assert repeated["session_id"] == ident and repeated["reused"]
