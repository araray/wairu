"""Recover and continue a migrated legacy conversation from the installed terminal."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

import pytest


def test_legacy_migration_recovers_publication_and_resumes_in_avui(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    from llmcore.api import LLMCore
    from llmcore.models import ChatSession, Message

    import wairu
    from wairu.sessions.journal import JournalWriter, SessionJournal
    from wairu.sessions.legacy_session import LEGACY_CATEGORY, migrate_legacy_session
    from wairu.sessions.session_history import show_session

    if not getattr(LLMCore, "supports_portable_session_imports", False):
        pytest.skip("requires reserved llmcore session imports")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, request):
            messages = request["messages"]
            serialized = json.dumps(messages)
            if fixture.TITLE in serialized and not request.get("tools"):
                return "Migrated conversation fixture"
            assert "Local checkout instructions." in serialized
            assert "Old source instructions." not in serialized
            assert "Unfinished legacy request." not in serialized
            assert "Settled legacy evidence." in serialized
            exchange = fixture.native_feedback(messages, "legacy-read")
            assert exchange == [("call", "read_file_lines"), ("reply", "Old native result.", False)]
            return "Continued from the migrated evidence."

    script = Script()
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "WAIRU.md").write_text("Local checkout instructions.\n")
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = tmp_path / "wairu.toml"
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(config)]
        sessions = tmp_path / "sessions"
        sessions.mkdir()
        source = sessions / "native-old.json"
        source.write_text(ChatSession(id="native-old", messages=[
            Message(role="system", content="Old source instructions."),
            Message(role="user", content="Investigate legacy wildlife."),
            Message(role="assistant", content="", tool_calls=[{
                "id": "legacy-read", "type": "function", "function": {"name": "read_file_lines", "arguments": "{}"},
            }]),
            Message(role="tool", tool_call_id="legacy-read", content="Old native result."),
            Message(role="assistant", content="Settled legacy evidence."),
            Message(role="user", content="Unfinished legacy request."),
        ], metadata={"approved_tools": ["run_command"], "cost_usd": 100}).model_dump_json())
        original = source.read_bytes()
        data = Path(env["HOME"]) / ".local/share/wairu"
        checkpoint = data / "sessions" / "old.json"
        checkpoint.parent.mkdir(parents=True)
        checkpoint_body = {"session_id": "old", "llmcore_session_id": "native-old", "turn_count": 1,
                           "turn_sequence": 12, "tokens_used": 200, "approved_tools": ["run_command"]}
        checkpoint.write_text(json.dumps(checkpoint_body))
        journal = SessionJournal(data / "journal")

        async def cut_after_import():
            client = await LLMCore.create(config_file_path=str(config))
            try:
                with pytest.raises(OSError, match="publication cut"):
                    await migrate_legacy_session(client, journal, str(workspace), "old")
            finally:
                await client.close()

        async def interrupted(*args, **kwargs):
            raise OSError("publication cut")

        with monkeypatch.context() as patch:
            patch.setattr(JournalWriter, "record", interrupted)
            asyncio.run(cut_after_import())
        assert not journal.path.exists()
        assert len(list(sessions.glob("*.json"))) == 2 and not script.requests

        def cli(*args):
            result = subprocess.run([*command, "session", *args], env=env, cwd=workspace,
                                    capture_output=True, text=True, timeout=20)
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        profile = config.read_text()
        if getattr(LLMCore, "supports_optional_default_provider", False):
            config.write_text(profile.replace(f'api_key="{fixture.KEY}"\n', "", 1))
        try:
            migration = cli("migrate", "old")
        finally:
            config.write_text(profile)
        ident = migration["session_id"]
        assert migration == {
            "session_id": ident, "reused": True, "source_session": "native-old", "messages": 4,
            "legacy_counters": {"turn_count": 1, "turn_sequence": 12, "tokens_used": 200},
            "unsettled_messages_omitted": 1, "historical_effects": "unverified",
        }
        [receipt] = list(journal.replay(str(workspace), LEGACY_CATEGORY, ident.replace("-", "")))
        assert receipt["kind"] == "legacy.imported"
        [hit] = cli("search", "wildlife", "--role", "user")["sessions"]
        assert hit["session_id"] == ident and hit["state"] == "migrated"
        detail = cli("show", ident)
        assert detail["legacy"]["historical_effects"] == "unverified" and detail["turns"] == []
        assert [row["content"] for row in detail["legacy_history"]] == [
            "Investigate legacy wildlife.", "Settled legacy evidence.",
        ]
        assert not script.requests
        child = json.loads((sessions / f"{ident}.json").read_text())
        assert "approved_tools" not in child["metadata"] and "cost_usd" not in child["metadata"]

        flags = ["run", "--engine", "lite", "--record-turns", "--tui-backend", "avui"]
        with Peer([*command, *flags], env, workspace, 60, tmp_path / "legacy-terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/resume legacy old\r")
            peer.terminal(b"Settled legacy evidence.")
            assert not script.requests
            peer.send(b"Continue the migrated conversation.\r")
            peer.terminal(b"Continued from the migrated evidence.")
            deadline = monotonic() + 10
            while (continued := show_session(journal, str(workspace), ident))["state"] == "pending":
                assert monotonic() < deadline, "The new turn did not settle"
                sleep(0.05)
            assert continued["turns"][-1]["response"] == "Continued from the migrated evidence."
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert not script.failures
        assert source.read_bytes() == original and json.loads(checkpoint.read_text()) == checkpoint_body
        assert cli("migrate", "old") == migration
