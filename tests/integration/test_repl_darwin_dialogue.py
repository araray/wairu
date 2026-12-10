"""Verify recorded follow-ups through the actual terminal and request transport."""

import json
import shlex
import sys
import time
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("source_engine", ["darwin", "lite"])
def test_followup_uses_the_same_dialogue_after_a_process_cut(tmp_path, monkeypatch, source_engine):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    instructions = workspace / "AGENTS.md"
    instructions.write_text("Respect the workspace marker WORKSPACE-483.\n")
    first = "Remember the selection marker OWNER-521."
    reply = "The selection is mango 438."
    followup = "What did we select in the previous exchange?"
    third = "Say the fresh marker without earlier dialogue."
    final = "We selected mango 438."
    fresh = "Fresh marker 962."
    provider = Script()
    requests = []

    def answer(body):
        messages = json.dumps(body["messages"])
        if followup in messages:
            requests.append(messages)
        if third in messages:
            assert reply not in messages and first not in messages and followup not in messages
        if "strategic planning agent" in messages:
            return "1. Inspect the request.\n2. Answer."
        if third in messages:
            return f"Final Answer: {fresh}"
        if followup in messages:
            return f"Final Answer: {final}"
        assert first in messages
        return f"Final Answer: {reply}" if source_engine == "darwin" else reply

    provider.answer = answer
    parent = "dialogue-session"
    barrier = tmp_path / "opening-committed"
    entry = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
    cut = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

append = JournalWriter.record

async def record(self, command, kind, body, **kwargs):
    seq = await append(self, command, kind, body, **kwargs)
    if kind == 'darwin.opened':
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return seq

JournalWriter.record = record
main()
"""]

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("repl_record_turns = true\nrepl_history_bytes = 512\n"
                         "[wairu.project]\nscoped_instructions = true\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        flags = ["--config", str(profile), "run", "--tui-backend", "avui", "--session", parent]
        source_flags = [*flags, "--engine", source_engine]
        if source_engine == "lite":
            source_flags.append("--record-turns")
        with Peer([*entry, *source_flags], env, workspace, 35, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(first.encode() + b"\r")
            peer.terminal(reply.encode())

            def settled():
                return read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)

            while not settled() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                time.sleep(0.025)
            assert settled()
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        flags += ["--engine", "darwin"]
        transcript = tmp_path / "prior.md"
        with Peer([*cut, *flags], env, workspace, 35, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/export-md {shlex.quote(str(transcript))}\r".encode())
            peer.terminal(b"Exported 2 messages")
            assert first in transcript.read_text() and reply in transcript.read_text()
            peer.send(followup.encode() + b"\r")
            while not barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                time.sleep(0.025)
            assert barrier.exists()
            peer.kill()
        assert not requests

        records = invoke(workspace, env, profile, "turn", "list")
        assert records.returncode == 0, records.stderr
        turns = json.loads(records.stdout)
        pending = turns[0]["id"]
        shown = invoke(workspace, env, profile, "turn", "show", pending)
        assert shown.returncode == 0, shown.stderr
        receipt = json.loads(shown.stdout)["prior_dialogue"]
        [source] = receipt["sources"]
        assert source["engine"] == source_engine and not source["clipped"]
        assert 0 < receipt["bytes"] <= 512
        assert first not in shown.stdout and reply not in shown.stdout

        # Recovery consumes the admission receipt even if the new-turn policy changes.
        profile.write_text(profile.read_text().replace("repl_history_bytes = 512\n",
                                                       "repl_history_bytes = 512\nrepl_history_turns = 0\n"))
        instructions.write_text("Respect the new workspace marker WORKSPACE-NEW.\n")
        with Peer([*entry, *flags], env, workspace, 35, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/resume-turn\r")
            peer.terminal(final.encode())
            peer.send(third.encode() + b"\r")
            peer.terminal(fresh.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert read_dialogue(journal, str(workspace), "different-session", limit=10) == []
        assert read_dialogue(journal, str(tmp_path), parent, limit=10, lite_session=parent) == []
        assert not provider.failures and requests
        assert any(first in message and reply in message and "WORKSPACE-483" in message for message in requests)
        assert all("WORKSPACE-NEW" not in message for message in requests)

