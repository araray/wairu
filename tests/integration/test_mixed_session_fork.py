"""Branch at a saved Darwin reply and continue through both installed terminals."""

import json
import sys
import time
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.journal import SessionJournal
from wairu.sessions.portable import MIXED_SCHEMA


@pytest.mark.parametrize("mixed", [False, True], ids=["darwin-only", "native-lite-and-darwin"])
def test_fork_inherits_only_the_selected_mixed_history(tmp_path, monkeypatch, mixed):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "route.txt").write_text("NATIVE-FERRY-EVIDENCE\n")
    parent = "ferry-operations"
    original_lite = "The saved ferry boards at berth six."
    original_darwin = "Preserve the overnight boundary."
    later_lite = "LATER-LITE-RESTRICTION"
    later_darwin = "LATER-DARWIN-RESTRICTION"
    branch_lite = "The branch kept the original berth and crossing."
    branch_darwin = "Branch review confirms the overnight boundary."
    complex_draft = "Analyze the ferry schedule and create a comprehensive report with recommendations."
    provider = Script()
    phase = "native"

    def respond(body):
        messages = body["messages"]
        wire = json.dumps(messages)
        if phase == "native":
            feedback = replacement.native_feedback(messages, "berth-read")
            if not feedback:
                return "berth-read", "read_file_lines", {"path": "route.txt", "limit": 1}
            assert feedback[0] == ("call", "read_file_lines") and "NATIVE-FERRY-EVIDENCE" in feedback[1][1]
            return original_lite
        if phase == "selected":
            if mixed:
                assert original_lite in wire
            return "1. Review the saved departure." if "strategic planning agent" in wire else f"Final Answer: {original_darwin}"
        if phase == "later-lite":
            return later_lite
        if phase == "later-darwin":
            return "1. Review the changed schedule." if "strategic planning agent" in wire else f"Final Answer: {later_darwin}"
        assert later_lite not in wire and later_darwin not in wire
        assert original_darwin in wire
        if phase.startswith("imported-"):
            assert "portable_archive" in wire
        if phase in ("branch-lite", "imported-lite"):
            assert "strategic planning agent" not in wire
            feedback = replacement.native_feedback(messages, "berth-read")
            if mixed:
                assert original_lite in wire and "NATIVE-FERRY-EVIDENCE" in feedback[1][1]
            else:
                assert not feedback and original_lite not in wire
            return branch_lite
        if phase != "imported-darwin-first":
            assert branch_lite in wire
        assert (original_lite in wire) is mixed
        return "1. Verify the inherited finding." if "strategic planning agent" in wire else f"Final Answer: {branch_darwin}"

    provider.answer = respond
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("[wairu.interactive]\nnext_motion=false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")

        def cli(*args):
            result = invoke(workspace, env, profile, *args)
            assert result.returncode == 0, result.stdout + result.stderr
            return json.loads(result.stdout)

        def terminal(launcher, log, *selection, home=None):
            active_profile, active_env, checkout = home or (profile, env, workspace)
            flags = [str(Path(sys.executable).with_name(launcher)), "--config", str(active_profile), "run", *selection,
                     "--engine", "auto", "--record-turns"]
            if launcher == "wairu":
                flags.append("--no-tui")
            return Peer(flags, active_env, checkout, 95, tmp_path / f"{log}.log", dimensions=(24, 80),
                        screen=launcher == "wairu-next")

        def submit(peer, prompt, reply):
            peer.send(f"{prompt}\r".encode())
            if peer.terminal(reply.encode(), "Command kept · Enter runs it".encode()) != reply.encode():
                peer.send(b"\r")
                peer.terminal(reply.encode())

        def settled(ident, reply, engine, *, host=journal, checkout=workspace):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                rows = read_dialogue(host, str(checkout), ident, limit=1, lite_session=ident)
                if rows and rows[0]["response"] == reply:
                    assert rows[0]["engine"] == engine
                    return rows[0]
                time.sleep(.025)
            pytest.fail(f"Expected the {engine} reply to settle in {ident}")

        origin = "wairu-next" if mixed else "wairu"
        with terminal(origin, "origin", "--session", parent) as peer:
            peer.terminal(b"Enter sends" if mixed else b"wairu [ferry-operations]>")
            if mixed:
                submit(peer, "Read route.txt.", original_lite)
                settled(parent, original_lite, "lite")
            phase = "selected"
            submit(peer, complex_draft, original_darwin)
            selected = settled(parent, original_darwin, "darwin")
            if not mixed:
                preview = cli("session", "export", parent, str(tmp_path / "darwin-only.json"))
                assert preview["schema"] == MIXED_SCHEMA and preview["messages"] == 0
            phase = "later-lite"
            submit(peer, "Check the later route.", later_lite)
            settled(parent, later_lite, "lite")
            phase = "later-darwin"
            submit(peer, complex_draft + " Review the new restrictions.", later_darwin)
            settled(parent, later_darwin, "darwin")
            count = len(provider.requests)
            if mixed:
                submit(peer, "/rewind --name Ferry-branch", "Rewind conversation")
                peer.send(b"\x1b[B\x1b[B")
                peer.visible(original_darwin)
                peer.send(b"\x1bv")
                peer.visible("FAROL", original_darwin)
                peer.send(b"\r")
                peer.terminal(b"Opened the rewound branch.")
                peer.visible("Enter sends", original_darwin)
                [branch] = cli("session", "search", "Ferry-branch")["sessions"]
            else:
                args = ("session", "fork", selected["turn_id"], "--name", "Ferry-branch")
                cutoff = """
import os
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def cut(self, command, kind, body, **kwargs):
    if kind == 'fork.completed':
        os._exit(79)
    return await record(self, command, kind, body, **kwargs)
JournalWriter.record = cut
main()
"""
                interrupted = invoke(workspace, env, profile, *args, cli=[sys.executable, "-c", cutoff])
                assert interrupted.returncode == 79, interrupted.stderr
                assert cli("session", "search", "Ferry-branch")["sessions"] == []
                [reservation] = journal.streams(str(workspace), "session-fork")
                branch = cli(*args)
                assert branch["messages"] == 0 and branch["source_engine"] == "darwin"
                assert branch["session_id"] == reservation["parent"] and cli(*args)["reused"]
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert len(provider.requests) == count
        child = branch["session_id"]
        initial = cli("session", "show", child)
        assert initial["source_turn_id"] == selected["turn_id"] and initial["state"] == "forked"
        assert not read_dialogue(journal, str(workspace), child, limit=10)
        inherited = read_dialogue(journal, str(workspace), child, limit=10, include_forks=True)
        assert [row["turn_id"] for row in inherited] == [selected["turn_id"]]
        archive = tmp_path / "portable branch.json"
        exported = cli("session", "export", child, str(archive))
        raw = archive.read_text()
        assert exported["schema"] == MIXED_SCHEMA and exported["dialogue_turns"] == (2 if mixed else 1)
        assert exported["tool_results"] == (1 if mixed else 0)
        assert original_darwin in raw and selected["turn_id"] not in raw
        assert later_darwin not in raw and later_lite not in raw
        shared = tmp_path / "redacted branch.json"
        cli("session", "export", child, str(shared), "--redacted")
        assert original_darwin in shared.read_text() and "NATIVE-FERRY-EVIDENCE" not in shared.read_text()

        other = "wairu" if mixed else "wairu-next"
        with terminal(other, "child", "--resume", child) as peer:
            peer.terminal(b"wairu [" if mixed else b"Enter sends")
            assert len(provider.requests) == count
            from_terminal = tmp_path / "branch from terminal.json"
            submit(peer, f'/session export "{from_terminal}"', "to the private archive.")
            assert from_terminal.read_bytes() == archive.read_bytes() and len(provider.requests) == count
            phase = "branch-lite"
            submit(peer, "What did we keep?", branch_lite)
            settled(child, branch_lite, "lite")
            phase = "branch-darwin"
            submit(peer, complex_draft + " Review the selected branch.", branch_darwin)
            last = settled(child, branch_darwin, "darwin")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        count = len(provider.requests)
        grandchild = cli("session", "fork", last["turn_id"], "--name", "Second-branch")["session_id"]
        projected = read_dialogue(journal, str(workspace), grandchild, limit=10, include_forks=True)
        assert [row["turn_id"] for row in projected] == [last["turn_id"], selected["turn_id"]]
        assert not provider.failures and len(provider.requests) == count
        with journal.transaction(write=True) as db:
            db.execute("UPDATE events SET body=json_set(body,'$.response','Changed reply') WHERE stream=? AND kind=?",
                       (selected["turn_id"], "darwin.completed"))
        with pytest.raises(ValueError, match="branch boundary has changed"):
            read_dialogue(journal, str(workspace), grandchild, limit=10, include_forks=True)

        destination = tmp_path / "destination"
        destination.mkdir()
        dest_workspace = destination / "checkout"
        dest_workspace.mkdir()
        dest_env, dest_profile = profile_for(destination, endpoint)
        dest_env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        dest_journal = SessionJournal(Path(dest_env["XDG_DATA_HOME"]) / "wairu/journal")

        def local(*args):
            result = invoke(dest_workspace, dest_env, dest_profile, *args)
            assert result.returncode == 0, result.stdout + result.stderr
            return json.loads(result.stdout)

        assert local("session", "inspect", str(archive)) == exported
        loaded = local("session", "import", str(archive))
        imported = loaded["session_id"]
        assert local("session", "import", str(archive)) == {**loaded, "reused": True}
        [found] = local("session", "search", original_darwin)["sessions"]
        assert found["session_id"] == imported
        reexported = tmp_path / "transferred branch.json"
        local("session", "export", imported, str(reexported))
        transfer = json.loads(reexported.read_bytes())
        assert transfer["dialogue"] == json.loads(raw)["dialogue"] and transfer["chat"] == json.loads(raw)["chat"]
        assert len(provider.requests) == count
        with terminal(other, "imported", "--resume", imported, home=(dest_profile, dest_env, dest_workspace)) as peer:
            peer.terminal(b"wairu [" if mixed else b"Enter sends")
            assert len(provider.requests) == count
            if mixed:
                phase = "imported-darwin-first"
                submit(peer, complex_draft + " Review the imported dialogue.", branch_darwin)
                cut = settled(imported, branch_darwin, "darwin", host=dest_journal, checkout=dest_workspace)
                resumed_branch = local("session", "fork", cut["turn_id"], "--name", "Imported follow-up branch")
                assert resumed_branch["messages"] == exported["messages"]
            phase = "imported-lite"
            submit(peer, "What did we keep?", branch_lite)
            settled(imported, branch_lite, "lite", host=dest_journal, checkout=dest_workspace)
            if not mixed:
                phase = "imported-darwin"
                submit(peer, complex_draft + " Review the imported dialogue.", branch_darwin)
                settled(imported, branch_darwin, "darwin", host=dest_journal, checkout=dest_workspace)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert not provider.failures
