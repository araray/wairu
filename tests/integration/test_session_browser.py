"""Reopen recorded parents from AVUI and the classic terminal."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

import pytest


def test_installed_avui_reopens_recorded_display_while_provider_is_unavailable(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from tests.unit.test_session_history import add_turn
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.session_history import show_session

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    key = "offline-transcript-fixture-key"
    model = "deepseek-v4-flash"
    first, second, third = "ORCHID_ORIGINAL_PROMPT", "ORCHID_FOLLOW_UP_PROMPT", "ORCHID_REJOIN_PROMPT"
    answers = ["Original orchid reply.", "Follow-up orchid reply.", "Orchid conversation continued."]

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures, self.prompts = [], [], []

        def answer(self, request):
            history = json.dumps(request["messages"])
            if fixture.TITLE in history and not request.get("tools"):
                return "Orchid conversation"
            number = len(self.prompts)
            prompt = (first, second, third)[number]
            assert prompt in request["messages"][-1]["content"]
            assert all(answer in history for answer in answers[:number])
            self.prompts.append(prompt)
            return answers[number]

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", OFFLINE_TRANSCRIPT_FIXTURE_KEY=key)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")

        def settled_reply(peer, answer, count):
            peer.terminal(answer.encode())
            deadline = monotonic() + 8
            while show_session(journal, str(workspace), "orchid", limit=0)["settled_turns"] < count:
                assert peer.process.poll() is None and monotonic() < deadline
                sleep(.02)

        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(
            f'api_key="{fixture.KEY}"', 'api_key_env_var="OFFLINE_TRANSCRIPT_FIXTURE_KEY"',
        ).replace(f'default_model="{fixture.MODEL}"', 'default_model="another-deepseek-model"'))
        command = [str(entry), "--config", str(profile), "run", "--tui-backend", "avui", "--engine", "lite"]
        first_launch = [*command, "--record-turns", "--session", "orchid", "--model", model]
        with Peer(first_launch, env, workspace, 70, tmp_path / "online.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/model deepseek:{model} --effort max\r".encode())
            peer.terminal(f"Route selected · deepseek:{model} · effort max".encode())
            for count, (prompt, answer) in enumerate(zip((first, second), answers[:2], strict=True), start=1):
                peer.send(prompt.encode() + b"\r")
                settled_reply(peer, answer, count)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        before = len(script.requests)
        original_profile = profile.read_bytes()
        profile.write_bytes(original_profile.replace(str(tmp_path / "sessions").encode(),
                                                     str(tmp_path / "wrong-store").encode()))
        with Peer([*command, "--resume", "orchid"], env, workspace, 45, tmp_path / "wrong-store.log") as peer:
            peer.terminal(answers[0].encode())
            peer.terminal(answers[1].encode())
            peer.send(b"Keep this unsent orchid draft.\r")
            markers = {b"original llmcore session store", b"Draft kept in the composer."}
            markers.remove(peer.terminal(*markers))
            peer.terminal(*markers)
            peer.kill()
        assert len(script.requests) == before
        profile.write_bytes(original_profile)

        add_turn(journal, "newer", "An unrelated task", "Unrelated answer", workspace=str(workspace))
        del env["OFFLINE_TRANSCRIPT_FIXTURE_KEY"]
        result = subprocess.run([str(entry), "--config", str(profile), "session", "search", "orchid reply", "--turns"],
                                cwd=workspace, env=env, check=True, capture_output=True, text=True, timeout=20)
        hits = json.loads(result.stdout)["sessions"]
        assert [row["excerpt"] for row in hits] == [answers[1], answers[0]]
        assert [row["session_id"] for row in hits] == ["orchid", "orchid"]
        assert hits[0]["match_turn_id"] != hits[1]["match_turn_id"]
        with Peer([*command, "--resume", "orchid"], env, workspace, 70, tmp_path / "offline.log") as peer:
            peer.terminal(answers[0].encode())
            peer.terminal(answers[1].encode())
            peer.send(b"/sessions --turns orchid reply\r")
            peer.terminal(b"Matching turns")
            peer.terminal(b"reads the matched turn")
            peer.send(b"\x1b[B\r")
            peer.terminal(b"Match")
            peer.terminal(first.encode())
            peer.terminal(b"Esc sessions")
            peer.send(b"\x1b")
            peer.terminal(b"reads the matched turn")
            peer.send(b"\x1b")
            peer.terminal(b"@ Tab files", b"Enter sends")
            peer.send(b"/status providers deepseek\r")
            peer.terminal(b"client not loaded")
            peer.send(b"/usage session\r")
            peer.terminal(b"Journaled conversation")
            peer.terminal(b"40 / 10 tokens")
            peer.send(b"/export-md orchid.md\r")
            peer.terminal(b"Exported 4 messages")
            assert (workspace / "orchid.md").read_text() == (
                f"# Wairu conversation\n\n## User\n\n{first}\n\n## Assistant\n\n{answers[0]}\n\n"
                f"## User\n\n{second}\n\n## Assistant\n\n{answers[1]}\n"
            )
            assert len(script.requests) == before

            peer.send(b"/auth session deepseek\r")
            peer.terminal(b"Enter session-only key for deepseek")
            peer.send(key.encode() + b"\r")
            peer.terminal(f"Restored deepseek:{model}".encode())
            peer.send(third.encode() + b"\r")
            settled_reply(peer, answers[2], 3)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

    assert script.prompts == [first, second, third] and not script.failures
    assert {request["body"]["model"] for request in script.requests} == {model}
    assert {request["body"]["reasoning_effort"] for request in script.requests} == {"max"}
    assert key.encode() not in (tmp_path / "offline.log").read_bytes()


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
        [listed] = cli("list", "--pending")["sessions"]
        assert (listed["session_id"], listed["resume_turn_id"], listed["preview"]) == (
            "review", pending["resume_turn_id"], "Review the edit in record.txt.",
        )
        [match] = cli("search", marker, "--role", "user")["sessions"]
        assert match["session_id"] == "original" and match["role"] == "user"
        foreign = tmp_path / "other-checkout"
        foreign.mkdir()
        assert cli("list", cwd=foreign)["sessions"] == []
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        oldest_page, newest_page = "MAPLE_SAVED_FIRST_PAGE", "ORCHID_RECORDED_PAGE_TAIL"
        tool_finding = "MAPLE_TOOL_ROUND_FINDING"
        correction = "ROWAN_STEERING_CORRECTION"
        for i in range(6):
            answer = oldest_page if i == 1 else newest_page if i == 5 else f"Transcript answer {i}"
            add_turn(journal, "paged", f"Transcript question {i}", answer, workspace=str(workspace),
                     tool_texts=(tool_finding + ".",) if i == 1 else (), steering=correction if i == 1 else None)
        pinned_page = cli("show", "paged", "--limit", "4")
        older = cli("show", "paged", "--cursor", pinned_page["next_cursor"])
        assert pinned_page["turns"][-1]["response"] == newest_page and older["turns"][-1]["response"] == oldest_page
        [tool_hit] = cli("search", tool_finding, "--role", "assistant")["sessions"]
        anchored = cli("show", "paged", "--at-turn", tool_hit["match_turn_id"])
        assert anchored["turns"][-1]["tool_texts"][0]["text"] == tool_finding + "."
        assert anchored["resume_turn_id"] == pinned_page["resume_turn_id"]
        [steering_hit] = cli("search", correction, "--role", "user")["sessions"]
        assert steering_hit["match_turn_id"] == tool_hit["match_turn_id"]
        assert steering_hit["match_steering_position"] == 1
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
            peer.send(tool_finding.encode() + b"\r")
            peer.terminal(tool_finding.encode() + b" \xc2\xb7 page 1")
            peer.send(b"\x1b[C")
            peer.terminal(b"Wairu during tools")
            peer.terminal(oldest_page.encode())
            peer.send(b"\x1b")
            peer.terminal(b"Tab to search")
            peer.send(b"\t\t")
            peer.send(correction.encode() + b"\r")
            peer.terminal(correction.encode() + b" \xc2\xb7 page 1")
            peer.send(b"\x1b[C")
            peer.terminal(b"Your steering")
            peer.terminal(oldest_page.encode())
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

            peer.send(b"/sessions --pending\r")
            peer.terminal(b"Pending conversations")
            peer.terminal(b"Review the edit in record.txt.")
            peer.send(b"\r")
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
